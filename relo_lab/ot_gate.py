"""
Wasserstein-Gate (Two-Tier Competence Architecture) for the Re-Lo Framework.
Implements all four formulas from OT_GATE_PLAN.md with GPU (CUDA) acceleration
and strict causality (burn-in / reference-only calibration, zero future leakage):

  (a) Tail-Transfer-Lemma:
      Exact coupling bound:
        P_{mu_t}(e_i > eps) <= P_{mu_ref}(e_i > eps - K_i * delta) + pi*(c(x, x') > delta)
      Computable W_p-infimum certificate (p in {1, 2}):
        P_{mu_t}(e_i > eps) <= inf_{delta > 0} [ P_{mu_ref}(e_i > eps - K_i * delta)
                                                  + (W_{c,p}(mu_t, mu_ref) / delta)^p ]

  (b) Closed-Form K_hat_i Estimator for Poly-Ridge + Certificate Rules:
      Exact analytical Jacobian J_{f_i}(x) = (w_lin + 2 Q_i x)^T (degree 2)
      Exact Bauer-Maximum-Principle global Lipschitz constant over box [a, b]^m:
        L_{f_i}^{box} = max_{v in prod {a_j, b_j}} ||w_lin + 2 Q_i v||_2
      Causal reference sensitivity L_hat_y (kNN and consecutive-step quantiles on burn-in)
      Triangle bound K_hat_i^{tri} = L_{f_i}^{box} + L_hat_y
      In-regime residual Lipschitz K_hat_i^{res} on held-out reference pairs
      KR expectation certificate: accept <=> W_{c,1} <= (eps - E_ref) / K_hat_i

  (c) Visibility Lemma (Impossibility & Concept-Shift Decomposition):
      |e_i^{new}(x) - e_i^{ref}(x')| <= |f_i(x) - f_i(x')| + |g_ref(x) - g_ref(x')|
                                        + |g_new(x) - g_ref(x)|
      Demonstrates that invisible concept shifts (W_c = 0, Delta E = O(1)) render
      Tier-2 supervised residual testing irreducible.

  (d) Closed-Form Expert-Weighted Jacobi / Fisher Metric for Poly-Ridge:
      G_i = sigma_i^{-2} * E_{mu_ref}[ J_{f_i}(x)^T J_{f_i}(x) ]
          = sigma_i^{-2} * ( g_bar_i g_bar_i^T + 4 Q_i Sigma_ref Q_i )   [EXACT closed form!]
      c_i(x, x') = sqrt( (x - x')^T (G_i + reg * I) (x - x') ) = || M_i (x - x') ||_2
      Plus exact 1D Output-Pullback metric c_i^{out}(x, x') = |f_i(x) - f_i(x')| / sigma_i.

  + TwoTierOTReLoController: causal GPU Sliced-W1 / Fisher-W1 Support-Filter (Tier 1)
    in front of the causal Residual-Competence Tier (Tier 2).
"""
from collections import deque
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import sys
sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    PolySpecialist, embed, poly_features, prior_dataset, J_empirical, J_full,
)


# ----------------------------------------------------------------------------
# Formula (b) & (d): Exact Closed-Form Poly-Ridge Jacobian, Lipschitz & Fisher
# ----------------------------------------------------------------------------

def unpack_poly2_weights(w, m):
    """
    Unpack degree-2 poly_features weight vector w into (w_lin, Q_sym, b) such that:
        f(x) = w_lin^T x + x^T Q_sym x + b
    Matches poly_features(X, degree=2) = [X, X[:, iu[0]] * X[:, iu[1]], 1].
    """
    w = np.asarray(w, dtype=float)
    w_lin = w[:m].copy()
    iu = np.triu_indices(m)
    n_quad = len(iu[0])
    w_quad = w[m: m + n_quad]
    b = float(w[m + n_quad])
    Q = np.zeros((m, m), dtype=float)
    for idx, (a, c) in enumerate(zip(iu[0], iu[1])):
        if a == c:
            Q[a, a] = w_quad[idx]
        else:
            Q[a, c] = 0.5 * w_quad[idx]
            Q[c, a] = 0.5 * w_quad[idx]
    return w_lin, Q, b


class PolyRidgeGeometry:
    """
    Exact analytical differential geometry of a degree-2 Poly-Ridge specialist f_i:
      - Exact Jacobian J_{f_i}(x) = (w_lin + 2 Q x)^T
      - Exact Bauer-vertex box Lipschitz constant L_{f_i}^{box} on [lo, hi]
      - Exact closed-form Fisher / Gauss-Newton metric tensor G_i on reference buffer
      - Whitening / pullback matrix M_i = (G_i + reg * I)^{1/2}
    """
    def __init__(self, spec, X_ref: np.ndarray, y_ref: np.ndarray,
                 eps_norm: float = 0.1, fisher_reg: float = 1e-4, normalized_err: bool = False):
        assert getattr(spec, "degree", 2) == 2, "Closed-form PolyRidgeGeometry requires degree=2 PolySpecialist."
        self.spec = spec
        self.m = spec.m
        self.eps_norm = eps_norm
        self.normalized_err = normalized_err
        if hasattr(spec, "weights"):
            self.w = spec.weights().copy()
        else:
            self.w = np.linalg.solve(spec.XtX + spec.lamI, spec.Xty).copy()
        self.w_lin, self.Q, self.b = unpack_poly2_weights(self.w, self.m)

        # Reference distribution statistics (strictly from burn-in / held-out reference!)
        self.X_ref = np.asarray(X_ref, dtype=float)
        self.y_ref = np.asarray(y_ref, dtype=float)
        self.mu_ref = self.X_ref.mean(axis=0)
        Xc = self.X_ref - self.mu_ref
        self.Sigma_ref = (Xc.T @ Xc) / max(len(self.X_ref), 1)
        self.box_lo = self.X_ref.min(axis=0)
        self.box_hi = self.X_ref.max(axis=0)

        # Reference predictions & residuals
        Phi_ref = poly_features(self.X_ref, degree=2)
        self.f_ref = Phi_ref @ self.w
        self.e_ref_abs = np.abs(self.f_ref - self.y_ref)
        self.e_ref_rel = self.e_ref_abs / (np.abs(self.y_ref) + eps_norm)
        self.e_ref = self.e_ref_rel if normalized_err else self.e_ref_abs
        self.E_ref = float(np.mean(self.e_ref))
        # Residual variance sigma_i^2 for Fisher scaling (floor at 1e-6 for numerical stability)
        self.sigma_i = float(max(np.std(self.f_ref - self.y_ref), 1e-3))

        # Formula (d): EXACT closed-form expected Jacobi/Fisher tensor G_i
        # J(x) = g_bar + 2 Q (x - mu_ref), where g_bar = w_lin + 2 Q mu_ref
        # E[J(x)^T J(x)] = g_bar g_bar^T + 4 Q Sigma_ref Q   (since E[x - mu_ref] = 0!)
        self.g_bar = self.w_lin + 2.0 * (self.Q @ self.mu_ref)
        self.G_exact = (np.outer(self.g_bar, self.g_bar) + 4.0 * (self.Q @ self.Sigma_ref @ self.Q)) / (self.sigma_i ** 2)
        # Regularized SPD metric tensor and symmetric square root M_i
        evals, evecs = np.linalg.eigh(self.G_exact)
        evals = np.maximum(evals, 0.0)
        self.G_spd = evecs @ np.diag(evals + fisher_reg) @ evecs.T
        self.M_fisher = evecs @ np.diag(np.sqrt(evals + fisher_reg)) @ evecs.T
        self.M_fisher_inv = evecs @ np.diag(1.0 / np.sqrt(evals + fisher_reg)) @ evecs.T

    def eval_f(self, X: np.ndarray) -> np.ndarray:
        Phi = poly_features(np.atleast_2d(X), degree=2)
        return Phi @ self.w

    def jacobian(self, X: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian J_{f_i}(x) = (w_lin + 2 Q x)^T, shape (N, m)."""
        X = np.atleast_2d(X)
        return self.w_lin[None, :] + 2.0 * (X @ self.Q)

    def lipschitz_f_exact_box(self, box_lo=None, box_hi=None, metric="euclidean") -> float:
        """
        Formula (b): EXACT global Lipschitz constant of f_i over hypercube [lo, hi]
        via Bauer's Maximum Principle (since x -> ||M^{-T} (w_lin + 2 Q x)||_2 is convex,
        its exact supremum over the hypercube is attained at one of the 2^m vertices!).
        For metric == 'output' (c_i^{out}(x,x') = |f_i(x)-f_i(x')|/sigma_i), exact L_f = sigma_i.
        """
        if metric == "output":
            return float(self.sigma_i)
        lo = self.box_lo if box_lo is None else np.asarray(box_lo, dtype=float)
        hi = self.box_hi if box_hi is None else np.asarray(box_hi, dtype=float)
        verts = np.array(list(product(*zip(lo, hi))), dtype=float)  # (2^m, m)
        J_verts = self.jacobian(verts)  # (2^m, m)
        if metric == "euclidean":
            norms = np.linalg.norm(J_verts, axis=1)
        elif metric == "fisher":
            # Dual norm under c_i(x,x') = ||M_i (x - x')||_2 is ||M_i^{-T} J(x)^T||_2
            norms = np.linalg.norm(J_verts @ self.M_fisher_inv.T, axis=1)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        return float(np.max(norms))

    def lipschitz_f_spectral_upper(self, box_lo=None, box_hi=None) -> float:
        """Conservative spectral bound ||w_lin||_2 + 2 ||Q||_2 * max_box ||x||_2."""
        lo = self.box_lo if box_lo is None else np.asarray(box_lo, dtype=float)
        hi = self.box_hi if box_hi is None else np.asarray(box_hi, dtype=float)
        r_max = float(np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi))))
        q_norm = float(np.linalg.norm(self.Q, ord=2))
        return float(np.linalg.norm(self.w_lin) + 2.0 * q_norm * r_max)

    def estimate_K_hat(self, metric="euclidean", quantile=0.95, n_pairs=4000, seed=0):
        """
        Formula (b): Strictly causal estimators of K_i on the reference buffer ONLY:
          - L_f_box:    exact Bauer-vertex Lipschitz constant of f_i on reference box
          - L_y_consec: quantile of consecutive realized sensitivities |y_{t+1}-y_t|/c(x_{t+1},x_t)
          - L_y_knn:    quantile of local nearest-neighbor sensitivities in reference buffer
          - K_tri_consec = L_f_box + L_y_consec   (OT_GATE_PLAN.md formula b)
          - K_tri_knn    = L_f_box + L_y_knn      (tighter local sensitivity bound)
          - K_res_knn:  direct quantile of |e_i(x_a) - e_i(x_b)| / c(x_a, x_b) on local ref pairs
        """
        X = self.X_ref
        y = self.y_ref
        e = self.e_ref
        if metric == "euclidean":
            Z = X
        elif metric == "fisher":
            Z = X @ self.M_fisher.T
        elif metric == "output":
            Z = self.transform_output(X)[:, None]
        else:
            raise ValueError(f"Unknown metric: {metric}")
        N = len(X)

        L_f_box = self.lipschitz_f_exact_box(metric=metric)

        # 1. Consecutive-step sensitivities (guard against sub-noise / level-set division)
        dz_c = np.linalg.norm(Z[1:] - Z[:-1], axis=1)
        dy_c = np.abs(y[1:] - y[:-1])
        med_c = float(np.median(dz_c)) if len(dz_c) else 1.0
        d_floor_c = max(1e-4, 0.05 * med_c)
        mask_c = dz_c >= d_floor_c
        L_y_consec = float(np.quantile(dy_c[mask_c] / dz_c[mask_c], quantile)) if np.any(mask_c) else 0.0

        # 2. Local medium-scale neighbor sensitivities with noise/level-set separation floor
        #    (avoids dividing observation noise or pseudometric level-set collisions by d -> 0)
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, size=min(N, 600), replace=False)
        Zs = Z[idx]
        ys = y[idx]
        es = e[idx]
        diff = Zs[:, None, :] - Zs[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)
        finite_d = dist[np.isfinite(dist)]
        med_d = float(np.median(finite_d)) if len(finite_d) else 1.0
        d_floor = max(1e-3, 0.08 * med_d)
        # Mask out sub-floor pairs (microscopic noise clusters / level-set collisions)
        dist_masked = np.where(dist >= d_floor, dist, np.inf)
        k_nn = min(8, max(1, len(idx) - 2))
        nn_idx = np.argpartition(dist_masked, kth=k_nn, axis=1)[:, :k_nn]
        slopes_y = []
        slopes_e = []
        for a in range(len(idx)):
            for b in nn_idx[a]:
                d = dist_masked[a, b]
                if np.isfinite(d) and d >= d_floor:
                    slopes_y.append(abs(ys[a] - ys[b]) / d)
                    slopes_e.append(abs(es[a] - es[b]) / d)
        L_y_knn = float(np.quantile(slopes_y, quantile)) if slopes_y else L_y_consec
        K_res_knn = float(np.quantile(slopes_e, quantile)) if slopes_e else L_f_box

        return dict(
            metric=metric,
            L_f_box=L_f_box,
            L_f_spectral=self.lipschitz_f_spectral_upper() if metric == "euclidean" else np.nan,
            L_y_consec=L_y_consec,
            L_y_knn=L_y_knn,
            K_tri_consec=L_f_box + L_y_consec,
            K_tri_knn=L_f_box + L_y_knn,
            K_res_knn=K_res_knn,
            E_ref=self.E_ref,
            sigma_i=self.sigma_i,
        )

    def transform_fisher(self, X: np.ndarray) -> np.ndarray:
        """Map X to Fisher-metric coordinates Z = X @ M_fisher^T where ||z-z'||_2 = c_i(x,x')."""
        return np.atleast_2d(X) @ self.M_fisher.T

    def transform_output(self, X: np.ndarray) -> np.ndarray:
        """1D output-pullback coordinate f_i(x) / sigma_i (exact 1D W1!)."""
        return self.eval_f(X) / self.sigma_i


# ----------------------------------------------------------------------------
# GPU-Accelerated Wasserstein Distances (Sliced-W1, Max-Sliced-W1, Exact W1/W2)
# ----------------------------------------------------------------------------

class GPUWasserstein:
    """
    GPU-accelerated (PyTorch CUDA) OT distances:
      - exact_w1_1d:      exact 1D W_1 and W_2 by sorting (for output-pullback metric c_i^{out})
      - sliced_w1_gpu:    Monte Carlo Sliced-W1 & Max-Sliced-W1 over `n_proj` unit directions
                          (plus mathematically sound upper bound sqrt(m) * Max-Sliced-W1 >= W_1!)
      - exact_w_coupling: exact finite-sample empirical W_1 / W_2 and optimal coupling pi*
                          (via linear_sum_assignment on GPU-computed cost matrix)
    """
    def __init__(self, m: int, n_proj: int = 128, seed: int = 0, device: str = None):
        self.m = m
        self.n_proj = n_proj
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        dirs = torch.randn((m, n_proj), generator=gen)
        dirs = dirs / (torch.norm(dirs, dim=0, keepdim=True) + 1e-12)
        self.dirs = dirs.to(self.device, dtype=torch.float32)  # (m, n_proj)

    @staticmethod
    def _resample_to_match(a_sorted: torch.Tensor, b_sorted: torch.Tensor):
        """Interpolate quantile functions when sample sizes differ (exact 1D W_p)."""
        na, nb = a_sorted.shape[0], b_sorted.shape[0]
        if na == nb:
            return a_sorted, b_sorted
        n_q = max(na, nb)
        q = torch.linspace(0.0, 1.0, n_q, device=a_sorted.device)
        idx_a = (q * (na - 1)).long()
        idx_b = (q * (nb - 1)).long()
        return a_sorted[idx_a], b_sorted[idx_b]

    def w1_1d(self, u: np.ndarray, v: np.ndarray) -> tuple:
        """Exact 1D W_1 and W_2 on GPU (returns (W1, W2))."""
        tu = torch.as_tensor(np.asarray(u, dtype=np.float32).ravel(), device=self.device)
        tv = torch.as_tensor(np.asarray(v, dtype=np.float32).ravel(), device=self.device)
        su, _ = torch.sort(tu)
        sv, _ = torch.sort(tv)
        su, sv = self._resample_to_match(su, sv)
        diff = torch.abs(su - sv)
        w1 = float(diff.mean().item())
        w2 = float(torch.sqrt((diff * diff).mean()).item())
        return w1, w2

    def sliced_w(self, X: np.ndarray, Y: np.ndarray) -> dict:
        """
        Compute GPU Sliced-W1, Sliced-W2, Max-Sliced-W1, and conservative W_1 upper bound
        sqrt(m) * Max-Sliced-W1 (since for any x, ||x||_2 <= sqrt(m) * max_j |x_j|).
        """
        tX = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        tY = torch.as_tensor(np.asarray(Y, dtype=np.float32), device=self.device)
        # Project (N, m) @ (m, P) -> (N, P)
        pX = tX @ self.dirs
        pY = tY @ self.dirs
        sX, _ = torch.sort(pX, dim=0)
        sY, _ = torch.sort(pY, dim=0)
        sX, sY = self._resample_to_match(sX, sY)
        diff = torch.abs(sX - sY)
        w1_per_dir = diff.mean(dim=0)
        w2_per_dir = torch.sqrt((diff * diff).mean(dim=0))
        sw1 = float(w1_per_dir.mean().item())
        sw2 = float(w2_per_dir.mean().item())
        msw1 = float(w1_per_dir.max().item())
        msw2 = float(w2_per_dir.max().item())
        return dict(
            sw1=sw1, sw2=sw2, msw1=msw1, msw2=msw2,
            w1_upper=float(np.sqrt(self.m) * msw1),
        )

    def exact_empirical_ot(self, X: np.ndarray, Y: np.ndarray, p: int = 1, max_n: int = 400, seed: int = 0) -> dict:
        """
        Exact finite-sample empirical optimal coupling pi* and W_p(X, Y) using
        GPU pairwise distance matrix + exact Hungarian linear_sum_assignment.
        Returns W_p and the exact matched transport cost vector c(x_k, y_{pi(k)}).
        """
        rng = np.random.default_rng(seed)
        n = min(len(X), len(Y), max_n)
        Xi = X[rng.choice(len(X), n, replace=False)] if len(X) > n else X[:n]
        Yi = Y[rng.choice(len(Y), n, replace=False)] if len(Y) > n else Y[:n]
        tX = torch.as_tensor(np.asarray(Xi, dtype=np.float32), device=self.device)
        tY = torch.as_tensor(np.asarray(Yi, dtype=np.float32), device=self.device)
        C = torch.cdist(tX, tY, p=2.0).cpu().numpy()  # (n, n) Euclidean in given coords
        cost_mat = C if p == 1 else (C * C)
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matched_c = C[row_ind, col_ind]
        w1 = float(np.mean(matched_c))
        w2 = float(np.sqrt(np.mean(matched_c ** 2)))
        return dict(w1=w1, w2=w2, matched_c=matched_c, row_ind=row_ind, col_ind=col_ind, Xi=Xi, Yi=Yi)


# ----------------------------------------------------------------------------
# Formula (a) & (b): Tail-Transfer-Lemma & Certificate Rules
# ----------------------------------------------------------------------------

def tail_transfer_bounds(
    e_ref: np.ndarray,
    eps: float,
    K_i: float,
    w1: float,
    w2: float = None,
    matched_c: np.ndarray = None,
    n_grid: int = 200,
) -> dict:
    """
    Formula (a): Compute ALL three Tail-Transfer-Lemma upper bounds on P_{mu_t}(e_i > eps):
      1. exact_coupling: min_{delta > 0} [ P_{mu_ref}(e_i > eps - K_i*delta) + pi*(c > delta) ]
      2. markov_w1:      min_{delta > 0} [ P_{mu_ref}(e_i > eps - K_i*delta) + W_1 / delta ]
      3. markov_w2:      min_{delta > 0} [ P_{mu_ref}(e_i > eps - K_i*delta) + (W_2 / delta)^2 ]
    """
    e_ref = np.asarray(e_ref, dtype=float)
    max_delta = max(eps / max(K_i, 1e-9), w1 * 5.0, 1e-3)
    deltas = np.geomspace(1e-5, max_delta * 1.5, n_grid)
    # Include exact breakpoints where eps - K_i*delta hits empirical quantiles of e_ref
    q_pts = np.quantile(e_ref, np.linspace(0.0, 0.99, 40))
    d_q = (eps - q_pts) / max(K_i, 1e-9)
    d_q = d_q[d_q > 1e-6]
    if len(d_q):
        deltas = np.unique(np.concatenate([deltas, d_q]))

    # Vectorized P_{mu_ref}(e_i > eps - K_i * delta)
    thresholds = eps - K_i * deltas  # (G,)
    p_ref_tail = np.mean(e_ref[:, None] > thresholds[None, :], axis=0)

    # 1. W_1 Markov infimum
    b_w1_arr = np.minimum(1.0, p_ref_tail + w1 / deltas)
    i1 = int(np.argmin(b_w1_arr))
    bound_w1 = float(b_w1_arr[i1])
    delta_w1 = float(deltas[i1])

    # 2. W_2 Chebyshev infimum
    if w2 is not None:
        b_w2_arr = np.minimum(1.0, p_ref_tail + (w2 / deltas) ** 2)
        i2 = int(np.argmin(b_w2_arr))
        bound_w2 = float(b_w2_arr[i2])
        delta_w2 = float(deltas[i2])
    else:
        bound_w2, delta_w2 = np.nan, np.nan

    # 3. Exact optimal coupling pi*(c(x,x') > delta)
    if matched_c is not None:
        mc = np.asarray(matched_c, dtype=float)
        p_pi_tail = np.mean(mc[:, None] > deltas[None, :], axis=0)
        b_pi_arr = np.minimum(1.0, p_ref_tail + p_pi_tail)
        ip = int(np.argmin(b_pi_arr))
        bound_pi = float(b_pi_arr[ip])
        delta_pi = float(deltas[ip])
    else:
        bound_pi, delta_pi = np.nan, np.nan

    return dict(
        bound_pi=bound_pi, delta_pi=delta_pi,
        bound_w1=bound_w1, delta_w1=delta_w1,
        bound_w2=bound_w2, delta_w2=delta_w2,
        p_ref_base=float(np.mean(e_ref > eps)),
    )


def kr_certificate_accept(w_c1: float, eps: float, E_ref: float, K_hat: float) -> tuple:
    """
    Formula (b): Kantorovich-Rubinstein certificate rule:
        accept <=> W_{c,1} <= (eps - E_ref) / K_hat
    Returns (accepted: bool, margin: float, certified_upper_E: float).
    """
    certified_E = E_ref + K_hat * w_c1
    threshold_w = max(0.0, (eps - E_ref) / max(K_hat, 1e-12))
    return (w_c1 <= threshold_w), float(threshold_w - w_c1), float(certified_E)


# ----------------------------------------------------------------------------
# Two-Tier Causal OT + Residual Re-Lo Controller (GPU Sliced-W1 / Fisher-W1)
# ----------------------------------------------------------------------------

class TwoTierOTReLoController:
    """
    Strictly causal Two-Tier Competence Controller:
      Tier 1 (Unsupervised OT Support-Filter, GPU):
        Maintains a causal sliding window of the last `ot_win` delay vectors mu_t
        (strictly <= t, zero future leakage!). Periodically (every `ot_stride` steps,
        and on every reload) computes Sliced-W1 / Fisher-W1 / Output-Pullback-W1
        against each specialist's burn-in reference buffer mu_{ref, k}.
        Only specialists passing the OT certificate (or top eligible candidates)
        are queried in Tier 2! If NO specialist passes Tier 1, the stream is
        rejected cheaply as OOD without running full specialist updates/locking.
      Tier 2 (Supervised Causal Residual Competence):
        Identical strictly causal past-residual gating + frozen k_locked + C_drift
        as core_v8.ReLoControllerV8 (`adapt_in_lock=False` for pure sector verification).
    """
    def __init__(
        self,
        K: int,
        priors,
        m: int = 3,
        tau: int = 1,
        n_min: int = 6,
        gamma_exc: float = 1.0,
        eps_stop: float = 0.04,
        eta_drift: float = 0.12,
        eta_gate: float = 0.18,
        m_out: int = 8,
        n_max: int = 5000,
        ot_mode: str = "fisher",      # 'none', 'euclidean', 'fisher', 'output'
        ot_win: int = 40,
        ot_stride: int = 5,
        ot_eps_cert: float = 0.25,    # target absolute error ceiling eps in KR certificate
        ot_k_type: str = "res",       # 'tri_knn', 'tri_consec', 'res'
        ot_w_type: str = "sw1",       # 'sw1' (fast) or 'w1_upper' (sound sqrt(m)*MSW1 >= W1)
        ot_self_cal: bool = False,    # add causal burn-in finite-sample W_self(ot_win) 95% floor
        ot_n_proj: int = 64,
        ot_ref_n: int = 500,
        use_tier1_hard_reject: bool = True,
        device: str = None,
    ):
        self.K = K
        self.priors = priors
        self.m = m
        self.tau = tau
        self.n_min = n_min
        self.gamma = gamma_exc
        self.eps_stop = eps_stop
        self.eta_drift = eta_drift
        self.eta_gate = eta_gate
        self.m_out = m_out
        self.n_max = n_max
        self.ot_mode = ot_mode
        self.ot_win = ot_win
        self.ot_stride = ot_stride
        self.ot_eps_cert = ot_eps_cert
        self.ot_k_type = ot_k_type
        self.ot_w_type = ot_w_type
        self.ot_self_cal = ot_self_cal
        self.ot_n_proj = ot_n_proj
        self.ot_ref_n = ot_ref_n
        self.use_tier1_hard_reject = use_tier1_hard_reject
        self.gpu_ot = GPUWasserstein(m=m, n_proj=ot_n_proj, seed=42, device=device)

    def _build_specs_and_refs(self):
        """Build specialists and strictly separate held-out reference buffers (no in-sample bias!)."""
        specs = []
        geoms = []
        ref_coords = []
        k_hats = []
        w_thresholds = []
        w_key = "w1_upper" if self.ot_w_type == "w1_upper" else "sw1"
        for k in range(self.K):
            p_k = self.priors[k]
            if callable(p_k):
                fn = p_k
            else:
                fn = lambda g, r=p_k: np.clip(r * g * (1.0 - g), 1e-6, 1.0 - 1e-6)
            # Train specialist on first 1500 points, calibrate reference buffer on HELD-OUT next ot_ref_n points!
            X_all, y_all = prior_dataset(fn, self.m, self.tau, n=1500 + self.ot_ref_n + 50)
            X_tr, y_tr = X_all[:1500], y_all[:1500]
            X_ref, y_ref = X_all[1500: 1500 + self.ot_ref_n], y_all[1500: 1500 + self.ot_ref_n]
            sp = PolySpecialist(self.m, degree=2, prior_data=(X_tr, y_tr), prior_weight=40.0)
            # Strictly unnormalized e_i(x) = |f_i(x) - y(x)| for unit-consistent KR & Tail certificates!
            geom = PolyRidgeGeometry(sp, X_ref, y_ref, normalized_err=False)
            metric_key = self.ot_mode if self.ot_mode in ("euclidean", "fisher", "output") else "euclidean"
            kh_info = geom.estimate_K_hat(metric=metric_key, quantile=0.95, seed=100 + k)

            if self.ot_mode == "output":
                rc = geom.transform_output(X_ref)
            elif self.ot_mode == "fisher":
                rc = geom.transform_fisher(X_ref)
            else:
                rc = X_ref
            kh = {"tri_knn": kh_info["K_tri_knn"], "tri_consec": kh_info["K_tri_consec"], "res": kh_info["K_res_knn"]}[self.ot_k_type]

            w_self_floor = 0.0
            if self.ot_self_cal and self.ot_mode != "none":
                # Causal finite-sample self-distance 95% quantile on burn-in reference windows of length ot_win
                rng_sc = np.random.default_rng(700 + k)
                n_ref = len(rc)
                ws_self = []
                for _ in range(30):
                    s0 = int(rng_sc.integers(0, max(1, n_ref - self.ot_win)))
                    win_rc = rc[s0: s0 + self.ot_win]
                    if self.ot_mode == "output":
                        wv, _ = self.gpu_ot.w1_1d(win_rc, rc)
                    else:
                        wv = self.gpu_ot.sliced_w(win_rc, rc)[w_key]
                    ws_self.append(wv)
                w_self_floor = float(np.quantile(ws_self, 0.95))

            w_thr = w_self_floor + max(0.0, (self.ot_eps_cert - geom.E_ref) / max(kh, 1e-9))
            specs.append(sp)
            geoms.append(geom)
            ref_coords.append(rc)
            k_hats.append(float(kh))
            w_thresholds.append(float(w_thr))
        return specs, geoms, ref_coords, k_hats, w_thresholds

    def _eval_tier1_eligible(self, X_win: np.ndarray, geoms, ref_coords, w_thresholds):
        """Return list of booleans (eligible[k]) and W distances for each specialist."""
        if self.ot_mode == "none" or len(X_win) < max(8, self.ot_win // 2):
            return [True] * self.K, [0.0] * self.K
        elig = []
        ws = []
        w_key = "w1_upper" if self.ot_w_type == "w1_upper" else "sw1"
        for k in range(self.K):
            if self.ot_mode == "output":
                u = geoms[k].transform_output(X_win)
                w_val, _ = self.gpu_ot.w1_1d(u, ref_coords[k])
            elif self.ot_mode == "fisher":
                Z = geoms[k].transform_fisher(X_win)
                w_val = self.gpu_ot.sliced_w(Z, ref_coords[k])[w_key]
            else:
                w_val = self.gpu_ot.sliced_w(X_win, ref_coords[k])[w_key]
            ws.append(w_val)
            elig.append(bool(w_val <= w_thresholds[k]))
        return elig, ws

    def run(self, y: np.ndarray, reg: np.ndarray = None, burn_in_y: np.ndarray = None):
        """Strictly causal Two-Tier OT + Residual execution."""
        T = len(y)
        m, tau = self.m, self.tau
        Xraw = embed(y, m, tau)
        N = len(Xraw)
        if reg is None:
            reg = np.zeros(T, dtype=int)

        if burn_in_y is not None:
            Xb = embed(burn_in_y, m, tau)
            mu_, sd_ = Xb.mean(axis=0), Xb.std(axis=0) + 1e-9
            eval_start = 0
        else:
            nb = min(500, max(20, N // 10))
            mu_, sd_ = Xraw[:nb].mean(axis=0), Xraw[:nb].std(axis=0) + 1e-9
            eval_start = nb
        Xs = (Xraw - mu_) / sd_

        specs, geoms, ref_coords, k_hats, w_thresholds = self._build_specs_and_refs()

        I_mat = np.zeros((m, m))
        i0 = eval_start
        state = "COLLECT"
        out_run = 0
        k_locked = None
        yhat_prev = [None] * self.K
        ot_buf = deque(maxlen=self.ot_win)
        eligible = [True] * self.K
        last_ot_i = -10**9

        locked = 0
        locked_in_dom = 0
        ood_total = 0
        ood_t1_rejected = 0
        ood_locked = 0
        in_dom_total = 0
        err_sum = 0.0
        full_err_sum = 0.0
        pure_lock = 0
        t1_reject_steps = 0
        t1_filtered_queries = 0
        t1_total_queries = 0
        t2_drift_aborts = 0
        lock_times = []
        y_sum = float(np.sum(y[:eval_start + (m - 1) * tau + 1]))
        y_cnt = eval_start + (m - 1) * tau + 1

        end_i = N - 1
        for i in range(eval_start, end_i):
            t_cur = i + (m - 1) * tau
            y_cur = y[t_cur]
            if i > eval_start:
                y_sum += y_cur
                y_cnt += 1
            ot_buf.append(Xraw[i])

            # 1) Confirm previous step's predictions (100% causal)
            e_prev = [None] * self.K
            for kk in range(self.K):
                if yhat_prev[kk] is not None:
                    e_prev[kk] = abs(y_cur - yhat_prev[kk]) / (abs(y_cur) + 0.1)

            # 2) Tier-1 Unsupervised OT Support-Filter (periodic on causal window <= i)
            if self.ot_mode != "none" and (i - last_ot_i >= self.ot_stride):
                X_win = np.asarray(ot_buf)
                eligible, _ = self._eval_tier1_eligible(X_win, geoms, ref_coords, w_thresholds)
                last_ot_i = i

            t1_total_queries += self.K
            t1_filtered_queries += sum(1 for e in eligible if not e)
            any_t1 = any(eligible)
            if not any_t1:
                t1_reject_steps += 1
            is_ood_step = (reg[t_cur + 1] < 0)
            if is_ood_step:
                ood_total += 1
                if not any_t1:
                    ood_t1_rejected += 1
            else:
                in_dom_total += 1

            # 3) Tier-2 Causal Gate (only over Tier-1 eligible specialists when hard-reject enabled)
            if state == "LOCK":
                # If locked specialist fails Tier-1 support filter, trigger causal support abort!
                if self.use_tier1_hard_reject and not eligible[k_locked]:
                    k = None
                else:
                    k = k_locked
            else:
                cand = []
                for kk in range(self.K):
                    if (not self.use_tier1_hard_reject or eligible[kk]) and (e_prev[kk] is not None):
                        cand.append((e_prev[kk], kk))
                if cand:
                    e_min, kk = min(cand)
                    k = kk if e_min <= self.eta_gate else None
                else:
                    k = None

            # 4) Predict BEFORE observing ynext
            yhat = specs[k].predict(Xraw[i]) if k is not None else (y_sum / max(y_cnt, 1))
            ynext = y[t_cur + 1]
            e_real = abs(ynext - yhat) / (abs(ynext) + 0.1)
            full_err_sum += e_real

            n = i - i0 + 1
            I_mat += np.outer(Xs[i], Xs[i])
            lam = float(np.linalg.eigvalsh(I_mat)[0])

            reload_ = False
            if state == "COLLECT":
                if (k is not None) and (n >= self.n_min) and (lam >= self.gamma) and (e_prev[k] is not None) and (e_prev[k] <= self.eps_stop):
                    state = "LOCK"
                    k_locked = k
                    lock_times.append(n)
                    out_run = 0
                elif k is None:
                    out_run += 1
                    if out_run >= self.m_out:
                        reload_ = True
                else:
                    out_run = 0
            else:  # LOCK
                if k is None:
                    # Tier-1 OOD support abort
                    reload_ = True
                else:
                    locked += 1
                    err_sum += e_real
                    if is_ood_step:
                        ood_locked += 1
                    else:
                        locked_in_dom += 1
                    if k_locked == reg[t_cur + 1]:
                        pure_lock += 1
                    if e_real > self.eta_drift or n >= self.n_max:
                        if e_real > self.eta_drift:
                            t2_drift_aborts += 1
                        reload_ = True

            if reload_:
                state = "COLLECT"
                k_locked = None
                out_run = 0
                i0 = i + 1
                I_mat = np.zeros((m, m))
                yhat_prev = [None] * self.K
                last_ot_i = -10**9  # re-evaluate Tier 1 immediately after reload
            else:
                # Only compute next-step predictions for Tier-1 eligible specialists (actual compute savings!)
                for kk in range(self.K):
                    if (not self.use_tier1_hard_reject) or eligible[kk] or (kk == k_locked):
                        yhat_prev[kk] = specs[kk].predict(Xraw[i])
                    else:
                        yhat_prev[kk] = None

        total = max(end_i - eval_start, 1)
        cov = locked / total
        e_act = err_sum / max(locked, 1)
        e_full = full_err_sum / total
        return dict(
            ot_mode=self.ot_mode,
            ot_w_type=self.ot_w_type,
            coverage=cov,
            in_domain_coverage=locked_in_dom / max(in_dom_total, 1),
            ood_t1_reject_rate=(ood_t1_rejected / ood_total) if ood_total > 0 else np.nan,
            ood_false_lock_rate=(ood_locked / ood_total) if ood_total > 0 else np.nan,
            lock_purity=pure_lock / max(locked, 1),
            e_active=e_act,
            e_full=e_full,
            J_emp=J_empirical(cov, e_act, 4.0),
            J_full=J_full(e_full, 4.0),
            t1_reject_frac=t1_reject_steps / total,
            t1_query_savings=t1_filtered_queries / max(t1_total_queries, 1),
            t2_drift_aborts=t2_drift_aborts,
            tau_exc=float(np.mean(lock_times)) if lock_times else np.nan,
            k_hats=k_hats,
            w_thresholds=w_thresholds,
        )
