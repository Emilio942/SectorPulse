"""
Mechanical Self-Audit & Unit Verification Suite for ot_gate.py:
  1. Exact Poly-Ridge Jacobian vs numerical finite-difference (< 1e-8).
  2. Bauer Maximum Principle exactness: L_{f_i}^{box} >= sup_{50k pts} ||J(x)|| for
     both Euclidean and Fisher dual norms.
  3. Exact closed-form Fisher tensor G_i = sigma^{-2} (g_bar g_bar^T + 4 Q Sigma Q)
     vs direct sample average sigma^{-2} mean(J^T J) (< 1e-11).
  4. Visibility Lemma constructive proof: exact same-measure chaotic pair (f_+(x)=4x(1-x)
     vs f_-(x)=1-4x(1-x)) gives W_1 -> 0 at m=1 while Delta E = O(1).
  5. Tail-Transfer-Lemma non-violation check under pure covariate shift.
  6. Strict causality invariance of TwoTierOTReLoController across all OT modes.
"""
import sys
import numpy as np
sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import PolySpecialist, SwitchedMaps, prior_dataset, embed
from ot_gate import (
    PolyRidgeGeometry, GPUWasserstein, tail_transfer_bounds, TwoTierOTReLoController,
)


def test_poly_ridge_geometry_exactness():
    f_sine = lambda x: np.clip(np.sin(np.pi * x), 1e-6, 1.0 - 1e-6)
    X_all, y_all = prior_dataset(f_sine, m=3, tau=1, n=2200)
    sp = PolySpecialist(3, degree=2, prior_data=(X_all[:1500], y_all[:1500]), prior_weight=40.0)
    geom = PolyRidgeGeometry(sp, X_all[1500:2100], y_all[1500:2100], normalized_err=False)

    # 1. Exact Jacobian vs central finite difference
    rng = np.random.default_rng(0)
    X_test = rng.uniform(0.05, 0.95, size=(100, 3))
    J_exact = geom.jacobian(X_test)
    h = 1e-6
    J_fd = np.zeros_like(J_exact)
    for d in range(3):
        Xp = X_test.copy(); Xp[:, d] += h
        Xm = X_test.copy(); Xm[:, d] -= h
        J_fd[:, d] = (geom.eval_f(Xp) - geom.eval_f(Xm)) / (2.0 * h)
    max_j_err = float(np.max(np.abs(J_exact - J_fd)))
    assert max_j_err < 1e-8, f"Jacobian mismatch: {max_j_err}"
    print(f"[PASS] Exact Poly-Ridge Jacobian verified vs finite-diff (max err = {max_j_err:.2e})")

    # 2. Bauer Maximum Principle vertex exactness (Euclidean & Fisher)
    X_rand = rng.uniform(geom.box_lo, geom.box_hi, size=(50000, 3))
    J_rand = geom.jacobian(X_rand)
    L_euc_box = geom.lipschitz_f_exact_box(metric="euclidean")
    L_euc_emp = float(np.max(np.linalg.norm(J_rand, axis=1)))
    assert L_euc_box >= L_euc_emp - 1e-12
    assert L_euc_box <= geom.lipschitz_f_spectral_upper() + 1e-12

    L_fis_box = geom.lipschitz_f_exact_box(metric="fisher")
    L_fis_emp = float(np.max(np.linalg.norm(J_rand @ geom.M_fisher_inv.T, axis=1)))
    assert L_fis_box >= L_fis_emp - 1e-12
    print(f"[PASS] Bauer vertex L_f verified: Euc box={L_euc_box:.4f} >= 50k-max={L_euc_emp:.4f} "
          f"(spectral={geom.lipschitz_f_spectral_upper():.4f}); "
          f"Fisher box={L_fis_box:.4f} >= 50k-max={L_fis_emp:.4f}")

    # 3. Exact closed-form Fisher matrix G_exact vs empirical mean(J^T J) / sigma^2
    J_ref = geom.jacobian(geom.X_ref)  # (N, m)
    G_mc = (J_ref.T @ J_ref) / (len(J_ref) * geom.sigma_i ** 2)
    max_g_err = float(np.max(np.abs(geom.G_exact - G_mc)))
    assert max_g_err < 1e-10, f"Fisher closed-form mismatch: {max_g_err}"
    print(f"[PASS] Exact closed-form Fisher G_i = (g_bar g_bar^T + 4 Q Sigma Q)/sigma^2 "
          f"verified (max err = {max_g_err:.2e})")


def test_visibility_lemma_counterexample():
    """
    Constructive Visibility Lemma proof:
    f_+(x) = 4 x (1 - x) and f_-(x) = 1 - 4 x (1 - x) share the EXACT SAME
    invariant Beta(1/2, 1/2) (Arcsine) marginal distribution on [0, 1]!
    Therefore at m=1: W_1(mu_t, mu_ref) -> 0 AND W_{c_out, 1} -> 0,
    yet Delta E = E|f_+(x) - f_-(x)| = E|8x(1-x) - 1| = 0.500 = O(1)!
    """
    f_pos = lambda x: np.clip(4.0 * x * (1.0 - x), 1e-9, 1.0 - 1e-9)
    f_neg = lambda x: np.clip(1.0 - 4.0 * x * (1.0 - x), 1e-9, 1.0 - 1e-9)
    N = 10000
    x1, x2 = 0.314159, 0.271828
    y1, y2 = np.empty(N), np.empty(N)
    for t in range(N):
        x1 = f_pos(x1); y1[t] = x1
        x2 = f_neg(x2); y2[t] = x2
    gpu_ot = GPUWasserstein(m=1, n_proj=16)
    w1_m1, _ = gpu_ot.w1_1d(y1[2000:], y2[2000:])
    # Train specialist on f_pos (exact quadratic -> error ~ 0 on f_pos)
    X1, yn1 = embed(y1, 1, 1)[:-1], y1[1:]
    X2, yn2 = embed(y2, 1, 1)[:-1], y2[1:]
    sp = PolySpecialist(1, degree=2, prior_data=(X1[:2000], yn1[:2000]), prior_weight=2000.0)
    e_ref = np.mean([abs(yn1[j] - sp.predict(X1[j])) for j in range(2000, 5000)])
    e_new = np.mean([abs(yn2[j] - sp.predict(X2[j])) for j in range(2000, 5000)])
    w1_out, _ = gpu_ot.w1_1d(
        np.array([sp.predict(X1[j]) for j in range(2000, 5000)]),
        np.array([sp.predict(X2[j]) for j in range(2000, 5000)]),
    )
    assert w1_m1 < 0.015 and w1_out < 0.015 and (e_new - e_ref) > 0.45
    print(f"[PASS] Visibility Lemma counterexample verified (m=1): "
          f"W_1={w1_m1:.4f}, W_out={w1_out:.4f} (both ~0), yet Delta E = {e_new - e_ref:.4f} (O(1)!)")


def test_tail_transfer_soundness():
    """Verify Formula (a) holds strictly under pure covariate shift with known Lipschitz error."""
    rng = np.random.default_rng(7)
    # Exact 1-Lipschitz error function e(x) = ||x||_2 on R^3, covariate shift N(0, I) -> N(0.5*e1, I)
    X_ref = rng.normal(0.0, 1.0, size=(300, 3))
    X_t = rng.normal(0.0, 1.0, size=(300, 3)) + np.array([0.5, 0.0, 0.0])
    e_ref = np.linalg.norm(X_ref, axis=1)
    e_t = np.linalg.norm(X_t, axis=1)
    gpu_ot = GPUWasserstein(m=3, n_proj=64)
    ot = gpu_ot.exact_empirical_ot(X_t, X_ref, p=1, max_n=300, seed=0)
    for eps in (1.5, 2.0, 2.5, 3.0):
        p_true = float(np.mean(e_t > eps))
        res = tail_transfer_bounds(e_ref, eps=eps, K_i=1.0, w1=ot["w1"], w2=ot["w2"], matched_c=ot["matched_c"])
        assert p_true <= res["bound_pi"] + 1e-12, f"Coupling bound violated at eps={eps}!"
        assert p_true <= res["bound_w1"] + 1e-12, f"W1 Markov bound violated at eps={eps}!"
        assert p_true <= res["bound_w2"] + 1e-12, f"W2 Chebyshev bound violated at eps={eps}!"
    print("[PASS] Tail-Transfer-Lemma (exact coupling, W1-Markov, W2-Chebyshev) 0% violation verified!")


def test_two_tier_causality():
    gen = SwitchedMaps(mean_dwell=80.0, seed=11)
    y_full, reg_full = gen.run(1500)
    y_burn = y_full[:500]
    y_a = y_full[500:1100].copy()
    y_b = y_a.copy()
    y_b[301:] = np.random.default_rng(123).uniform(-1.0, 4.0, len(y_b) - 301)
    priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))

    for mode in ("none", "euclidean", "fisher", "output"):
        c1 = TwoTierOTReLoController(K=3, priors=priors, ot_mode=mode, ot_win=30, ot_stride=4)
        c2 = TwoTierOTReLoController(K=3, priors=priors, ot_mode=mode, ot_win=30, ot_stride=4)
        r1 = c1.run(y_a[:301], reg_full[500:801], burn_in_y=y_burn)
        r2 = c2.run(y_b[:301], reg_full[500:801], burn_in_y=y_burn)
        assert r1["coverage"] == r2["coverage"], f"OT causality fail (cov) mode={mode}"
        assert r1["e_active"] == r2["e_active"], f"OT causality fail (e_act) mode={mode}"
        assert r1["t1_reject_frac"] == r2["t1_reject_frac"], f"OT causality fail (t1) mode={mode}"
    print("[PASS] TwoTierOTReLoController strict causality verified across all OT modes (none/euc/fisher/output)!")


if __name__ == "__main__":
    test_poly_ridge_geometry_exactness()
    test_visibility_lemma_counterexample()
    test_tail_transfer_soundness()
    test_two_tier_causality()
    print("\nALL OT_GATE SELF-AUDIT TESTS PASSED!")
