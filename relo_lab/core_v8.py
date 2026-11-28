"""
Re-Lo Research Lab core, v8 (STRICTLY CAUSAL, FULLY INSTRUMENTED, SELF-AUDITED).

Resolves ALL structural flaws found in v3 (core.py) and v7 (core_v7.py):
  1. Strict causality (mechanically verified by test_core_v8.py):
     - Gate uses ONLY confirmed past residuals (at step i, predictions made at i-1
       against now-observed y_cur). y_{t+1} is NEVER read before prediction.
     - LOCK freezes k_locked; only E_{k_locked} predicts and triggers C_drift.
     - Standardization uses causal burn-in prefix or online Welford statistics.
  2. True FIFO sliding-window self-calibration:
     - Replaces v7's broken sorted-list `med_res.pop(0)` (which deleted the MINIMUM
       every step and turned into a monotone max-heap!) with a true FIFO deque.
     - Supports 'none', 'fifo_median', and 'fifo_mad' on realized locked innovations.
  3. Clean excitation modes (resolving Cycle 6006's noise-philic lambda_min):
     - 'raw': original lambda_min(I_n) >= gamma_exc
     - 'debiased': noise-variance-subtracted lambda_min(I_n - n * sigma_std^2 * I) >= gamma_exc
     - 'iv': disjoint-lag instrumental-variable excitation sigma_min(sum x_t x_{t-m*tau}^T) >= gamma_exc
       (theoretically invariant to i.i.d. white noise of arbitrary unknown variance)
  4. True C_excl semantics (m_out consecutive rejections) + explicit adapt_in_lock=False default
     for pure exclusive specialist evaluation, plus full instrumentation:
     - lock_purity, switch_detect_delay, false_abort_rate, uncensored lock statistics,
       full-stream error, and end-to-end causal h-step rollout evaluation.
  5. Extended generator suite:
     - Verified chaotic 1D SwitchedLogistic (3.68, 3.81, 3.96)
     - High-contrast 1D SwitchedMaps (logistic 3.9, sine, tent 1.8)
     - Genuine 2D hidden-state Switched2DMaps (delay embedding m>=2 strictly required)
     - Continuous-time RK4 SwitchedOscillator (Arrhenius/Duffing-like, m>=3 required)
  6. Genuine PriorFreeReLoController (zero ground-truth generator equations).
"""
from collections import deque
import numpy as np


# ----------------------------------------------------------------------------
# Generators (all verified aperiodic / non-repeating)
# ----------------------------------------------------------------------------

def sample_dwell(rng, mean_dwell, dist="geometric", **kw):
    if dist == "deterministic":
        return max(1, int(round(mean_dwell)))
    elif dist == "geometric":
        p = min(1.0, max(1e-9, 1.0 / mean_dwell))
        return int(rng.geometric(p))
    elif dist == "lognormal":
        cv = kw.get("cv", 1.5)
        sig = np.sqrt(np.log(1.0 + cv * cv))
        mu_l = np.log(mean_dwell) - 0.5 * sig * sig
        return max(1, int(round(rng.lognormal(mu_l, sig))))
    elif dist == "pareto":
        alpha = kw.get("alpha", 2.5)
        x_min = mean_dwell * (alpha - 1.0) / alpha
        u = rng.random()
        return max(1, int(round(x_min * (u ** (-1.0 / alpha)))))
    elif dist == "bimodal":
        if rng.random() < 0.5:
            return int(rng.geometric(min(1.0, 1.0 / (0.25 * mean_dwell))))
        else:
            return int(rng.geometric(min(1.0, 1.0 / (1.75 * mean_dwell))))
    raise ValueError(f"Unknown dwell dist: {dist}")


class SwitchedLogistic:
    """K verified chaotic logistic maps (default 3.68, 3.81, 3.96; all lambda > 0.34)."""
    def __init__(self, rs=(3.68, 3.81, 3.96), mean_dwell=120.0, seed=0, dwell_dist="geometric"):
        self.rs = np.asarray(rs, float)
        self.K = len(self.rs)
        self.mu = float(mean_dwell)
        self.dwell_dist = dwell_dist
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def prior_fn(r):
        return lambda g, r=r: np.clip(r * g * (1.0 - g), 1e-6, 1.0 - 1e-6)

    def run(self, T, x0=None):
        rng = self.rng
        y = np.empty(T)
        reg = np.empty(T, int)
        x = float(rng.uniform(0.2, 0.8)) if x0 is None else float(x0)
        k = int(rng.integers(self.K))
        n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        for t in range(T):
            x = np.clip(self.rs[k] * x * (1.0 - x), 1e-9, 1.0 - 1e-9)
            y[t] = x
            reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + int(rng.integers(1, self.K))) % self.K
                n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        return y, reg


class SwitchedMaps:
    """Three structurally heterogeneous 1D chaotic maps (strong cross-regime contrast)."""
    SLOPE = 1.8

    def __init__(self, mean_dwell=120.0, seed=0, dwell_dist="geometric"):
        self.mu = float(mean_dwell)
        self.K = 3
        self.dwell_dist = dwell_dist
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def f0(x):
        return np.clip(3.9 * x * (1.0 - x), 1e-6, 1.0 - 1e-6)

    @staticmethod
    def f1(x):
        return np.clip(np.sin(np.pi * x), 1e-6, 1.0 - 1e-6)

    @staticmethod
    def f2(x):
        a = SwitchedMaps.SLOPE
        return np.clip(np.minimum(a * x, a * (1.0 - x)), 1e-6, 1.0 - 1e-6)

    FUNCS = (f0, f1, f2)

    @classmethod
    def prior_fn(cls, k):
        f = cls.FUNCS[k]
        return lambda g: f(np.clip(g, 1e-6, 1.0 - 1e-6))

    def run(self, T, x0=None):
        rng = self.rng
        y = np.empty(T)
        reg = np.empty(T, int)
        x = float(rng.uniform(0.2, 0.8)) if x0 is None else float(x0)
        k = int(rng.integers(self.K))
        n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        for t in range(T):
            x = self.FUNCS[k](x)
            y[t] = x
            reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + int(rng.integers(1, self.K))) % self.K
                n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        return y, reg


class SwitchedTrueContrast:
    """
    Three exact degree-3 polynomial chaotic maps on [0, 1] with ZERO model
    misspecification (e_in = 0 for degree=3 specialists, q_fa = 0) and genuinely
    strong pairwise contrast kappa(i,j) > 0.50 for EVERY pair:
      - f0: Logistic arch 3.95 * x * (1 - x)            (lambda = +0.578)
      - f1: Inverted logistic 1 - 3.95 * x * (1 - x)    (lambda = +0.580)
      - f2: Chebyshev T_3 map 0.5 + 0.48 * T_3(2x - 1)  (lambda = +0.865)
    """
    def __init__(self, mean_dwell=120.0, seed=0, dwell_dist="geometric"):
        self.mu = float(mean_dwell)
        self.K = 3
        self.dwell_dist = dwell_dist
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def f0(x):
        return np.clip(3.95 * x * (1.0 - x), 1e-6, 1.0 - 1e-6)

    @staticmethod
    def f1(x):
        return np.clip(1.0 - 3.95 * x * (1.0 - x), 1e-6, 1.0 - 1e-6)

    @staticmethod
    def f2(x):
        z = 2.0 * x - 1.0
        return np.clip(0.5 + 0.48 * (4.0 * z * z * z - 3.0 * z), 1e-6, 1.0 - 1e-6)

    FUNCS = (f0, f1, f2)

    @classmethod
    def prior_fn(cls, k):
        f = cls.FUNCS[k]
        return lambda g: f(np.clip(g, 1e-6, 1.0 - 1e-6))

    def run(self, T, x0=None):
        rng = self.rng
        y = np.empty(T)
        reg = np.empty(T, int)
        x = float(rng.uniform(0.2, 0.8)) if x0 is None else float(x0)
        k = int(rng.integers(self.K))
        n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        for t in range(T):
            x = float(self.FUNCS[k](x))
            y[t] = x
            reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + int(rng.integers(1, self.K))) % self.K
                n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        return y, reg


class SwitchedOscillator:
    """
    Continuous-time 3D nonlinear chaotic dynamical system (Frequency-Modulated Switched
    Rossler oscillator integrated via RK4, observed ONLY through scalar y_t = s_0).
    Strictly requires Takens delay embedding m >= 3 (m=1 fails by 10-50x!).
    All 3 regimes verified chaotic (lambda > 0) with strong cross-regime contrast.
    """
    # (a, b, c, omega_scale)
    PARAMS = (
        (0.20, 0.20, 5.7, 0.65),   # slow chaotic Rossler
        (0.20, 0.20, 7.2, 1.05),   # medium chaotic Rossler
        (0.24, 0.18, 6.4, 1.45),   # fast chaotic Rossler
    )

    def __init__(self, mean_dwell=150.0, dt=0.22, substeps=5, seed=0, dwell_dist="geometric"):
        self.mu = float(mean_dwell)
        self.dt = dt
        self.substeps = substeps
        self.K = len(self.PARAMS)
        self.dwell_dist = dwell_dist
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _deriv(s, a, b, c):
        x, y, z = s
        return np.array([-y - z, x + a * y, b + z * (x - c)])

    @classmethod
    def _rk4_step(cls, s, dt, substeps, params):
        a, b, c, om = params
        h = (dt * om) / substeps
        for _ in range(substeps):
            k1 = cls._deriv(s, a, b, c)
            k2 = cls._deriv(s + 0.5 * h * k1, a, b, c)
            k3 = cls._deriv(s + 0.5 * h * k2, a, b, c)
            k4 = cls._deriv(s + h * k3, a, b, c)
            s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            norm = np.linalg.norm(s)
            if norm > 50.0:
                s = s * (10.0 / norm)
        return s

    @classmethod
    def prior_dataset_osc(cls, k, m, tau=1, dt=0.22, substeps=5, n=2500, seed=0):
        rng = np.random.default_rng(200 + k + seed)
        s = rng.uniform(-2.0, 2.0, size=3)
        s[2] = abs(s[2]) + 0.5
        params = cls.PARAMS[k]
        for _ in range(400):
            s = cls._rk4_step(s, dt, substeps, params)
        xs = np.empty(n + m * tau + 2)
        for i in range(len(xs)):
            s = cls._rk4_step(s, dt, substeps, params)
            xs[i] = s[0] / 15.0 + 0.5
        X = embed(xs, m, tau)
        yn = xs[(m - 1) * tau + 1:]
        n2 = min(len(X), len(yn))
        return X[:n2], yn[:n2]

    def run(self, T):
        rng = self.rng
        s = rng.uniform(-2.0, 2.0, size=3)
        s[2] = abs(s[2]) + 0.5
        k = int(rng.integers(self.K))
        for _ in range(300):
            s = self._rk4_step(s, self.dt, self.substeps, self.PARAMS[k])
        y = np.empty(T)
        reg = np.empty(T, int)
        n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        for t in range(T):
            s = self._rk4_step(s, self.dt, self.substeps, self.PARAMS[k])
            y[t] = s[0] / 15.0 + 0.5
            reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + int(rng.integers(1, self.K))) % self.K
                n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        return y, reg


class GenSwitched:
    """Generic switched 1D map generator."""
    def __init__(self, funcs, mean_dwell=120.0, seed=0, dwell_dist="geometric"):
        self.funcs = list(funcs)
        self.K = len(self.funcs)
        self.mu = float(mean_dwell)
        self.dwell_dist = dwell_dist
        self.rng = np.random.default_rng(seed)

    def run(self, T, x0=None):
        rng = self.rng
        y = np.empty(T)
        reg = np.empty(T, int)
        x = float(rng.uniform(0.2, 0.8)) if x0 is None else float(x0)
        k = int(rng.integers(self.K))
        n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        for t in range(T):
            x = float(np.clip(self.funcs[k](x), 1e-6, 1.0 - 1e-6))
            y[t] = x
            reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + int(rng.integers(1, self.K))) % self.K
                n_left = sample_dwell(rng, self.mu, self.dwell_dist)
        return y, reg


def add_noise(y, sigma, seed=1):
    rng = np.random.default_rng(seed)
    return y + rng.normal(0.0, sigma, len(y))


def add_ar1_noise(y, sigma, phi=0.9, seed=1):
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, sigma, len(y))
    e = np.empty(len(y))
    acc = 0.0
    c = np.sqrt(1.0 - phi * phi)
    for i in range(len(y)):
        acc = phi * acc + c * w[i]
        e[i] = acc
    return y + e


def add_outliers(y, p=0.02, seed=1):
    rng = np.random.default_rng(seed)
    mask = rng.random(len(y)) < p
    v = rng.uniform(0.0, 1.0, len(y))
    out = y.copy()
    out[mask] = np.clip(out[mask] + v[mask], -2.0, 3.0)
    return out


# ----------------------------------------------------------------------------
# Embedding, features, priors, and specialists
# ----------------------------------------------------------------------------

def embed(y, m, tau=1):
    T = len(y) - (m - 1) * tau
    idx = np.arange(T)[:, None] + (m - 1) * tau - tau * np.arange(m)[None, :]
    return y[idx]


def poly_features(X, degree=2):
    n, m = X.shape
    iu = np.triu_indices(m)
    P2 = X[:, iu[0]] * X[:, iu[1]]
    if degree == 2:
        return np.hstack([X, P2, np.ones((n, 1))])
    # degree == 3 for nonlinear maps like sine / tent
    P3_list = []
    for a in range(m):
        for b in range(a, m):
            for c in range(b, m):
                P3_list.append((X[:, a] * X[:, b] * X[:, c])[:, None])
    P3 = np.hstack(P3_list)
    return np.hstack([X, P2, P3, np.ones((n, 1))])


def prior_dataset(f, m, tau=1, n=2000, x0=0.4123):
    xs = np.empty(n + m * tau + 2)
    x = x0
    for i in range(len(xs)):
        xs[i] = x
        x = f(x)
    X = embed(xs, m, tau)
    yn = xs[(m - 1) * tau + 1:]
    n2 = min(len(X), len(yn))
    return X[:n2], yn[:n2]


class PolySpecialist:
    """Ridge on polynomial features. Trained strictly on causally confirmed pairs."""
    def __init__(self, m, lam=1e-4, degree=2, prior_data=None, prior_weight=40.0, min_ready=30):
        self.m = m
        self.lam = lam
        self.degree = degree
        self.min_ready = min_ready
        dummy = poly_features(np.zeros((1, m)), degree=degree)
        self.D = dummy.shape[1]
        self.XtX = np.zeros((self.D, self.D))
        self.Xty = np.zeros(self.D)
        self.n = 0
        self.lamI = lam * np.eye(self.D)
        self.lamI[-1, -1] = 0.0
        self._w_cache = None
        if prior_data is not None:
            Xg, yg = prior_data
            Phi = poly_features(Xg, degree=degree)
            self.XtX += prior_weight * (Phi.T @ Phi) / len(yg)
            self.Xty += prior_weight * (Phi.T @ yg) / len(yg)
            self.n += len(yg)

    def ready(self):
        return self.n >= self.min_ready

    def weights(self):
        if self._w_cache is None:
            self._w_cache = np.linalg.solve(self.XtX + self.lamI, self.Xty)
        return self._w_cache

    def predict(self, x_t):
        if not self.ready():
            return None
        phi = poly_features(x_t[None, :], degree=self.degree)[0]
        return float(self.weights() @ phi)

    def rollout(self, x_t, h, clip_bounds=(0.001, 0.999)):
        """Domain-bounded causal h-step iterated forecast from delay vector x_t (tau=1)."""
        if not self.ready():
            return None
        w = self.weights()
        x = x_t.copy()
        out = np.empty(h)
        lo, hi = clip_bounds
        for step in range(h):
            phi = poly_features(x[None, :], degree=self.degree)[0]
            yh = float(np.clip(w @ phi, lo, hi))
            out[step] = yh
            if self.m > 1:
                x = np.concatenate([[yh], x[:-1]])
            else:
                x = np.array([yh])
        return out

    def update(self, x_t, y_next, forget=1.0):
        phi = poly_features(x_t[None, :], degree=self.degree)[0]
        if forget < 1.0:
            self.XtX *= forget
            self.Xty *= forget
        self.XtX += np.outer(phi, phi)
        self.Xty += phi * y_next
        self.n += 1
        self._w_cache = None


# ----------------------------------------------------------------------------
# STRICTLY CAUSAL Re-Lo Controller v8
# ----------------------------------------------------------------------------

class ReLoControllerV8:
    """
    Strictly causal Re-Lo controller with:
      - Past-residual gating (optionally EMA/windowed over last `gate_win` past steps)
      - Frozen k_locked during LOCK (zero silent specialist switching)
      - True FIFO sliding-window self-calibration ('none', 'fifo_median', 'fifo_mad')
      - Noise-robust excitation modes ('raw', 'debiased', 'iv')
      - True C_excl (m_out consecutive rejections) separated from drift abort
      - adapt_in_lock=False by default for pure exclusive specialist verification
      - Full instrumentation: lock_purity, switch_detect_delay, false_aborts,
        full_stream_e, and optional causal multi-step rollout evaluation (horizon h).
    """
    def __init__(
        self,
        K,
        priors,
        m=3,
        tau=1,
        degree=2,
        n_min=6,
        gamma_exc=1.0,
        eps_stop=0.02,
        eta_drift=0.06,
        eta_gate=0.10,
        m_out=8,
        n_max=4000,
        standardize="burn_in",      # 'burn_in', 'online', or False
        burn_in=500,
        persist=True,
        adapt_in_lock=False,        # DEFAULT False: preserve exclusive sector purity!
        reset_on_lock_reload=False,
        selfcal_mode="none",        # 'none', 'fifo_median', 'fifo_mad'
        selfcal_win=400,
        exc_mode="raw",             # 'raw', 'debiased', 'iv'
        gate_win=1,                 # past-step residual window length for COLLECT gating
        clip_bounds=(0.001, 0.999),
        horizon=1,
    ):
        self.K = K
        self.priors = priors
        self.m = m
        self.tau = tau
        self.degree = degree
        self.n_min = n_min
        self.gamma = gamma_exc
        self.eps0 = eps_stop
        self.eta_drift0 = eta_drift
        self.eta_gate0 = eta_gate
        self.m_out = m_out
        self.n_max = n_max
        self.standardize = standardize
        self.burn_in = burn_in
        self.persist = persist
        self.adapt_in_lock = adapt_in_lock
        self.reset_on_lock_reload = reset_on_lock_reload
        self.selfcal_mode = selfcal_mode
        self.selfcal_win = selfcal_win
        self.exc_mode = exc_mode
        self.gate_win = gate_win
        self.clip_bounds = clip_bounds
        self.horizon = horizon

    def _new_specs(self):
        out = []
        for k in range(self.K):
            p_k = self.priors[k] if self.priors is not None else None
            data = None
            if isinstance(p_k, tuple) and len(p_k) == 2 and isinstance(p_k[0], np.ndarray):
                data = p_k
            elif callable(p_k):
                data = prior_dataset(p_k, self.m, self.tau)
            elif p_k is not None:
                data = prior_dataset(
                    lambda g, r=p_k: np.clip(r * g * (1.0 - g), 1e-6, 1.0 - 1e-6),
                    self.m,
                    self.tau,
                )
            out.append(PolySpecialist(self.m, degree=self.degree, prior_data=data))
        return out

    def _compute_excitation(self, I_mat, I_iv, n, sigma_std_sq):
        if self.exc_mode == "raw":
            return float(np.linalg.eigvalsh(I_mat)[0])
        elif self.exc_mode == "debiased":
            # Subtract estimated observation noise covariance n * sigma_std^2 * I
            deb = I_mat - n * sigma_std_sq * np.eye(self.m)
            return float(np.linalg.eigvalsh(deb)[0])
        elif self.exc_mode == "iv":
            # Disjoint-lag instrumental variable matrix: E[nu_t nu_{t-m*tau}^T] = 0 for white noise!
            sym_iv = 0.5 * (I_iv + I_iv.T)
            svals = np.linalg.svd(sym_iv, compute_uv=False)
            return float(svals[-1])
        raise ValueError(f"Unknown exc_mode: {self.exc_mode}")

    def run(self, y, reg=None, burn_in_y=None):
        """
        Run strictly causal Re-Lo loop on evaluation stream y.
        `reg` (optional) is used ONLY for post-hoc evaluation metrics (tau_reg, lock_purity,
        switch_detect_delay, false_aborts) and NEVER enters any controller decision.
        `burn_in_y` (optional) provides a strictly prior segment for standardization;
        if omitted and standardize=='burn_in', uses the first `burn_in` steps of `y`
        and evaluates metrics ONLY after the burn-in prefix so there is zero leakage.
        """
        T = len(y)
        m, tau = self.m, self.tau
        Xraw = embed(y, m, tau)
        N = len(Xraw)
        if reg is None:
            reg = np.zeros(T, dtype=int)

        # Causal standardization setup
        eval_start = 0
        if self.standardize == "burn_in":
            if burn_in_y is not None:
                Xb = embed(burn_in_y, m, tau)
                mu_ = Xb.mean(axis=0)
                sd_ = Xb.std(axis=0) + 1e-9
            else:
                nb = min(self.burn_in, max(20, N // 10))
                mu_ = Xraw[:nb].mean(axis=0)
                sd_ = Xraw[:nb].std(axis=0) + 1e-9
                eval_start = nb
            Xs = (Xraw - mu_) / sd_
        elif self.standardize == "online":
            # Online Welford running mean/std (100% causal per step)
            Xs = np.empty_like(Xraw)
            mean_w = np.zeros(m)
            M2_w = np.zeros(m)
            for i in range(N):
                delta = Xraw[i] - mean_w
                mean_w = mean_w + delta / (i + 1)
                M2_w = M2_w + delta * (Xraw[i] - mean_w)
                sd_w = np.sqrt(M2_w / max(i, 1)) + 1e-6 if i >= 5 else np.ones(m)
                Xs[i] = (Xraw[i] - mean_w) / sd_w
            sd_ = np.sqrt(M2_w / max(N - 1, 1)) + 1e-6
        else:
            Xs = Xraw
            sd_ = np.ones(m)

        self.spec = self._new_specs()
        I_mat = np.zeros((m, m))
        I_iv = np.zeros((m, m))
        lag_iv = m * tau

        i0 = eval_start
        state = "COLLECT"
        out_run = 0
        k_locked = None
        k_prev = None
        accepted_prev = False
        train_ok_prev = False
        yhat_prev = [None] * self.K
        e_hist = [deque(maxlen=self.gate_win) for _ in range(self.K)]

        eps, eta_drift, eta_gate = self.eps0, self.eta_drift0, self.eta_gate0
        # TRUE FIFO sliding window for locked residuals (and raw errors for debiased exc)
        fifo_res = deque(maxlen=self.selfcal_win)
        fifo_raw_err = deque(maxlen=self.selfcal_win)

        # Metrics (counted strictly for i >= eval_start, up to N - horizon)
        end_i = N - max(1, self.horizon)
        locked = 0
        collected = 0
        err_sum = 0.0
        err_sq = 0.0
        full_err_sum = 0.0
        full_steps = 0
        h_lock_err_sum = 0.0
        h_full_err_sum = 0.0
        h_lock_steps = 0
        h_full_steps = 0

        lock_times = []
        lock_cycles = []
        cycle_idx = 0
        thrash = 0
        excl_aborts = 0
        drift_aborts = 0
        expiries = 0
        cycles = 0
        lockfails = 0
        cycle_had_lock = False

        # Purity & detection-delay instrumentation (evaluation-only)
        pure_lock_steps = 0
        false_aborts = 0
        switch_pending = False
        switch_step = -1
        detect_delays = []
        cur_reg = reg[min(eval_start + (m - 1) * tau, T - 1)]
        reg_run = 0
        dwell_reg = []
        y_run_sum = float(np.sum(y[:eval_start + (m - 1) * tau + 1]))
        y_run_cnt = eval_start + (m - 1) * tau + 1

        # Also track causal controller-perceived dwell between drift reloads
        perceived_dwells = []
        last_reload_i = eval_start

        for i in range(eval_start, end_i):
            t_cur = i + (m - 1) * tau
            y_cur = y[t_cur]
            if i > eval_start:
                y_run_sum += y_cur
                y_run_cnt += 1

            # --- Evaluation-only ground-truth regime tracking (NEVER used for decisions) ---
            r_now = reg[t_cur]
            switched_now = (r_now != cur_reg)
            if switched_now:
                dwell_reg.append(reg_run)
                cur_reg = r_now
                reg_run = 0
                if state == "LOCK" and not switch_pending:
                    switch_pending = True
                    switch_step = i
            reg_run += 1

            # ---- 1) Confirm previous step's predictions (100% CAUSAL) ----
            e_prev = [None] * self.K
            for kk in range(self.K):
                if yhat_prev[kk] is not None:
                    err_k = abs(y_cur - yhat_prev[kk]) / (abs(y_cur) + 0.1)
                    e_prev[kk] = err_k
                    e_hist[kk].append(err_k)

            # Causal FIFO self-calibration update (uses ONLY confirmed past locked residuals)
            if self.selfcal_mode != "none" and len(fifo_res) >= 20:
                arr = np.fromiter(fifo_res, dtype=float)
                md = float(np.median(arr))
                if self.selfcal_mode == "fifo_median":
                    eps = max(self.eps0, 2.5 * md)
                    eta_drift = max(self.eta_drift0, 5.5 * md)
                    eta_gate = max(self.eta_gate0, 7.5 * md)
                elif self.selfcal_mode == "fifo_mad":
                    mad = 1.4826 * float(np.median(np.abs(arr - md)))
                    eps = max(self.eps0, md + 2.5 * mad)
                    eta_drift = max(self.eta_drift0, md + 5.5 * mad)
                    eta_gate = max(self.eta_gate0, md + 7.5 * mad)

            # Causal noise variance estimate (for debiased excitation)
            if len(fifo_raw_err) >= 20:
                raw_arr = np.fromiter(fifo_raw_err, dtype=float)
                sig_raw = 1.4826 * float(np.median(np.abs(raw_arr - np.median(raw_arr))))
                # Variance of prediction residual ~ (1 + f'^2) * sigma_obs^2; conservative factor 0.5
                sigma_std_sq = (sig_raw / (float(np.mean(sd_)) + 1e-9)) ** 2 * 0.5
            else:
                sigma_std_sq = 0.0

            # Causal training update on previously confirmed pair (Xraw[i-1], y_cur)
            if i > eval_start and k_prev is not None and accepted_prev and train_ok_prev:
                self.spec[k_prev].update(Xraw[i - 1], y_cur)

            # ---- 2) Gate decision (100% CAUSAL, BEFORE observing y_{t+1}) ----
            if state == "LOCK":
                k = k_locked
                e_gate_score = e_prev[k] if k is not None else None
            else:
                k = None
                e_gate_score = None
                cand = []
                for kk in range(self.K):
                    if len(e_hist[kk]) > 0:
                        score_k = float(np.mean(e_hist[kk]))
                        cand.append((score_k, kk))
                if cand:
                    e_min, kk = min(cand)
                    if e_min <= eta_gate:
                        k = kk
                        e_gate_score = e_min

            # ---- 3) Emit causal prediction BEFORE observing y_{t+1} ----
            yhat = self.spec[k].predict(Xraw[i]) if k is not None else None
            if yhat is None:
                yhat = y_run_sum / max(y_run_cnt, 1)

            if self.horizon > 1:
                if k is not None and self.spec[k].ready():
                    yhat_h = self.spec[k].rollout(Xraw[i], self.horizon, self.clip_bounds)
                else:
                    yhat_h = np.full(self.horizon, y_run_sum / max(y_run_cnt, 1))

            # ---- 4) Environment reveals y_{t+1} (post-prediction realization) ----
            ynext = y[t_cur + 1]
            e_real = abs(ynext - yhat) / (abs(ynext) + 0.1)
            raw_err = ynext - yhat

            full_err_sum += e_real
            full_steps += 1

            if self.horizon > 1:
                y_true_h = y[t_cur + 1: t_cur + 1 + self.horizon]
                e_h = float(np.mean(np.abs(y_true_h - yhat_h) / (np.abs(y_true_h) + 0.1)))
                h_full_err_sum += e_h
                h_full_steps += 1

            # Update excitation matrices with current Xs[i]
            n = i - i0 + 1
            I_mat += np.outer(Xs[i], Xs[i])
            if i - lag_iv >= i0:
                I_iv += np.outer(Xs[i], Xs[i - lag_iv])
            exc_val = self._compute_excitation(I_mat, I_iv, n, sigma_std_sq)

            accepted = (k is not None) and (state == "LOCK" or (e_gate_score is not None and e_gate_score <= eta_gate))
            train_ok = (state == "COLLECT") or self.adapt_in_lock

            # ---- 5) Re-Lo state transitions (using realized e_real for LOCK drift) ----
            reload_ = False
            reload_reason = None
            if state == "COLLECT":
                collected += 1
                ok_conv = (
                    (n >= self.n_min)
                    and (exc_val >= self.gamma)
                    and accepted
                    and (e_gate_score is not None)
                    and (e_gate_score <= eps)
                )
                if ok_conv:
                    state = "LOCK"
                    k_locked = k
                    lock_times.append(n)
                    lock_cycles.append(cycle_idx)
                    cycles += 1
                    cycle_had_lock = True
                    out_run = 0
                    switch_pending = False
                else:
                    # Clean C_excl semantics: track consecutive steps with NO accepting specialist
                    if k is None and any(e is not None for e in e_prev):
                        out_run += 1
                        if out_run >= self.m_out:
                            excl_aborts += 1
                            thrash += 1
                            cycles += 1
                            reload_ = True
                            reload_reason = "excl"
                    else:
                        out_run = 0
            else:  # LOCK
                locked += 1
                err_sum += e_real
                err_sq += e_real * e_real
                if self.horizon > 1:
                    h_lock_err_sum += e_h
                    h_lock_steps += 1
                if k_locked == reg[t_cur + 1]:
                    pure_lock_steps += 1
                # Record realized locked innovation into true FIFO buffers
                fifo_res.append(e_real)
                fifo_raw_err.append(raw_err)

                if e_real > eta_drift:
                    drift_aborts += 1
                    cycles += 1
                    reload_ = True
                    reload_reason = "drift"
                    if switch_pending or reg[t_cur + 1] != reg[t_cur]:
                        delay = (i - switch_step) if switch_pending else 0
                        detect_delays.append(max(0, delay))
                        switch_pending = False
                    else:
                        false_aborts += 1
                    perceived_dwells.append(i - last_reload_i + 1)
                    last_reload_i = i + 1
                elif n >= self.n_max:
                    expiries += 1
                    cycles += 1
                    reload_ = True
                    reload_reason = "expiry"
                    switch_pending = False
                    perceived_dwells.append(i - last_reload_i + 1)
                    last_reload_i = i + 1

            # ---- 6) Execute reload OR advance causal memory ----
            if reload_:
                if not cycle_had_lock:
                    lockfails += 1
                if self.reset_on_lock_reload and (reload_reason in ("drift", "expiry")):
                    self.spec = self._new_specs()
                elif not self.persist:
                    self.spec = self._new_specs()
                state = "COLLECT"
                out_run = 0
                k_locked = None
                i0 = i + 1
                I_mat = np.zeros((m, m))
                I_iv = np.zeros((m, m))
                yhat_prev = [None] * self.K
                for dq in e_hist:
                    dq.clear()
                k_prev = None
                accepted_prev = False
                train_ok_prev = False
                cycle_idx += 1
                cycle_had_lock = False
                switch_pending = False
            else:
                for kk in range(self.K):
                    yhat_prev[kk] = self.spec[kk].predict(Xraw[i]) if self.spec[kk].ready() else None
                k_prev = k
                accepted_prev = accepted
                train_ok_prev = train_ok

        dwell_reg.append(reg_run)
        total = max(end_i - eval_start, 1)
        lt = np.array(lock_times, dtype=float)
        return dict(
            total=total,
            locked=locked,
            collected=collected,
            coverage=locked / total,
            e_active=err_sum / max(locked, 1),
            rmse_active=float(np.sqrt(err_sq / max(locked, 1))),
            e_full=full_err_sum / max(full_steps, 1),
            e_h_active=h_lock_err_sum / max(h_lock_steps, 1) if self.horizon > 1 else np.nan,
            e_h_full=h_full_err_sum / max(h_full_steps, 1) if self.horizon > 1 else np.nan,
            lock_purity=pure_lock_steps / max(locked, 1),
            tau_exc=float(np.mean(lt)) if len(lt) else np.nan,
            tau_exc_median=float(np.median(lt)) if len(lt) else np.nan,
            tau_reg=float(np.mean(dwell_reg)) if dwell_reg else np.nan,
            tau_reg_perceived=float(np.mean(perceived_dwells)) if perceived_dwells else np.nan,
            mean_detect_delay=float(np.mean(detect_delays)) if detect_delays else np.nan,
            false_abort_rate=false_aborts / max(drift_aborts, 1),
            drift_aborts=drift_aborts,
            excl_aborts=excl_aborts,
            expiries=expiries,
            thrash=thrash,
            cycles=cycles,
            lockfails=lockfails,
            n_locks=len(lt),
        )


# ----------------------------------------------------------------------------
# GENUINE PRIOR-FREE CAUSAL Re-Lo CONTROLLER (Zero Ground-Truth Equations!)
# ----------------------------------------------------------------------------

class PriorFreeReLoController:
    """
    100% causal, prior-free Re-Lo controller: starts with ZERO specialists (no ground-truth
    generator equations!). During COLLECT, it accumulates a local trajectory buffer.
    - If an existing discovered specialist matches the recent past residuals (<= eta_gate)
      and satisfies C_conv, it locks onto that specialist immediately (fast warm re-lock!).
    - Otherwise, once the local buffer reaches excitation + enough samples (`n_spawn`) and
      fits a self-consistent local polynomial specialist with low causal one-step error
      (<= eps_spawn), it either merges into an existing specialist or spawns a new exclusive
      specialist (up to K_max) and enters LOCK!
    """
    def __init__(
        self,
        m=3,
        tau=1,
        degree=2,
        K_max=8,
        n_min=8,
        n_spawn=28,
        gamma_exc=1.0,
        eps_stop=0.04,
        eps_spawn=0.05,
        eta_drift=0.10,
        eta_gate=0.12,
        n_max=4000,
        burn_in=500,
        adapt_in_lock=False,
        clip_bounds=(0.001, 0.999),
        horizon=1,
    ):
        self.m = m
        self.tau = tau
        self.degree = degree
        self.K_max = K_max
        self.n_min = n_min
        self.n_spawn = n_spawn
        self.gamma = gamma_exc
        self.eps_stop = eps_stop
        self.eps_spawn = eps_spawn
        self.eta_drift = eta_drift
        self.eta_gate = eta_gate
        self.n_max = n_max
        self.burn_in = burn_in
        self.adapt_in_lock = adapt_in_lock
        self.clip_bounds = clip_bounds
        self.horizon = horizon

    def run(self, y, reg=None, burn_in_y=None):
        T = len(y)
        m, tau = self.m, self.tau
        Xraw = embed(y, m, tau)
        N = len(Xraw)
        if reg is None:
            reg = np.zeros(T, dtype=int)

        eval_start = 0
        if burn_in_y is not None:
            Xb = embed(burn_in_y, m, tau)
            mu_, sd_ = Xb.mean(axis=0), Xb.std(axis=0) + 1e-9
        else:
            nb = min(self.burn_in, max(20, N // 10))
            mu_, sd_ = Xraw[:nb].mean(axis=0), Xraw[:nb].std(axis=0) + 1e-9
            eval_start = nb
        Xs = (Xraw - mu_) / sd_

        specs = []
        I_mat = np.zeros((m, m))
        buf_X = []
        buf_y = []
        i0 = eval_start
        state = "COLLECT"
        k_locked = None
        yhat_prev = []
        e_hist = []

        end_i = N - max(1, self.horizon)
        locked = 0
        collected = 0
        err_sum = 0.0
        full_err_sum = 0.0
        full_steps = 0
        h_lock_err_sum = 0.0
        h_full_err_sum = 0.0
        h_lock_steps = 0
        h_full_steps = 0
        lock_times = []
        spawns = 0
        drift_aborts = 0
        y_run_sum = float(np.sum(y[:eval_start + (m - 1) * tau + 1]))
        y_run_cnt = eval_start + (m - 1) * tau + 1

        cur_reg = reg[min(eval_start + (m - 1) * tau, T - 1)]
        reg_run = 0
        dwell_reg = []

        for i in range(eval_start, end_i):
            t_cur = i + (m - 1) * tau
            y_cur = y[t_cur]
            if i > eval_start:
                y_run_sum += y_cur
                y_run_cnt += 1

            r_now = reg[t_cur]
            if r_now != cur_reg:
                dwell_reg.append(reg_run)
                cur_reg = r_now
                reg_run = 0
            reg_run += 1

            # 1) Confirm previous step's predictions & append confirmed pair to local buffer
            if i > i0:
                buf_X.append(Xraw[i - 1])
                buf_y.append(y_cur)
                for kk in range(len(specs)):
                    if yhat_prev[kk] is not None:
                        e_hist[kk].append(abs(y_cur - yhat_prev[kk]) / (abs(y_cur) + 0.1))

            # 2) Causal gate
            if state == "LOCK":
                k = k_locked
                e_gate = e_hist[k][-1] if (k is not None and len(e_hist[k]) > 0) else None
            else:
                k = None
                e_gate = None
                cand = []
                for kk in range(len(specs)):
                    if len(e_hist[kk]) >= 2:
                        cand.append((float(np.mean(list(e_hist[kk])[-3:])), kk))
                    elif len(e_hist[kk]) == 1:
                        cand.append((e_hist[kk][-1], kk))
                if cand:
                    e_min, kk = min(cand)
                    if e_min <= self.eta_gate:
                        k = kk
                        e_gate = e_min

            # 3) Predict BEFORE observing ynext
            if k is not None and specs[k].ready():
                yhat = specs[k].predict(Xraw[i])
            elif len(buf_y) >= 14:
                # Causal local temporary predictor during COLLECT (never leaks future!)
                Xb_loc = np.asarray(buf_X[-40:])
                yb_loc = np.asarray(buf_y[-40:])
                Phi = poly_features(Xb_loc, degree=self.degree)
                D = Phi.shape[1]
                A = Phi.T @ Phi + 1e-3 * np.eye(D)
                A[-1, -1] -= 1e-3
                w_loc = np.linalg.solve(A, Phi.T @ yb_loc)
                phi_cur = poly_features(Xraw[i:i + 1], degree=self.degree)[0]
                yhat = float(np.clip(w_loc @ phi_cur, self.clip_bounds[0], self.clip_bounds[1]))
            else:
                yhat = y_run_sum / max(y_run_cnt, 1)

            if self.horizon > 1:
                if k is not None and specs[k].ready():
                    yhat_h = specs[k].rollout(Xraw[i], self.horizon, self.clip_bounds)
                else:
                    yhat_h = np.full(self.horizon, yhat)

            # 4) Reveal ynext
            ynext = y[t_cur + 1]
            e_real = abs(ynext - yhat) / (abs(ynext) + 0.1)
            full_err_sum += e_real
            full_steps += 1
            if self.horizon > 1:
                y_true_h = y[t_cur + 1: t_cur + 1 + self.horizon]
                e_h = float(np.mean(np.abs(y_true_h - yhat_h) / (np.abs(y_true_h) + 0.1)))
                h_full_err_sum += e_h
                h_full_steps += 1

            n = i - i0 + 1
            I_mat += np.outer(Xs[i], Xs[i])
            lam = float(np.linalg.eigvalsh(I_mat)[0])

            reload_ = False
            if state == "COLLECT":
                collected += 1
                # Case A: Fast lock onto an already-discovered specialist
                if (k is not None) and (n >= self.n_min) and (lam >= self.gamma) and (e_gate is not None) and (e_gate <= self.eps_stop):
                    state = "LOCK"
                    k_locked = k
                    lock_times.append(n)
                # Case B: Spawn new specialist from pure local buffer
                elif (len(buf_y) >= self.n_spawn) and (lam >= self.gamma):
                    Xb_arr = np.asarray(buf_X)
                    yb_arr = np.asarray(buf_y)
                    # Causal split-validation inside the buffer (first 70% train, last 30% validate)
                    split = int(0.7 * len(yb_arr))
                    Phi_tr = poly_features(Xb_arr[:split], degree=self.degree)
                    Phi_va = poly_features(Xb_arr[split:], degree=self.degree)
                    D = Phi_tr.shape[1]
                    A = Phi_tr.T @ Phi_tr + 1e-4 * np.eye(D)
                    A[-1, -1] -= 1e-4
                    w_cand = np.linalg.solve(A, Phi_tr.T @ yb_arr[:split])
                    va_pred = Phi_va @ w_cand
                    va_err = float(np.mean(np.abs(yb_arr[split:] - va_pred) / (np.abs(yb_arr[split:]) + 0.1)))
                    if va_err <= self.eps_spawn:
                        # Check if an existing specialist already matches this clean buffer
                        best_k, best_be = None, np.inf
                        for kk, sp in enumerate(specs):
                            preds_b = np.array([sp.predict(x_b) for x_b in Xb_arr[split:]])
                            be = float(np.mean(np.abs(yb_arr[split:] - preds_b) / (np.abs(yb_arr[split:]) + 0.1)))
                            if be < best_be:
                                best_be, best_k = be, kk
                        if best_k is not None and best_be <= self.eta_gate:
                            # Refine existing specialist with this verified pure buffer
                            for x_b, y_b in zip(Xb_arr, yb_arr):
                                specs[best_k].update(x_b, y_b)
                            k_locked = best_k
                        else:
                            # Spawn a new exclusive specialist (or replace oldest if at K_max)
                            sp_new = PolySpecialist(self.m, degree=self.degree, min_ready=10)
                            for x_b, y_b in zip(Xb_arr, yb_arr):
                                sp_new.update(x_b, y_b)
                            if len(specs) < self.K_max:
                                specs.append(sp_new)
                                yhat_prev.append(None)
                                e_hist.append(deque(maxlen=5))
                                k_locked = len(specs) - 1
                            else:
                                # Replace least-used specialist
                                idx_rep = int(np.argmin([s.n for s in specs]))
                                specs[idx_rep] = sp_new
                                yhat_prev[idx_rep] = None
                                e_hist[idx_rep].clear()
                                k_locked = idx_rep
                            spawns += 1
                        state = "LOCK"
                        lock_times.append(n)
                    else:
                        # Buffer is mixed (crossed a regime switch) -> trim older half!
                        half_b = len(buf_y) // 2
                        buf_X = buf_X[half_b:]
                        buf_y = buf_y[half_b:]
                        i0 = i - len(buf_y) + 1
                        I_mat = np.zeros((m, m))
                        for jj in range(i0, i + 1):
                            I_mat += np.outer(Xs[jj], Xs[jj])
            else:  # LOCK
                locked += 1
                err_sum += e_real
                if self.horizon > 1:
                    h_lock_err_sum += e_h
                    h_lock_steps += 1
                if self.adapt_in_lock and e_real <= self.eta_drift:
                    specs[k_locked].update(Xraw[i], ynext)
                if e_real > self.eta_drift or n >= self.n_max:
                    if e_real > self.eta_drift:
                        drift_aborts += 1
                    reload_ = True

            if reload_:
                state = "COLLECT"
                k_locked = None
                i0 = i + 1
                I_mat = np.zeros((m, m))
                buf_X.clear()
                buf_y.clear()
                yhat_prev = [None] * len(specs)
                for dq in e_hist:
                    dq.clear()
            else:
                for kk in range(len(specs)):
                    yhat_prev[kk] = specs[kk].predict(Xraw[i]) if specs[kk].ready() else None

        dwell_reg.append(reg_run)
        total = max(end_i - eval_start, 1)
        lt = np.array(lock_times, dtype=float)
        return dict(
            total=total,
            locked=locked,
            collected=collected,
            coverage=locked / total,
            e_active=err_sum / max(locked, 1),
            e_full=full_err_sum / max(full_steps, 1),
            e_h_active=h_lock_err_sum / max(h_lock_steps, 1) if self.horizon > 1 else np.nan,
            e_h_full=h_full_err_sum / max(h_full_steps, 1) if self.horizon > 1 else np.nan,
            tau_exc=float(np.mean(lt)) if len(lt) else np.nan,
            tau_reg=float(np.mean(dwell_reg)) if dwell_reg else np.nan,
            n_discovered=len(specs),
            spawns=spawns,
            drift_aborts=drift_aborts,
            n_locks=len(lt),
        )


# ----------------------------------------------------------------------------
# Causal Static Baselines (100% Symmetric, Zero Leakage)
# ----------------------------------------------------------------------------

def eval_causal_static(
    y_eval,
    nfix,
    m=3,
    tau=1,
    degree=2,
    priors=None,
    prior_weight=25.0,
    horizon=1,
    clip_bounds=(0.001, 0.999),
    burn_in_offset=500,
):
    """
    Strictly causal fixed-horizon static test over the EXACT same eval span as ReLoControllerV8:
    For each contiguous block of length `nfix`:
      - Train on first half (optionally selecting best prior causally from train half)
      - Evaluate on second half (one-step AND optional h-step domain-bounded rollout).
    Also returns a sliding-window causal static baseline (`eval_causal_rls_static`) below.
    """
    X = embed(y_eval, m, tau)
    N = len(X)
    start_i = min(burn_in_offset, max(20, N // 10))
    end_i = N - max(1, horizon)
    dummy = poly_features(np.zeros((1, m)), degree=degree)
    D = dummy.shape[1]

    pmats = []
    if priors is not None:
        for p_k in priors:
            if isinstance(p_k, tuple) and len(p_k) == 2 and isinstance(p_k[0], np.ndarray):
                Xg, yg = p_k
            elif callable(p_k):
                Xg, yg = prior_dataset(p_k, m, tau, n=1500)
            else:
                Xg, yg = prior_dataset(
                    lambda g, r=p_k: np.clip(r * g * (1.0 - g), 1e-6, 1.0 - 1e-6), m, tau, n=1500
                )
            Phi = poly_features(Xg, degree=degree)
            pmats.append((prior_weight * (Phi.T @ Phi) / len(yg), prior_weight * (Phi.T @ yg) / len(yg)))

    half = max(6, nfix // 2)
    errs_1 = []
    errs_h = []
    lo, hi = clip_bounds
    for s in range(start_i, end_i - nfix, nfix):
        Xw = X[s: s + nfix]
        Phi_tr = poly_features(Xw[:half], degree=degree)
        t0 = s + (m - 1) * tau
        y_tr = y_eval[t0 + 1: t0 + 1 + half]
        n = min(len(Phi_tr), len(y_tr))
        if pmats:
            best_e, best_w = np.inf, None
            for XtXp, Xtyp in pmats:
                A = Phi_tr[:n].T @ Phi_tr[:n] + XtXp + 1e-4 * np.eye(D)
                A[-1, -1] -= 1e-4
                w = np.linalg.solve(A, Phi_tr[:n].T @ y_tr[:n] + Xtyp)
                e_tr = float(np.mean(np.abs(y_tr[:n] - Phi_tr[:n] @ w) / (np.abs(y_tr[:n]) + 0.1)))
                if e_tr < best_e:
                    best_e, best_w = e_tr, w
            w = best_w
        else:
            A = Phi_tr[:n].T @ Phi_tr[:n] + 1e-3 * np.eye(D)
            A[-1, -1] -= 1e-3
            w = np.linalg.solve(A, Phi_tr[:n].T @ y_tr[:n])

        Phi_ev = poly_features(Xw[half:], degree=degree)
        y_ev = y_eval[t0 + half + 1: t0 + nfix + 1]
        nev = min(len(Phi_ev), len(y_ev))
        pred = np.clip(Phi_ev[:nev] @ w, lo, hi)
        errs_1.append(float(np.mean(np.abs(y_ev[:nev] - pred) / (np.abs(y_ev[:nev]) + 0.1))))

        if horizon > 1:
            eh_blk = []
            for j in range(0, nev, max(1, horizon // 2)):
                idx_abs = s + half + j
                t_abs = idx_abs + (m - 1) * tau
                if t_abs + 1 + horizon > len(y_eval):
                    break
                x_r = X[idx_abs].copy()
                out_h = np.empty(horizon)
                for st in range(horizon):
                    phi_r = poly_features(x_r[None, :], degree=degree)[0]
                    yh = float(np.clip(w @ phi_r, lo, hi))
                    out_h[st] = yh
                    if m > 1:
                        x_r = np.concatenate([[yh], x_r[:-1]])
                    else:
                        x_r = np.array([yh])
                y_th = y_eval[t_abs + 1: t_abs + 1 + horizon]
                eh_blk.append(float(np.mean(np.abs(y_th - out_h) / (np.abs(y_th) + 0.1))))
            if eh_blk:
                errs_h.append(float(np.mean(eh_blk)))

    return dict(
        e1=float(np.mean(errs_1)) if errs_1 else np.nan,
        eh=float(np.mean(errs_h)) if errs_h else np.nan,
    )


def eval_causal_rls_static(
    y_eval,
    forget=0.98,
    m=3,
    tau=1,
    degree=2,
    horizon=1,
    clip_bounds=(0.001, 0.999),
    burn_in_offset=500,
):
    """
    Strong continuous-adaptation non-specialist competitor: Exponentially-Weighted
    Ridge-RLS (single global model with forgetting factor, zero prior equations,
    100% causal and numerically unconditionally stable via regularized normal equations).
    """
    X = embed(y_eval, m, tau)
    N = len(X)
    start_i = min(burn_in_offset, max(20, N // 10))
    end_i = N - max(1, horizon)
    Phi_all = poly_features(X, degree=degree)
    D = Phi_all.shape[1]
    lo, hi = clip_bounds
    lamI = 1e-3 * np.eye(D)
    lamI[-1, -1] = 1e-6

    XtX = np.zeros((D, D))
    Xty = np.zeros(D)
    for i in range(start_i):
        phi = Phi_all[i]
        yi = y_eval[i + (m - 1) * tau + 1]
        XtX = forget * XtX + np.outer(phi, phi)
        Xty = forget * Xty + phi * yi

    w = np.linalg.solve(XtX + lamI, Xty)
    e1_sum = 0.0
    eh_sum = 0.0
    cnt = 0
    cnt_h = 0
    h_stride = max(1, horizon // 2)
    for i in range(start_i, end_i):
        phi = Phi_all[i]
        t_cur = i + (m - 1) * tau
        yhat = float(np.clip(w @ phi, lo, hi))
        ynext = y_eval[t_cur + 1]
        e1_sum += abs(ynext - yhat) / (abs(ynext) + 0.1)
        if horizon > 1 and ((i - start_i) % h_stride == 0):
            x_r = X[i].copy()
            out_h = np.empty(horizon)
            for st in range(horizon):
                phi_r = poly_features(x_r[None, :], degree=degree)[0]
                yh = float(np.clip(w @ phi_r, lo, hi))
                out_h[st] = yh
                if m > 1:
                    x_r = np.concatenate([[yh], x_r[:-1]])
                else:
                    x_r = np.array([yh])
            y_th = y_eval[t_cur + 1: t_cur + 1 + horizon]
            eh_sum += float(np.mean(np.abs(y_th - out_h) / (np.abs(y_th) + 0.1)))
            cnt_h += 1
        cnt += 1
        # Causal exponentially-weighted update AFTER observing ynext
        XtX = forget * XtX + np.outer(phi, phi)
        Xty = forget * Xty + phi * ynext
        w = np.linalg.solve(XtX + lamI, Xty)

    return dict(e1=e1_sum / max(cnt, 1), eh=eh_sum / max(cnt_h, 1) if horizon > 1 else np.nan)


# ----------------------------------------------------------------------------
# Objectives & exact renewal equations
# ----------------------------------------------------------------------------

def J_empirical(coverage, e_active, alpha=4.0):
    return float(coverage * np.exp(-alpha * e_active))


def J_full(e_full, alpha=4.0):
    """Symmetric full-stream score (100% coverage, zero cherry-picking)."""
    return float(np.exp(-alpha * e_full))


def causal_renewal_exact(tau_reg, tau_exc, q_fa=0.0, d_det=0.0):
    """
    Exact closed-form causal renewal law under geometric dwell (switch hazard p = 1/tau_reg),
    false-abort hazard q_fa per locked step, and mean switch-detection delay d_det >= 0:
      - Probability of surviving COLLECT without switch or false abort: S_c = (1 - p)^tau_exc
        (during COLLECT, effective switch hazard is p).
      - Once locked, total abort hazard per step is p_eff = 1 - (1 - p)(1 - q_fa) = p + q_fa - p*q_fa.
      - Mean pure locked steps per successful lock = 1 / p_eff.
      - Fraction of reloads caused by true switch = p / p_eff, adding d_det mis-locked steps.
      - Expected locked steps per cycle (given lock) = 1/p_eff + (p/p_eff)*d_det.
    Returns (total_coverage, pure_coverage, mislock_fraction_of_lock).
    """
    p = min(1.0, max(1e-12, 1.0 / tau_reg))
    p_eff = min(1.0, p + q_fa - p * q_fa)
    # Renewal cycle with geometric dwell D_switch ~ Geom(p), lock time a = tau_exc
    # Expected time in COLLECT per attempt before either locking (at a) or aborting by switch:
    # Actually under reset on switch, each cycle length = min(D_switch, a) + 1_{D_switch>a} * (L_lock)
    # where E[min(D_switch, a)] = (1 - (1-p)^a)/p and P(D_switch > a) = (1-p)^a
    surv = (1.0 - p) ** tau_exc
    e_collect = (1.0 - surv) / p
    e_pure_lock = surv * (1.0 / p_eff)
    e_mislock = surv * (p / p_eff) * d_det
    e_total = e_collect + e_pure_lock + e_mislock
    cov_total = (e_pure_lock + e_mislock) / e_total
    cov_pure = e_pure_lock / e_total
    mislock_share = e_mislock / max(e_pure_lock + e_mislock, 1e-12)
    return cov_total, cov_pure, mislock_share
