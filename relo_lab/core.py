"""
Re-Lo Research Lab: numerical testbed for the Re-Lo framework. v3

Gating: argmin innovation residual over specialists (exclusive by construction),
specialists carry weak prior competence (nominal regime map), ridge on
polynomial features. C_conv / C_drift / C_excl per the Re-Lo specification.
"""
import numpy as np

# ----------------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------------

class SwitchedLogistic:
    """K chaotic logistic maps, geometrically distributed dwell times."""
    def __init__(self, rs=(3.45, 3.74, 3.95), mean_dwell=120.0, seed=0):
        self.rs = np.asarray(rs, float); self.K = len(self.rs)
        self.mu = mean_dwell; self.rng = np.random.default_rng(seed)

    def run(self, T, x0=0.4123):
        rng = self.rng
        y = np.empty(T); reg = np.empty(T, int)
        x = x0; k = rng.integers(self.K); n_left = rng.geometric(1.0/self.mu)
        for t in range(T):
            x = np.clip(self.rs[k]*x*(1-x), 1e-9, 1-1e-9)
            y[t] = x; reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + rng.integers(1, self.K)) % self.K
                n_left = rng.geometric(1.0/self.mu)
        return y, reg


class DriftingLogistic:
    """Logistic map with slow sawtooth parameter drift; regime = parameter band."""
    def __init__(self, r_lo=3.55, r_hi=3.97, drift=3e-3, seed=0):
        self.r_lo, self.r_hi, self.drift = r_lo, r_hi, drift
        self.K = 3; self.rng = np.random.default_rng(seed)

    def run(self, T, x0=0.4123):
        y = np.empty(T); reg = np.empty(T, int)
        x = x0; r = self.r_lo; span = self.r_hi - self.r_lo
        for t in range(T):
            x = np.clip(r*x*(1-x), 1e-9, 1-1e-9)
            y[t] = x
            reg[t] = min(int((r - self.r_lo)/span*self.K), self.K-1)
            r += self.drift
            if r > self.r_hi: r = self.r_lo
        return y, reg


class QuasiPeriodic:
    """Single-regime quasi-periodic oscillator (static limit)."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def run(self, T):
        t = np.arange(T)
        y = 0.55*np.sin(1.0*t + 0.3) + 0.35*np.sin(np.sqrt(2)*t + 1.1) \
            + 0.20*np.sin(np.sqrt(5)*t + 2.0)
        y = 0.55 + 0.45*(y - y.min())/(y.max()-y.min() + 1e-12)
        return y, np.zeros(T, int)




class SwitchedMaps:
    """Three structurally different chaotic maps with strong cross-regime contrast."""
    SLOPE = 1.8
    def __init__(self, mean_dwell=120.0, seed=0):
        self.mu = mean_dwell; self.K = 3; self.rng = np.random.default_rng(seed)

    @staticmethod
    def f0(x): return np.clip(3.9*x*(1-x), 1e-6, 1-1e-6)
    @staticmethod
    def f1(x): return np.clip(np.sin(np.pi*x), 1e-6, 1-1e-6)
    @staticmethod
    def f2(x): a = SwitchedMaps.SLOPE; return np.clip(np.minimum(a*x, a*(1-x)), 1e-6, 1-1e-6)

    FUNCS = (f0, f1, f2)

    @classmethod
    def prior_fn(cls, k):
        f = cls.FUNCS[k]
        return lambda g: f(np.clip(g, 1e-6, 1-1e-6))

    def run(self, T, x0=0.4123):
        rng = self.rng
        y = np.empty(T); reg = np.empty(T, int)
        x = x0; k = rng.integers(self.K); n_left = rng.geometric(1.0/self.mu)
        for t in range(T):
            x = self.FUNCS[k](x)
            y[t] = x; reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + rng.integers(1, self.K)) % self.K
                n_left = rng.geometric(1.0/self.mu)
        return y, reg


def add_noise(y, sigma, seed=1):
    rng = np.random.default_rng(seed)
    return y + rng.normal(0, sigma, len(y))


# ----------------------------------------------------------------------------
# Embedding and features
# ----------------------------------------------------------------------------

def embed(y, m, tau):
    T = len(y) - (m-1)*tau
    idx = np.arange(T)[:, None] + (m-1)*tau - tau*np.arange(m)[None, :]
    return y[idx]     # x_i = [y_{i+(m-1)tau}, ..., y_i]


def poly_features(X):
    n, m = X.shape
    iu = np.triu_indices(m)
    P = X[:, iu[0]] * X[:, iu[1]]
    return np.hstack([X, P, np.ones((n, 1))])


# ----------------------------------------------------------------------------
# Specialists: ridge on polynomial features, optional prior competence
# ----------------------------------------------------------------------------

class PolySpecialist:
    def __init__(self, m, lam=1e-4, prior_data=None, prior_weight=40.0):
        self.m = m; self.lam = lam
        self.D = m + m*(m+1)//2 + 1
        self.XtX = np.zeros((self.D, self.D)); self.Xty = np.zeros(self.D); self.n = 0
        self.lamI = lam*np.eye(self.D); self.lamI[-1, -1] = 0.0
        if prior_data is not None:
            Xg, yg = prior_data
            Phi = poly_features(Xg)
            self.XtX += prior_weight * (Phi.T @ Phi)/len(yg)
            self.Xty += prior_weight * (Phi.T @ yg)/len(yg)
            self.n += len(yg)

    def ready(self):
        return self.n >= 60

    def ready(self):
        return self.n >= 60

    def _w(self):
        return np.linalg.solve(self.XtX + self.lamI, self.Xty)

    def predict(self, x_t):
        if not self.ready(): return None
        phi = poly_features(x_t[None, :])[0]
        return float(self._w() @ phi)

    def update(self, x_t, y_next):
        phi = poly_features(x_t[None, :])[0]
        self.XtX += np.outer(phi, phi); self.Xty += phi*y_next; self.n += 1


def prior_dataset(f, m, tau, n=2000, x0=0.4123):
    xs = np.empty(n + m*tau + 2); x = x0
    for i in range(len(xs)):
        xs[i] = x; x = f(x)
    X = embed(xs, m, tau)
    yn = xs[(m-1)*tau + 1:]
    n2 = min(len(X), len(yn))
    return X[:n2], yn[:n2]


# ----------------------------------------------------------------------------
# Re-Lo controller with residual gating
# ----------------------------------------------------------------------------

class ReLoController:
    def __init__(self, K, priors, m=3, tau=1, n_min=6, gamma_exc=2.0,
                 eps_stop=0.02, eta_drift=0.06, eta_gate=0.10, m_out=8, n_max=400,
                 standardize=True, persist=True, adapt_in_lock=True,
                 reset_on_lock_reload=False):
        self.K = K; self.priors = priors
        self.persist = persist
        self.adapt_in_lock = adapt_in_lock
        self.reset_on_lock_reload = reset_on_lock_reload
        self.m, self.tau = m, tau
        self.n_min, self.gamma = n_min, gamma_exc
        self.eps_stop, self.eta_gate, self.eta_drift = eps_stop, eta_gate, eta_drift
        self.m_out, self.n_max = m_out, n_max
        self.standardize = standardize
        self.mu_ = None; self.sd_ = None

    def _new_specs(self):
        out = []
        for k in range(self.K):
            p_k = self.priors[k] if self.priors is not None else None
            data = None
            if callable(p_k):
                data = prior_dataset(p_k, self.m, self.tau)
            elif p_k is not None:
                data = prior_dataset(lambda g, r=p_k: np.clip(r*g*(1-g), 1e-6, 1-1e-6),
                                     self.m, self.tau)
            out.append(PolySpecialist(self.m, prior_data=data))
        return out

    def run(self, y, reg):
        T = len(y); m, tau = self.m, self.tau
        X = embed(y, m, tau)
        if self.standardize:
            if self.mu_ is None:
                self.mu_ = X.mean(axis=0); self.sd_ = X.std(axis=0) + 1e-9
            Xs = (X - self.mu_)/self.sd_
        else:
            Xs = X
        self.spec = self._new_specs()
        I = np.zeros((m, m))
        i0 = 0; state = "COLLECT"; out_run = 0; from_lock = False
        locked = 0; collected = 0; err_sum = 0.0; err_sq = 0.0
        lock_times = []; lock_cycles = []; cycle_idx = 0; thrash = 0; cycles = 0
        cur_reg = reg[0]; reg_run = 0; dwell_reg = []
        for i in range(len(X)):
            ynext = y[min(i + 1 + (m-1)*tau, T-1)]
            # --- true dwell tracking (ground truth) ---
            r_now = reg[min(i + (m-1)*tau, len(reg)-1)]
            if r_now != cur_reg:
                dwell_reg.append(reg_run); cur_reg = r_now; reg_run = 0
            reg_run += 1
            # --- residual gating: exclusive by argmin construction ---
            e_list = [None]*self.K
            for k in range(self.K):
                yhat = self.spec[k].predict(X[i])
                if yhat is not None:
                    e_list[k] = abs(ynext - yhat)/(abs(ynext) + 0.1)
            cand = [(e, k) for k, e in enumerate(e_list) if e is not None]
            if cand:
                e_min, k = min(cand)
                k = k if e_min <= self.eta_gate else -1
            else:
                e_min, k = None, -1

            n = i - i0 + 1
            I += np.outer(Xs[i], Xs[i])
            lam = float(np.linalg.eigvalsh(I)[0])

            reload_ = False
            if state == "COLLECT":
                collected += 1
                ok_conv = (n >= self.n_min) and (lam >= self.gamma) \
                          and (e_t := e_min) is not None and e_t <= self.eps_stop
                lost = (k < 0) or (e_min is not None and e_min > self.eta_gate)
                if lost:
                    thrash += 1; cycles += 1; reload_ = True
                elif ok_conv:
                    state = "LOCK"; lock_times.append(n); lock_cycles.append(cycle_idx); cycles += 1
            else:  # LOCK
                locked += 1
                if e_min is not None:
                    err_sum += e_min; err_sq += e_min*e_min
                if (k < 0) or (e_min is None) or (e_min > self.eta_drift) or (n >= self.n_max):
                    reload_ = True
                    from_lock = True
            if k < 0:
                out_run += 1
                if out_run >= self.m_out: reload_ = True   # C_excl
            else:
                out_run = 0
            if reload_:
                state = "COLLECT"; out_run = 0
                i0 = i + 1; I = np.zeros((m, m))
                cycle_idx += 1
                if not self.persist or (self.reset_on_lock_reload and from_lock):
                    self.spec = self._new_specs()
                from_lock = False
            else:
                if k >= 0 and e_min is not None and e_min <= self.eta_gate \
                   and (self.adapt_in_lock or state == "COLLECT"):
                    self.spec[k].update(X[i], ynext)
        dwell_reg.append(reg_run)
        total = len(X)
        return dict(total=total, locked=locked, collected=collected,
                    coverage=locked/max(total, 1),
                    e_active=err_sum/max(locked, 1),
                    rmse_active=float(np.sqrt(err_sq/max(locked, 1))),
                    tau_exc=float(np.mean(lock_times)) if lock_times else np.nan,
                    tau_reg=float(np.mean(dwell_reg)) if dwell_reg else np.nan,
                    lock_times=lock_times, lock_cycles=lock_cycles,
                    thrash=thrash, cycles=cycles)


# ----------------------------------------------------------------------------
# Sweet-spot objective
# ----------------------------------------------------------------------------

def J_closed(rho, e_active, alpha=4.0, beta=1.5):
    if not np.isfinite(rho) or rho <= 0: return 0.0
    return max(0.0, 1 - 1/rho) * np.exp(-alpha*e_active) \
           * (1 - np.exp(-beta*max(0.0, rho - 1)))

def J_empirical(coverage, e_active, alpha=4.0):
    return coverage * np.exp(-alpha*e_active)

def exploitation_exact(rho, tau_exc):
    p = 1.0/(rho*tau_exc)
    return float((1-p)**tau_exc) if p <= 1 else 0.0
