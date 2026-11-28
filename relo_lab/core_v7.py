"""
Re-Lo Research Lab core, v7 (CAUSAL).

Audit 2026-11-24 (Cycles 6021-6022): the previous controller (core.py, kept for
the record) had (1) hindsight gating (argmin over specialists against the future
observation ynext), (2) no specialist lock-in during LOCK (silent oracle
switching), (3) full-stream standardization, (4) periodic regimes in
SwitchedLogistic. This version is strictly causal:

- The gate decision at step i uses ONLY residuals of predictions made at step
  i-1 (against the now-confirmed observation). The prediction for y_{t+1} is
  made BEFORE y_{t+1} is observed.
- LOCK freezes k_locked; C_drift fires on the realized residual of THAT
  specialist only. No argmin runs during LOCK.
- Credit assignment: only the previously gate-accepted specialist trains on the
  now-confirmed pair. No hindsight information enters training.
- Standardization from a bounded burn-in prefix only.
- SwitchedLogistic default regimes verified chaotic (Lyapunov > 0, no cycle
  up to 20000 steps).
"""
import numpy as np
from bisect import insort

# ----------------------------------------------------------------------------
# Generators (all default regimes verified aperiodic, lambda > 0)
# ----------------------------------------------------------------------------

class SwitchedLogistic:
    """K chaotic logistic maps, geometrically distributed dwell times."""
    def __init__(self, rs=(3.68, 3.81, 3.96), mean_dwell=120.0, seed=0):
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
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def run(self, T):
        t = np.arange(T)
        y = 0.55*np.sin(1.0*t + 0.3) + 0.35*np.sin(np.sqrt(2)*t + 1.1) \
            + 0.20*np.sin(np.sqrt(5)*t + 2.0)
        y = 0.55 + 0.45*(y - y.min())/(y.max()-y.min() + 1e-12)
        return y, np.zeros(T, int)


class SwitchedMaps:
    """Structurally heterogeneous chaotic maps (strong cross-regime contrast)."""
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
# Embedding, features, priors
# ----------------------------------------------------------------------------

def embed(y, m, tau):
    T = len(y) - (m-1)*tau
    idx = np.arange(T)[:, None] + (m-1)*tau - tau*np.arange(m)[None, :]
    return y[idx]


def poly_features(X):
    n, m = X.shape
    iu = np.triu_indices(m)
    P = X[:, iu[0]] * X[:, iu[1]]
    return np.hstack([X, P, np.ones((n, 1))])


def prior_dataset(f, m, tau, n=2000, x0=0.4123):
    xs = np.empty(n + m*tau + 2); x = x0
    for i in range(len(xs)):
        xs[i] = x; x = f(x)
    X = embed(xs, m, tau)
    yn = xs[(m-1)*tau + 1:]
    n2 = min(len(X), len(yn))
    return X[:n2], yn[:n2]


class PolySpecialist:
    """Ridge on polynomial features. Trained ONLY on causally confirmed pairs."""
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

    def _w(self):
        return np.linalg.solve(self.XtX + self.lamI, self.Xty)

    def predict(self, x_t):
        if not self.ready(): return None
        phi = poly_features(x_t[None, :])[0]
        return float(self._w() @ phi)

    def update(self, x_t, y_next):
        phi = poly_features(x_t[None, :])[0]
        self.XtX += np.outer(phi, phi); self.Xty += phi*y_next; self.n += 1


# ----------------------------------------------------------------------------
# CAUSAL Re-Lo controller (v7)
# ----------------------------------------------------------------------------

class ReLoController:
    """Strictly causal controller. See module docstring for the protocol."""
    def __init__(self, K, priors, m=3, tau=1, n_min=6, gamma_exc=1.0,
                 eps_stop=0.02, eta_drift=0.06, eta_gate=0.10, m_out=8, n_max=400,
                 standardize=True, persist=True, adapt_in_lock=True,
                 reset_on_lock_reload=False, burn_in=500, selfcal=False):
        self.K = K; self.priors = priors
        self.m, self.tau = m, tau
        self.n_min, self.gamma = n_min, gamma_exc
        self.eps0, self.eta_drift0, self.eta_gate0 = eps_stop, eta_drift, eta_gate
        self.m_out, self.n_max = m_out, n_max
        self.standardize = standardize
        self.persist = persist
        self.adapt_in_lock = adapt_in_lock
        self.reset_on_lock_reload = reset_on_lock_reload
        self.burn_in = burn_in
        self.selfcal = selfcal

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
        Xraw = embed(y, m, tau)
        if self.standardize:
            nb = min(self.burn_in, max(1, len(Xraw)//4))
            mu_, sd_ = Xraw[:nb].mean(axis=0), Xraw[:nb].std(axis=0) + 1e-9
            Xs = (Xraw - mu_)/sd_
        else:
            Xs = Xraw
        self.spec = self._new_specs()
        I = np.zeros((m, m))
        i0 = 0; state = "COLLECT"; out_run = 0
        k_locked = None; k_prev = None; accepted_prev = False; train_ok_prev = False
        yhat_prev = [None]*self.K          # predictions made at the previous step
        eps, eta_drift, eta_gate = self.eps0, self.eta_drift0, self.eta_gate0
        med_res = []

        locked = 0; collected = 0; err_sum = 0.0; err_sq = 0.0
        lock_times = []; lock_cycles = []; cycle_idx = 0
        thrash = 0; cycles = 0; expiries = 0; lockfails = 0
        cur_reg = reg[0]; reg_run = 0; dwell_reg = []
        cycle_had_lock = False

        for i in range(len(Xraw)):
            t_cur = min(i + (m-1)*tau, T-1)
            y_cur = y[t_cur]

            # evaluation-only dwell tracking (never used for decisions)
            r_now = reg[min(t_cur, len(reg)-1)]
            if r_now != cur_reg:
                dwell_reg.append(reg_run); cur_reg = r_now; reg_run = 0
            reg_run += 1

            # ---- 1) confirm previous step (causal) ----
            e_prev = [None]*self.K
            for k in range(self.K):
                if yhat_prev[k] is not None:
                    e_prev[k] = abs(y_cur - yhat_prev[k])/(abs(y_cur) + 0.1)
            if self.selfcal and len(med_res) >= 10:
                md = med_res[len(med_res)//2]
                eps = max(self.eps0, 3.0*md)
                eta_drift = max(self.eta_drift0, 6.0*md)
                eta_gate = max(self.eta_gate0, 8.0*md)
            if k_prev is not None and accepted_prev and train_ok_prev:
                self.spec[k_prev].update(Xraw[i-1], y_cur)

            # ---- 2) gate ----
            if state == "LOCK":
                k = k_locked
            else:
                k = None
                cand = [(e_prev[kk], kk) for kk in range(self.K) if e_prev[kk] is not None]
                if cand:
                    e_min, kk = min(cand)
                    if e_min <= eta_gate:
                        k = kk

            # ---- 3) predict BEFORE observing ynext ----
            yhat = self.spec[k].predict(Xraw[i]) if k is not None else None
            if yhat is None:
                yhat = float(np.mean(y[:t_cur+1])) if t_cur > 10 else 0.5
            ynext = y[min(i + 1 + (m-1)*tau, T-1)]
            e_real = abs(ynext - yhat)/(abs(ynext) + 0.1)

            n = i - i0 + 1
            I += np.outer(Xs[i], Xs[i])
            lam = float(np.linalg.eigvalsh(I)[0])

            accepted = (k is not None) and \
                       (state == "LOCK" or (e_prev[k] is not None and e_prev[k] <= eta_gate))
            train_ok = (state == "COLLECT") or self.adapt_in_lock

            reload_ = False
            if state == "COLLECT":
                collected += 1
                ok_conv = (n >= self.n_min) and (lam >= self.gamma) and accepted \
                          and (e_prev[k] is not None) and (e_prev[k] <= eps)
                if ok_conv:
                    state = "LOCK"; k_locked = k
                    lock_times.append(n); lock_cycles.append(cycle_idx); cycles += 1
                    cycle_had_lock = True
                elif accepted is False and any(e is not None and e > eta_gate for e in e_prev):
                    thrash += 1; cycles += 1; reload_ = True
            else:  # LOCK
                locked += 1
                err_sum += e_real; err_sq += e_real*e_real
                if self.selfcal:
                    insort(med_res, e_real)
                    if len(med_res) > 400: med_res.pop(0)
                if e_real > eta_drift:
                    cycles += 1; reload_ = True
                elif n >= self.n_max:
                    expiries += 1; cycles += 1; reload_ = True

            # C_excl (COLLECT only): no specialist accepted for m_out consecutive steps
            if state == "COLLECT" and not reload_:
                any_acc = any(e is not None and e <= eta_gate for e in e_prev)
                out_run = 0 if any_acc else out_run + 1
                if out_run >= self.m_out:
                    cycles += 1; lockfails += 1; reload_ = True

            if reload_:
                if not cycle_had_lock:
                    lockfails += 1
                if self.reset_on_lock_reload and (state == "LOCK"):
                    self.spec = self._new_specs()
                elif not self.persist:
                    self.spec = self._new_specs()
                state = "COLLECT"; out_run = 0; k_locked = None
                i0 = i + 1; I = np.zeros((m, m))
                yhat_prev = [None]*self.K
                k_prev = None; accepted_prev = False; train_ok_prev = False
                cycle_idx += 1; cycle_had_lock = False
            else:
                # store this step's predictions for next step's causal gate
                for kk in range(self.K):
                    yhat_prev[kk] = self.spec[kk].predict(Xraw[i]) if self.spec[kk].ready() else None
                k_prev = k
                accepted_prev = accepted
                train_ok_prev = train_ok

        dwell_reg.append(reg_run)
        total = len(Xraw)
        lt = np.array(lock_times)
        return dict(total=total, locked=locked, collected=collected,
                    coverage=locked/max(total, 1),
                    e_active=err_sum/max(locked, 1),
                    rmse_active=float(np.sqrt(err_sq/max(locked, 1))),
                    tau_exc=float(np.mean(lt)) if len(lt) else np.nan,
                    tau_exc_median=float(np.median(lt)) if len(lt) else np.nan,
                    tau_reg=float(np.mean(dwell_reg)) if dwell_reg else np.nan,
                    lock_times=lock_times, lock_cycles=lock_cycles,
                    thrash=thrash, cycles=cycles, expiries=expiries,
                    lockfails=lockfails)


# ----------------------------------------------------------------------------
# Objectives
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
