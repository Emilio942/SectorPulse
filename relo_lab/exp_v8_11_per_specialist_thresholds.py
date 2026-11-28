"""
Experiment V8-11: The Heteroscedastic Sector Law — Global eta_drift vs
Per-Specialist Drift Thresholds eta_{drift,k}!

Directly tests our structural diagnosis of SwitchedMaps (logistic 3.9, sin(pi*x), tent 1.8):
  - e_in(logistic) ~ 0.0002, e_in(sine) ~ 0.004, e_in(tent, deg=2) ~ 0.067 (p95=0.143)
  - kappa(logistic, sine) = 0.040 < e_in(tent)!
Therefore ANY global scalar eta_drift faces an impossible dilemma:
  - Small eta_drift -> Tent false-abort catastrophe (cov collapses)
  - Large eta_drift -> Logistic<->Sine switches go undetected (lock_purity collapses to ~0.45!)

Replaces global eta_drift (Spec Eq. 10) with per-specialist eta_{drift, k} calibrated
causally from each specialist's own within-regime validation quantile (e.g., p98 on its
own prior/burn-in data) and compares against global eta_drift and Causal Static!
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedMaps, PolySpecialist, prior_dataset, embed,
    eval_causal_static, J_empirical, J_full,
)

ALPHA = 4.0


def run_per_spec_relo(y, reg, burn_in_y, priors, eta_drifts, eta_gates, eps_stops,
                      m=3, tau=1, degree=2, n_min=6, gamma_exc=1.0, m_out=8, n_max=5000):
    """Strictly causal Re-Lo controller with per-specialist (eps_k, eta_drift_k, eta_gate_k)."""
    K = len(priors)
    T = len(y)
    Xraw = embed(y, m, tau)
    N = len(Xraw)
    Xb = embed(burn_in_y, m, tau)
    mu_, sd_ = Xb.mean(axis=0), Xb.std(axis=0) + 1e-9
    Xs = (Xraw - mu_) / sd_

    specs = [PolySpecialist(m, degree=degree, prior_data=prior_dataset(p, m, tau)) for p in priors]
    I_mat = np.zeros((m, m))
    i0 = 0
    state = "COLLECT"
    out_run = 0
    k_locked = None
    yhat_prev = [None] * K

    locked = 0
    err_sum = 0.0
    full_err_sum = 0.0
    pure_lock = 0
    lock_times = []
    cur_reg = reg[(m - 1) * tau]
    reg_run = 0
    dwell_reg = []
    y_sum = float(np.sum(y[:(m - 1) * tau + 1]))
    y_cnt = (m - 1) * tau + 1

    end_i = N - 1
    for i in range(end_i):
        t_cur = i + (m - 1) * tau
        y_cur = y[t_cur]
        if i > 0:
            y_sum += y_cur
            y_cnt += 1
        r_now = reg[t_cur]
        if r_now != cur_reg:
            dwell_reg.append(reg_run)
            cur_reg = r_now
            reg_run = 0
        reg_run += 1

        # 1. Confirm previous predictions (100% causal)
        e_prev = [None] * K
        for kk in range(K):
            if yhat_prev[kk] is not None:
                e_prev[kk] = abs(y_cur - yhat_prev[kk]) / (abs(y_cur) + 0.1)

        # 2. Causal per-specialist normalized gate: score_k = e_prev[k] / eta_gate_k
        if state == "LOCK":
            k = k_locked
        else:
            cand = []
            for kk in range(K):
                if e_prev[kk] is not None and e_prev[kk] <= eta_gates[kk]:
                    # Normalize residual by specialist's own tolerance scale!
                    cand.append((e_prev[kk] / eta_gates[kk], e_prev[kk], kk))
            if cand:
                _, _, k = min(cand)
            else:
                k = None

        # 3. Predict BEFORE observing ynext
        yhat = specs[k].predict(Xraw[i]) if k is not None else (y_sum / max(y_cnt, 1))
        ynext = y[t_cur + 1]
        e_real = abs(ynext - yhat) / (abs(ynext) + 0.1)
        full_err_sum += e_real

        n = i - i0 + 1
        I_mat += np.outer(Xs[i], Xs[i])
        lam = float(np.linalg.eigvalsh(I_mat)[0])

        reload_ = False
        if state == "COLLECT":
            if (k is not None) and (n >= n_min) and (lam >= gamma_exc) and (e_prev[k] is not None) and (e_prev[k] <= eps_stops[k]):
                state = "LOCK"
                k_locked = k
                lock_times.append(n)
                out_run = 0
            elif k is None and any(e is not None for e in e_prev):
                out_run += 1
                if out_run >= m_out:
                    reload_ = True
            else:
                out_run = 0
        else:
            locked += 1
            err_sum += e_real
            if k_locked == reg[t_cur + 1]:
                pure_lock += 1
            if e_real > eta_drifts[k_locked] or n >= n_max:
                reload_ = True

        if reload_:
            state = "COLLECT"
            k_locked = None
            out_run = 0
            i0 = i + 1
            I_mat = np.zeros((m, m))
            yhat_prev = [None] * K
        else:
            for kk in range(K):
                yhat_prev[kk] = specs[kk].predict(Xraw[i])

    dwell_reg.append(reg_run)
    total = max(end_i, 1)
    cov = locked / total
    e_act = err_sum / max(locked, 1)
    e_full = full_err_sum / total
    tau_exc = float(np.mean(lock_times)) if lock_times else np.nan
    tau_reg = float(np.mean(dwell_reg)) if dwell_reg else np.nan
    return dict(
        cov=cov, purity=pure_lock / max(locked, 1), e_act=e_act, e_full=e_full,
        J_emp=J_empirical(cov, e_act, ALPHA), J_full=J_full(e_full, ALPHA),
        tau_exc=tau_exc, tau_reg=tau_reg,
        rho=tau_reg / tau_exc if np.isfinite(tau_exc) and tau_exc > 0 else np.nan,
    )


def _worker(args):
    mu, seed = args
    priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
    gen = SwitchedMaps(mean_dwell=mu, seed=85000 + seed)
    y, reg = gen.run(22000)
    y_burn = y[:600]
    y_tr, reg_tr = y[600:8600], reg[600:8600]
    y_ev, reg_ev = y[8600:], reg[8600:]

    # Calibrate per-specialist quantiles strictly from prior validation residuals (zero test leakage!)
    q98 = []
    for p in priors:
        Xp, yp = prior_dataset(p, 3, 1, n=2500)
        sp = PolySpecialist(3, degree=2, prior_data=(Xp[:1800], yp[:1800]), prior_weight=40.0)
        errs = [abs(yp[j] - sp.predict(Xp[j])) / (abs(yp[j]) + 0.1) for j in range(1800, len(yp))]
        q98.append(float(np.percentile(errs, 98)))

    # Per-specialist thresholds: tight on logistic/sine, wide on tent!
    ed_ps = [max(0.018, 1.4 * q) for q in q98]
    eg_ps = [max(0.025, 1.8 * q) for q in q98]
    es_ps = [max(0.015, 1.2 * q) for q in q98]
    r_ps = run_per_spec_relo(y_ev, reg_ev, y_burn, priors, ed_ps, eg_ps, es_ps)

    # Best global scalar threshold tuned on train
    best_g, best_sc = None, -1.0
    for ed in (0.04, 0.08, 0.14, 0.22):
        rg = run_per_spec_relo(y_tr, reg_tr, y_burn, priors, [ed]*3, [ed*1.5]*3, [ed*0.4]*3)
        if rg["J_emp"] > best_sc:
            best_sc, best_g = rg["J_emp"], ed
    r_gl = run_per_spec_relo(y_ev, reg_ev, y_burn, priors, [best_g]*3, [best_g*1.5]*3, [best_g*0.4]*3)

    # Causal Static tuned on train
    best_nf, best_st = 64, -1.0
    for nf in (16, 32, 64, 128, 256, 512):
        rs = eval_causal_static(y_tr, nf, m=3, tau=1, degree=2, priors=priors, burn_in_offset=0)
        sc = float(np.exp(-ALPHA * rs["e1"]))
        if sc > best_st:
            best_st, best_nf = sc, nf
    st_ev = eval_causal_static(y_ev, best_nf, m=3, tau=1, degree=2, priors=priors, burn_in_offset=0)
    j_stat = float(np.exp(-ALPHA * st_ev["e1"]))

    return dict(
        mu=mu, seed=seed,
        rho_ps=r_ps["rho"],
        cov_gl=r_gl["cov"], purity_gl=r_gl["purity"], J_emp_gl=r_gl["J_emp"], J_full_gl=r_gl["J_full"],
        cov_ps=r_ps["cov"], purity_ps=r_ps["purity"], J_emp_ps=r_ps["J_emp"], J_full_ps=r_ps["J_full"],
        J_stat=j_stat,
        d_emp_gl=r_gl["J_emp"] - j_stat,
        d_emp_ps=r_ps["J_emp"] - j_stat,
        d_full_ps=r_ps["J_full"] - j_stat,
    )


def main():
    t0 = time.time()
    tasks = [(mu, s) for mu in (12, 26, 60, 140, 300, 600, 1200) for s in range(5)]
    print(f"[V8-11] Global vs Per-Specialist Drift Thresholds on SwitchedMaps ({len(tasks)} episodes)...")
    with mp.get_context("fork").Pool(14) as pool:
        rows = pool.map(_worker, tasks)
    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_11_per_specialist.csv", index=False)
    agg = df.groupby("mu").mean(numeric_only=True).reset_index()
    print(agg[["mu", "rho_ps", "purity_gl", "purity_ps", "J_emp_gl", "J_emp_ps", "J_full_ps", "J_stat", "d_emp_gl", "d_emp_ps", "d_full_ps"]].round(4).to_string(index=False))
    print(f"[V8-11] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
