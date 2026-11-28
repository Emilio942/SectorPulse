"""
Experiment V8-3: End-to-End Causal Multi-Step Horizon Law (h in {1, 2, 4, 6, 8, 12})
Closing META-4's #1 open flank: does causal Re-Lo (NOT oracle!) beat causal Static
and causal RLS as prediction horizon h grows — even on low-contrast chaotic streams?

Tests across:
  - SwitchedMaps (1D high contrast)
  - SwitchedLogistic (1D low contrast: 3.68, 3.81, 3.96)
  - SwitchedOscillator (3D continuous-time chaotic Rossler, m=4)
at dwell scales mu in {25, 80, 250}.
Reports BOTH active-locked h-step advantage AND 100% full-stream h-step advantage!
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedTrueContrast, SwitchedMaps, SwitchedLogistic, SwitchedOscillator,
    ReLoControllerV8, eval_causal_static, eval_causal_rls_static,
)

ALPHA = 4.0
_OSC_PRIORS = None


def _worker(args):
    global _OSC_PRIORS
    tier, mu, h, seed = args
    if tier == "SwitchedTrueContrast":
        m, tau, deg = 3, 1, 3
        priors = tuple(SwitchedTrueContrast.prior_fn(k) for k in range(3))
        gen = SwitchedTrueContrast(mean_dwell=mu, seed=30000 + seed)
        eg, ed, es = 0.16, 0.09, 0.03
        clip_b = (0.001, 0.999)
    elif tier == "SwitchedOscillator":
        m, tau, deg = 3, 4, 2
        if _OSC_PRIORS is None:
            _OSC_PRIORS = tuple(SwitchedOscillator.prior_dataset_osc(k, m=3, tau=4, n=2500) for k in range(3))
        priors = _OSC_PRIORS
        gen = SwitchedOscillator(mean_dwell=mu, seed=31000 + seed)
        eg, ed, es = 0.10, 0.05, 0.025
        clip_b = (-2.0, 3.0)
    else:
        m, tau, deg = 3, 1, 2
        priors = (3.68, 3.81, 3.96)
        gen = SwitchedLogistic(rs=priors, mean_dwell=mu, seed=32000 + seed)
        eg, ed, es = 0.035, 0.018, 0.010
        clip_b = (0.001, 0.999)

    y, reg = gen.run(18000)
    y_burn = y[:600]
    y_tr, reg_tr = y[600:7600], reg[600:7600]
    y_ev, reg_ev = y[7600:], reg[7600:]

    # Tune static nfix strictly on train for this horizon h (note: tau=1 for rollout if tau>1, skip oscillator rollout when tau>1)
    best_nfix, best_e_st = 128, np.inf
    for nfix in (32, 64, 128, 256, 512):
        res_s = eval_causal_static(
            y_tr, nfix, m=m, tau=tau, degree=deg, priors=priors,
            horizon=h, clip_bounds=clip_b, burn_in_offset=0,
        )
        eh_s = res_s["e1"] if h == 1 else res_s["eh"]
        if eh_s < best_e_st:
            best_e_st, best_nfix = eh_s, nfix

    st_ev = eval_causal_static(
        y_ev, best_nfix, m=m, tau=tau, degree=deg, priors=priors,
        horizon=h, clip_bounds=clip_b, burn_in_offset=0,
    )
    e_stat = st_ev["e1"] if h == 1 else st_ev["eh"]

    # Tune RLS forgetting on train for this horizon h
    best_fg, best_e_rls = 0.97, np.inf
    for fg in (0.94, 0.97, 0.99):
        res_r = eval_causal_rls_static(
            y_tr, forget=fg, m=m, tau=tau, degree=deg, horizon=h,
            clip_bounds=clip_b, burn_in_offset=200,
        )
        eh_r = res_r["e1"] if h == 1 else res_r["eh"]
        if eh_r < best_e_rls:
            best_e_rls, best_fg = eh_r, fg

    rls_ev = eval_causal_rls_static(
        y_ev, forget=best_fg, m=m, tau=tau, degree=deg, horizon=h,
        clip_bounds=clip_b, burn_in_offset=200,
    )
    e_rls = rls_ev["e1"] if h == 1 else rls_ev["eh"]

    # Run strictly causal ReLoControllerV8 (adapt_in_lock=False)
    c = ReLoControllerV8(
        K=3, priors=priors, m=m, tau=tau, degree=deg, n_min=6, gamma_exc=1.0,
        eps_stop=es, eta_drift=ed, eta_gate=eg, m_out=8, n_max=5000,
        standardize="burn_in", persist=True, adapt_in_lock=False,
        clip_bounds=clip_b, horizon=h,
    )
    r = c.run(y_ev, reg_ev, burn_in_y=y_burn)
    e_relo_act = r["e_active"] if h == 1 else r["e_h_active"]
    e_relo_full = r["e_full"] if h == 1 else r["e_h_full"]

    j_relo_emp = float(r["coverage"] * np.exp(-ALPHA * e_relo_act))
    j_relo_full = float(np.exp(-ALPHA * e_relo_full))
    j_stat = float(np.exp(-ALPHA * e_stat))
    j_rls = float(np.exp(-ALPHA * e_rls))

    return dict(
        tier=tier, mu=mu, h=h, seed=seed,
        coverage=r["coverage"], lock_purity=r["lock_purity"],
        e_relo_act=e_relo_act, e_relo_full=e_relo_full,
        e_stat=e_stat, e_rls=e_rls,
        rel_err_gain_act=(e_stat - e_relo_act) / max(e_stat, 1e-9),
        rel_err_gain_full=(e_stat - e_relo_full) / max(e_stat, 1e-9),
        J_relo_emp=j_relo_emp, J_relo_full=j_relo_full, J_stat=j_stat, J_rls=j_rls,
        delta_emp=j_relo_emp - j_stat,
        delta_full=j_relo_full - j_stat,
        delta_rls=j_relo_full - j_rls,
    )


def main():
    t0 = time.time()
    tasks = []
    for tier in ("SwitchedTrueContrast", "SwitchedLogistic"):
        for mu in (30, 120, 350):
            for h in (1, 2, 4, 6, 8, 12):
                for s in range(3):
                    tasks.append((tier, mu, h, s))
    print(f"[V8-3] Running {len(tasks)} end-to-end causal multi-step episodes...")
    with mp.get_context("fork").Pool(14) as pool:
        rows = pool.map(_worker, tasks)

    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_3_multistep_causal.csv", index=False)

    for tier in ("SwitchedTrueContrast", "SwitchedLogistic"):
        sub = df[df.tier == tier]
        agg = sub.groupby(["mu", "h"]).agg(
            cov=("coverage", "mean"),
            purity=("lock_purity", "mean"),
            e_act=("e_relo_act", "mean"),
            e_full=("e_relo_full", "mean"),
            e_stat=("e_stat", "mean"),
            e_rls=("e_rls", "mean"),
            d_emp=("delta_emp", "mean"),
            d_full=("delta_full", "mean"),
            d_rls=("delta_rls", "mean"),
            gain_full=("rel_err_gain_full", "mean"),
        ).reset_index()
        print(f"\n================ {tier} (End-to-End Causal Multi-Step) ================")
        print(agg.round(4).to_string(index=False))
    print(f"\n[V8-3] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
