"""
Experiment V8-6: Genuine Prior-Free Causal Re-Lo (Zero Ground-Truth Equations!)
vs Prior-Free Causal Static vs Causal RLS across:
  - SwitchedMaps (1D high contrast)
  - SwitchedOscillator (3D continuous-time chaotic Rossler, m=4)

Neither Re-Lo nor Static nor RLS receives ANY ground-truth generator equations!
Tests:
  1. Can PriorFreeReLoController bootstrap from K=0 specialists purely causally?
  2. Does it discover the true regime count (K=3) and achieve warm re-lock on revisit?
  3. How does it compare to Prior-Free Static and Causal RLS on BOTH active J_emp
     AND 100% symmetric full-stream error (J_full) across mu in [30..1000]?
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedTrueContrast, SwitchedOscillator, PriorFreeReLoController,
    eval_causal_static, eval_causal_rls_static, J_empirical, J_full,
)

ALPHA = 4.0


def _worker(args):
    tier, mu, seed = args
    if tier == "SwitchedTrueContrast":
        m, tau, deg = 3, 1, 3
        gen = SwitchedTrueContrast(mean_dwell=mu, seed=60000 + seed)
        clip_b = (0.001, 0.999)
        pf_grid = [
            dict(n_spawn=36, eps_stop=0.04, eps_spawn=0.05, eta_drift=0.10, eta_gate=0.14),
            dict(n_spawn=48, eps_stop=0.06, eps_spawn=0.07, eta_drift=0.14, eta_gate=0.18),
            dict(n_spawn=32, eps_stop=0.03, eps_spawn=0.04, eta_drift=0.08, eta_gate=0.12),
        ]
    else:
        m, tau, deg = 3, 4, 2
        gen = SwitchedOscillator(mean_dwell=mu, seed=61000 + seed)
        clip_b = (-2.0, 3.0)
        pf_grid = [
            dict(n_spawn=36, eps_stop=0.03, eps_spawn=0.04, eta_drift=0.07, eta_gate=0.10),
            dict(n_spawn=48, eps_stop=0.04, eps_spawn=0.05, eta_drift=0.10, eta_gate=0.14),
            dict(n_spawn=30, eps_stop=0.025, eps_spawn=0.035, eta_drift=0.06, eta_gate=0.08),
        ]

    y, reg = gen.run(22000)
    y_burn = y[:600]
    y_tr, reg_tr = y[600:8600], reg[600:8600]
    y_ev, reg_ev = y[8600:], reg[8600:]

    # 1. Tune Prior-Free Causal Static strictly on train
    best_nfix, best_st = 64, -1.0
    for nfix in (48, 96, 192, 384, 768):
        rs = eval_causal_static(
            y_tr, nfix, m=m, tau=tau, degree=deg, priors=None,
            clip_bounds=clip_b, burn_in_offset=0,
        )
        sc = float(np.exp(-ALPHA * rs["e1"]))
        if sc > best_st:
            best_st, best_nfix = sc, nfix
    st_ev = eval_causal_static(
        y_ev, best_nfix, m=m, tau=tau, degree=deg, priors=None,
        clip_bounds=clip_b, burn_in_offset=0,
    )
    j_static = float(np.exp(-ALPHA * st_ev["e1"]))

    # 2. Tune Causal RLS strictly on train
    best_fg, best_rls = 0.97, -1.0
    for fg in (0.92, 0.96, 0.985, 0.995):
        rr = eval_causal_rls_static(
            y_tr, forget=fg, m=m, tau=tau, degree=deg, clip_bounds=clip_b, burn_in_offset=200,
        )
        sc = float(np.exp(-ALPHA * rr["e1"]))
        if sc > best_rls:
            best_rls, best_fg = sc, fg
    rls_ev = eval_causal_rls_static(
        y_ev, forget=best_fg, m=m, tau=tau, degree=deg, clip_bounds=clip_b, burn_in_offset=200,
    )
    j_rls = float(np.exp(-ALPHA * rls_ev["e1"]))

    # 3. Tune Prior-Free Re-Lo strictly on train
    best_cfg, best_pf = pf_grid[0], -1.0
    for cfg in pf_grid:
        c = PriorFreeReLoController(m=m, tau=tau, degree=deg, K_max=8, clip_bounds=clip_b, **cfg)
        r = c.run(y_tr, reg_tr, burn_in_y=y_burn)
        sc = J_full(r["e_full"], ALPHA)
        if sc > best_pf:
            best_pf, best_cfg = sc, cfg

    c_ev = PriorFreeReLoController(m=m, tau=tau, degree=deg, K_max=8, clip_bounds=clip_b, **best_cfg)
    r_ev = c_ev.run(y_ev, reg_ev, burn_in_y=y_burn)
    rho = r_ev["tau_reg"] / r_ev["tau_exc"] if np.isfinite(r_ev["tau_exc"]) and r_ev["tau_exc"] > 0 else np.nan
    j_pf_emp = J_empirical(r_ev["coverage"], r_ev["e_active"], ALPHA)
    j_pf_full = J_full(r_ev["e_full"], ALPHA)

    return dict(
        tier=tier, mu=mu, seed=seed, rho=rho,
        tau_exc=r_ev["tau_exc"], tau_reg=r_ev["tau_reg"],
        cov=r_ev["coverage"], e_act=r_ev["e_active"], e_full=r_ev["e_full"],
        e_stat=st_ev["e1"], e_rls=rls_ev["e1"],
        J_pf_emp=j_pf_emp, J_pf_full=j_pf_full, J_stat=j_static, J_rls=j_rls,
        d_full_stat=j_pf_full - j_static,
        d_full_rls=j_pf_full - j_rls,
        d_emp_stat=j_pf_emp - j_static,
        n_disc=r_ev["n_discovered"], spawns=r_ev["spawns"],
    )


def main():
    t0 = time.time()
    tasks = []
    for tier in ("SwitchedTrueContrast", "SwitchedOscillator"):
        for mu in (30, 60, 120, 250, 500, 1000):
            for s in range(5):
                tasks.append((tier, mu, s))
    print(f"[V8-6] Running {len(tasks)} prior-free discovery episodes...")
    with mp.get_context("fork").Pool(14) as pool:
        rows = pool.map(_worker, tasks)

    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_6_prior_free.csv", index=False)

    for tier in ("SwitchedTrueContrast", "SwitchedOscillator"):
        sub = df[df.tier == tier]
        agg = sub.groupby("mu").agg(
            rho=("rho", "mean"), cov=("cov", "mean"),
            e_act=("e_act", "mean"), e_full=("e_full", "mean"),
            e_stat=("e_stat", "mean"), e_rls=("e_rls", "mean"),
            J_pf_f=("J_pf_full", "mean"), J_stat=("J_stat", "mean"), J_rls=("J_rls", "mean"),
            d_stat=("d_full_stat", "mean"), d_rls=("d_full_rls", "mean"),
            n_disc=("n_disc", "mean"),
        ).reset_index()
        print(f"\n=== Prior-Free Causal Re-Lo vs Static & RLS: {tier} ===")
        print(agg.round(4).to_string(index=False))
    print(f"\n[V8-6] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
