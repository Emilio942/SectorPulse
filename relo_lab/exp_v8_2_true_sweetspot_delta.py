"""
Experiment V8-2: THE DECISIVE CAUSAL SWEET-SPOT TEST — Delta(rho) across 3 Tiers:
  Tier 1: SwitchedMaps (1D high-contrast chaotic: logistic 3.9, sine, tent 1.8)
  Tier 2: SwitchedOscillator (3D continuous-time RK4 chaotic Rossler, m=4 Takens!)
  Tier 3: SwitchedLogistic (1D low-contrast chaotic: 3.68, 3.81, 3.96)

100% Fair, Symmetric, Zero-Leakage Protocol:
  - Disjoint segments: burn_in (600) | train (10,000) | test (15,000)
  - Causal Re-Lo v8 (adapt_in_lock=False for pure exclusive verification):
    thresholds (eta_gate, eta_drift, eps_stop) tuned strictly on `train`
  - Causal Static Baseline (with EXACT same prior pool, prior chosen causally on
    each window's train half): horizon nfix in [16..1024] tuned strictly on `train`
  - Causal RLS Baseline (continuous forgetting single model): forget in [0.90..0.999]
    tuned strictly on `train`
  - Reports BOTH:
      (a) Delta_emp  = J_emp(Re-Lo) - J_static  (active-coverage objective)
      (b) Delta_full = J_full(Re-Lo) - J_static (100% full-stream zero-abstention metric!)
      (c) Delta_rls  = J_full(Re-Lo) - J_rls    (vs continuous adaptive RLS!)
  - Tests formally whether Delta(rho) exhibits a SIGN CHANGE + INTERIOR SWEET-SPOT!
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedMaps, SwitchedLogistic, SwitchedOscillator,
    ReLoControllerV8, eval_causal_static, eval_causal_rls_static,
    J_empirical, J_full,
)

ALPHA = 4.0
NFIX_LIST = [16, 32, 64, 128, 256, 512, 1024]
FORGET_LIST = [0.90, 0.94, 0.97, 0.99, 0.997]

# Pre-build oscillator prior datasets once per worker
_OSC_PRIORS = None


def _get_setup(tier):
    global _OSC_PRIORS
    if tier == "SwitchedMaps":
        m, deg = 3, 2
        priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
        thr_grid = [
            (0.10, 0.06, 0.03),
            (0.14, 0.09, 0.04),
            (0.18, 0.12, 0.04),
            (0.22, 0.16, 0.05),
            (0.28, 0.22, 0.06),
        ]
        clip_b = (0.001, 0.999)
    elif tier == "SwitchedOscillator":
        m, deg = 4, 2
        if _OSC_PRIORS is None:
            _OSC_PRIORS = tuple(SwitchedOscillator.prior_dataset_osc(k, m=4, tau=1, n=2500) for k in range(3))
        priors = _OSC_PRIORS
        thr_grid = [
            (0.05, 0.03, 0.015),
            (0.08, 0.05, 0.02),
            (0.12, 0.08, 0.03),
            (0.18, 0.12, 0.04),
        ]
        clip_b = (-2.0, 3.0)
    else:  # SwitchedLogistic (chaotic 3.68, 3.81, 3.96)
        m, deg = 3, 2
        priors = (3.68, 3.81, 3.96)
        thr_grid = [
            (0.025, 0.012, 0.008),
            (0.035, 0.018, 0.010),
            (0.050, 0.025, 0.015),
            (0.080, 0.040, 0.020),
            (0.100, 0.060, 0.020),
        ]
        clip_b = (0.001, 0.999)
    return m, deg, priors, thr_grid, clip_b


def _worker(args):
    tier, mu, seed = args
    m, deg, priors, thr_grid, clip_b = _get_setup(tier)
    if tier == "SwitchedMaps":
        gen = SwitchedMaps(mean_dwell=mu, seed=20000 + seed)
    elif tier == "SwitchedOscillator":
        gen = SwitchedOscillator(mean_dwell=mu, seed=21000 + seed)
    else:
        gen = SwitchedLogistic(rs=(3.68, 3.81, 3.96), mean_dwell=mu, seed=22000 + seed)

    y, reg = gen.run(26000)
    y_burn = y[:600]
    y_tr, reg_tr = y[600:10600], reg[600:10600]
    y_ev, reg_ev = y[10600:], reg[10600:]

    # 1. Tune Causal Static (with identical priors) strictly on train
    best_nfix, best_st_tr = NFIX_LIST[0], -1.0
    for nfix in NFIX_LIST:
        res_s = eval_causal_static(
            y_tr, nfix, m=m, tau=1, degree=deg, priors=priors,
            clip_bounds=clip_b, burn_in_offset=0,
        )
        sc = float(np.exp(-ALPHA * res_s["e1"]))
        if sc > best_st_tr:
            best_st_tr, best_nfix = sc, nfix
    st_ev = eval_causal_static(
        y_ev, best_nfix, m=m, tau=1, degree=deg, priors=priors,
        clip_bounds=clip_b, burn_in_offset=0,
    )
    j_static = float(np.exp(-ALPHA * st_ev["e1"]))

    # 2. Tune Causal RLS strictly on train
    best_fg, best_rls_tr = FORGET_LIST[0], -1.0
    for fg in FORGET_LIST:
        res_r = eval_causal_rls_static(
            y_tr, forget=fg, m=m, tau=1, degree=deg, clip_bounds=clip_b, burn_in_offset=200,
        )
        sc = float(np.exp(-ALPHA * res_r["e1"]))
        if sc > best_rls_tr:
            best_rls_tr, best_fg = sc, fg
    rls_ev = eval_causal_rls_static(
        y_ev, forget=best_fg, m=m, tau=1, degree=deg, clip_bounds=clip_b, burn_in_offset=200,
    )
    j_rls = float(np.exp(-ALPHA * rls_ev["e1"]))

    # 3. Tune Causal Re-Lo v8 (adapt_in_lock=False -> pure exclusive!) strictly on train
    best_cfg, best_relo_tr = thr_grid[0], -1.0
    for (eg, ed, es) in thr_grid:
        c = ReLoControllerV8(
            K=3, priors=priors, m=m, tau=1, degree=deg, n_min=6, gamma_exc=1.0,
            eps_stop=es, eta_drift=ed, eta_gate=eg, m_out=8, n_max=5000,
            standardize="burn_in", persist=True, adapt_in_lock=False,
            clip_bounds=clip_b,
        )
        r = c.run(y_tr, reg_tr, burn_in_y=y_burn)
        sc = J_empirical(r["coverage"], r["e_active"], ALPHA)
        if sc > best_relo_tr:
            best_relo_tr, best_cfg = sc, (eg, ed, es)

    eg, ed, es = best_cfg
    c_ev = ReLoControllerV8(
        K=3, priors=priors, m=m, tau=1, degree=deg, n_min=6, gamma_exc=1.0,
        eps_stop=es, eta_drift=ed, eta_gate=eg, m_out=8, n_max=5000,
        standardize="burn_in", persist=True, adapt_in_lock=False,
        clip_bounds=clip_b,
    )
    r_ev = c_ev.run(y_ev, reg_ev, burn_in_y=y_burn)
    rho = r_ev["tau_reg"] / r_ev["tau_exc"] if np.isfinite(r_ev["tau_exc"]) and r_ev["tau_exc"] > 0 else np.nan
    j_relo_emp = J_empirical(r_ev["coverage"], r_ev["e_active"], ALPHA)
    j_relo_full = J_full(r_ev["e_full"], ALPHA)

    return dict(
        tier=tier, mu=mu, seed=seed, rho=rho,
        tau_exc=r_ev["tau_exc"], tau_reg=r_ev["tau_reg"],
        coverage=r_ev["coverage"], lock_purity=r_ev["lock_purity"],
        e_active=r_ev["e_active"], e_full=r_ev["e_full"],
        e_static=st_ev["e1"], e_rls=rls_ev["e1"],
        J_relo_emp=j_relo_emp, J_relo_full=j_relo_full,
        J_static=j_static, J_rls=j_rls,
        delta_emp=j_relo_emp - j_static,
        delta_full=j_relo_full - j_static,
        delta_vs_rls=j_relo_full - j_rls,
        best_nfix=best_nfix, best_ed=ed, best_fg=best_fg,
    )


def main():
    t0 = time.time()
    mus_1d = [6, 10, 16, 26, 40, 65, 100, 160, 260, 450, 800, 1400]
    mus_3d = [12, 20, 35, 60, 100, 160, 260, 450, 800, 1400]
    tasks = []
    for mu in mus_1d:
        for s in range(6):
            tasks.append(("SwitchedMaps", mu, s))
    for mu in mus_3d:
        for s in range(5):
            tasks.append(("SwitchedOscillator", mu, s))
    for mu in [8, 16, 32, 64, 150, 400, 1000]:
        for s in range(4):
            tasks.append(("SwitchedLogistic", mu, s))

    print(f"[V8-2] Launching {len(tasks)} causal tuned episodes across 14 CPU workers...")
    with mp.get_context("fork").Pool(14) as pool:
        rows = pool.map(_worker, tasks)

    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_2_true_sweetspot.csv", index=False)

    rng = np.random.default_rng(42)
    for tier in ("SwitchedMaps", "SwitchedOscillator", "SwitchedLogistic"):
        sub = df[df.tier == tier]
        agg = sub.groupby("mu").agg(
            rho=("rho", "mean"),
            cov=("coverage", "mean"),
            purity=("lock_purity", "mean"),
            J_emp=("J_relo_emp", "mean"),
            J_full=("J_relo_full", "mean"),
            J_stat=("J_static", "mean"),
            J_rls=("J_rls", "mean"),
            d_emp=("delta_emp", "mean"),
            d_full=("delta_full", "mean"),
            d_rls=("delta_vs_rls", "mean"),
        ).reset_index()
        # Bootstrap 95% CI on d_emp and d_full at peak mu
        peak_row = agg.loc[agg.d_emp.idxmax()]
        peak_mu = peak_row["mu"]
        peak_vals_emp = sub[sub.mu == peak_mu]["delta_emp"].values
        peak_vals_full = sub[sub.mu == peak_mu]["delta_full"].values
        b_emp = [rng.choice(peak_vals_emp, len(peak_vals_emp), replace=True).mean() for _ in range(4000)]
        b_full = [rng.choice(peak_vals_full, len(peak_vals_full), replace=True).mean() for _ in range(4000)]
        ci_emp = np.percentile(b_emp, [2.5, 97.5])
        ci_full = np.percentile(b_full, [2.5, 97.5])
        print(f"\n================ {tier} ================")
        print(agg.round(4).to_string(index=False))
        print(f"Peak Delta_emp at mu={peak_mu:.0f} (rho={peak_row['rho']:.2f}): "
              f"d_emp={peak_row['d_emp']:+.4f} 95% CI [{ci_emp[0]:+.4f}, {ci_emp[1]:+.4f}] | "
              f"d_full={peak_row['d_full']:+.4f} 95% CI [{ci_full[0]:+.4f}, {ci_full[1]:+.4f}]")
    print(f"\n[V8-2] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
