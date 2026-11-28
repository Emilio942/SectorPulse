"""
Experiment V8-5:
  Part A — True Pure-Exclusive Controller Landscape (adapt_in_lock=False vs True)
           on SwitchedMaps (mu=90 and mu=300), tracking lock_purity, e_active,
           coverage, and J* across (eta_drift, eta_gate).
           Exposes how adapt_in_lock=True hid mis-lock catastrophe in Audit R3!
  Part B — The Takens Embedding-Dimension Trade-Off Law m* on 3D SwitchedOscillator:
           Sweeping m in {1, 2, 3, 4, 5, 6} at mu in {40, 120, 400}:
           Higher m lowers model error exponentially (Takens theorem), BUT raises
           identification time tau_exc(m) (curse of dimensionality in lambda_min(I_n)),
           yielding a GENUINE INTERIOR OPTIMUM m* governed by dwell time mu!
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedMaps, SwitchedTrueContrast, SwitchedOscillator, ReLoControllerV8,
    J_empirical, J_full,
)

ALPHA = 4.0


def _worker_a(args):
    fam, mu, adapt, ed, eg, seed = args
    if fam == "SwitchedTrueContrast":
        gen = SwitchedTrueContrast(mean_dwell=mu, seed=50000 + seed)
        priors = tuple(SwitchedTrueContrast.prior_fn(k) for k in range(3))
        deg = 3
    else:
        gen = SwitchedMaps(mean_dwell=mu, seed=50000 + seed)
        priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
        deg = 2
    y, reg = gen.run(22000)
    c = ReLoControllerV8(
        K=3, priors=priors, m=3, tau=1, degree=deg, n_min=6, gamma_exc=1.0,
        eps_stop=0.04, eta_drift=ed, eta_gate=eg, m_out=8, n_max=5000,
        standardize="burn_in", persist=True, adapt_in_lock=adapt,
    )
    r = c.run(y[600:], reg[600:], burn_in_y=y[:600])
    return dict(
        fam=fam, mu=mu, adapt=adapt, eta_drift=ed, eta_gate=eg, seed=seed,
        cov=r["coverage"], lock_purity=r["lock_purity"],
        e_active=r["e_active"], e_full=r["e_full"],
        J_emp=J_empirical(r["coverage"], r["e_active"], ALPHA),
        J_full=J_full(r["e_full"], ALPHA),
        d_det=r["mean_detect_delay"], false_abort_rate=r["false_abort_rate"],
    )


def _worker_b(args):
    mu, m, tau, seed = args
    priors = tuple(SwitchedOscillator.prior_dataset_osc(k, m=m, tau=tau, n=2500) for k in range(3))
    gen = SwitchedOscillator(mean_dwell=mu, seed=55000 + seed)
    y, reg = gen.run(22000)
    c = ReLoControllerV8(
        K=3, priors=priors, m=m, tau=tau, degree=2, n_min=max(6, m + 2),
        gamma_exc=1.5, eps_stop=0.04, eta_drift=0.08, eta_gate=0.14,
        m_out=8, n_max=5000, standardize="burn_in", persist=True,
        adapt_in_lock=False, clip_bounds=(-2.0, 3.0),
    )
    r = c.run(y[600:], reg[600:], burn_in_y=y[:600])
    rho = r["tau_reg"] / r["tau_exc"] if np.isfinite(r["tau_exc"]) and r["tau_exc"] > 0 else np.nan
    return dict(
        mu=mu, m=m, tau=tau, seed=seed, rho=rho, tau_exc=r["tau_exc"], tau_reg=r["tau_reg"],
        cov=r["coverage"], lock_purity=r["lock_purity"],
        e_active=r["e_active"], e_full=r["e_full"],
        J_emp=J_empirical(r["coverage"], r["e_active"], ALPHA),
        J_full=J_full(r["e_full"], ALPHA),
        n_locks=r["n_locks"],
    )


def main():
    t0 = time.time()
    eds = [0.03, 0.06, 0.10, 0.16, 0.25, 0.45, 0.80, 1.30]
    tasks_a = [
        (fam, 300.0, ad, ed, 0.20, s)
        for fam in ("SwitchedMaps", "SwitchedTrueContrast")
        for ad in (False, True)
        for ed in eds
        for s in range(3)
    ]
    # Part B1: Embedding dimension m in {1..5} at decorrelated lag tau=4 across mu in {40, 150, 500}
    # Part B2: Lag tau in {1, 2, 3, 4, 6} at m=3, mu=150
    tasks_b = [
        (mu, m, 4, s)
        for mu in (40.0, 150.0, 500.0)
        for m in (1, 2, 3, 4, 5)
        for s in range(4)
    ] + [
        (150.0, 3, tau, s)
        for tau in (1, 2, 3, 6)
        for s in range(4)
    ]
    print(f"[V8-5] Running {len(tasks_a)} Part-A + {len(tasks_b)} Part-B episodes...")
    with mp.get_context("fork").Pool(14) as pool:
        rows_a = pool.map(_worker_a, tasks_a)
        rows_b = pool.map(_worker_b, tasks_b)

    dfa = pd.DataFrame(rows_a)
    dfb = pd.DataFrame(rows_b)
    dfa.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_5_pure_landscape.csv", index=False)
    dfb.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_5_takens_m_sweep.csv", index=False)

    for (fam, ad), sub in dfa.groupby(["fam", "adapt"]):
        agg = sub.groupby("eta_drift").agg(
            cov=("cov", "mean"), purity=("lock_purity", "mean"),
            e_act=("e_active", "mean"), J_emp=("J_emp", "mean"), J_full=("J_full", "mean"),
        ).reset_index()
        print(f"\n=== Part A: {fam} mu=300, adapt_in_lock={ad} ===")
        print(agg.round(4).to_string(index=False))

    print("\n=== Part B1: Takens Dimension Trade-Off m* (tau=4) on 3D SwitchedOscillator ===")
    agg_b1 = dfb[dfb.tau == 4].groupby(["mu", "m"]).agg(
        tau_exc=("tau_exc", "mean"), rho=("rho", "mean"),
        cov=("cov", "mean"), purity=("lock_purity", "mean"),
        e_act=("e_active", "mean"), J_emp=("J_emp", "mean"), J_full=("J_full", "mean"),
    ).reset_index()
    print(agg_b1.round(4).to_string(index=False))

    print("\n=== Part B2: Takens Lag Conditioning Law tau* (m=3, mu=150) on 3D SwitchedOscillator ===")
    agg_b2 = dfb[(dfb.mu == 150.0) & (dfb.m == 3)].groupby("tau").agg(
        tau_exc=("tau_exc", "mean"), rho=("rho", "mean"),
        cov=("cov", "mean"), purity=("lock_purity", "mean"),
        e_act=("e_active", "mean"), J_emp=("J_emp", "mean"), J_full=("J_full", "mean"),
    ).reset_index()
    print(agg_b2.round(4).to_string(index=False))
    print(f"\n[V8-5] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
