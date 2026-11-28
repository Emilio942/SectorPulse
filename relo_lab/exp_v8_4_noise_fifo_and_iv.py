"""
Experiment V8-4:
  Part A — True FIFO Sliding-Window Self-Calibration vs v7's Broken Sorted pop(0)
           vs Fixed Thresholds across White Noise, AR(1) Colored Noise, and Outliers
           (2%, 5%, 10%) on BOTH SwitchedMaps and SwitchedLogistic (adapt_in_lock=False!).
           Directly tests whether Cycle 6025's "self-calibration hurts outliers" was
           solely an artifact of the sorted-list pop(0) max-heap bug!
  Part B — Solving Cycle 6006's Noise-Philic Excitation:
           Compares exc_mode in {'raw', 'debiased', 'iv'} across sigma in [0..0.08]
           to verify whether Disjoint-Lag Instrumental-Variable (IV) excitation and
           noise-debiased excitation eliminate noise-accelerated false lock-in!
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedMaps, SwitchedLogistic, ReLoControllerV8,
    add_noise, add_ar1_noise, add_outliers, J_empirical, J_full,
)
from core_v7 import ReLoController as ReLoControllerV7

ALPHA = 4.0


def _worker_a(args):
    fam, noise_type, param, mode, seed = args
    if fam == "SwitchedMaps":
        gen = SwitchedMaps(mean_dwell=150.0, seed=40000 + seed)
        priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
        base = (0.04, 0.12, 0.18)
    else:
        rs = (3.68, 3.81, 3.96)
        gen = SwitchedLogistic(rs=rs, mean_dwell=150.0, seed=41000 + seed)
        priors = rs
        base = (0.015, 0.035, 0.06)

    y, reg = gen.run(22000)
    if noise_type == "white" and param > 0:
        y = add_noise(y, param, seed=42000 + seed)
    elif noise_type == "ar1":
        y = add_ar1_noise(y, param, phi=0.9, seed=42000 + seed)
    elif noise_type == "outliers":
        y = add_outliers(y, p=param, seed=42000 + seed)

    y_burn = y[:600]
    y_ev, reg_ev = y[600:], reg[600:]
    eps0, ed0, eg0 = base

    if mode == "v7_broken_pop0":
        c = ReLoControllerV7(
            K=3, priors=priors, m=3, tau=1, gamma_exc=1.0,
            eps_stop=eps0, eta_drift=ed0, eta_gate=eg0,
            persist=True, adapt_in_lock=False, n_max=5000, selfcal=True,
        )
        r = c.run(y_ev, reg_ev)
        e_full = np.nan
        purity = np.nan
    else:
        sc_mode = "none" if mode == "fixed" else mode
        c = ReLoControllerV8(
            K=3, priors=priors, m=3, tau=1, degree=2, n_min=6, gamma_exc=1.0,
            eps_stop=eps0, eta_drift=ed0, eta_gate=eg0, m_out=8, n_max=5000,
            standardize="burn_in", persist=True, adapt_in_lock=False,
            selfcal_mode=sc_mode, selfcal_win=400,
        )
        r = c.run(y_ev, reg_ev, burn_in_y=y_burn)
        e_full = r["e_full"]
        purity = r["lock_purity"]

    return dict(
        part="A", fam=fam, noise=f"{noise_type}_{param}", mode=mode, seed=seed,
        cov=r["coverage"], e_active=r["e_active"], e_full=e_full,
        lock_purity=purity, J_emp=J_empirical(r["coverage"], r["e_active"], ALPHA),
        J_full=J_full(e_full, ALPHA) if np.isfinite(e_full) else np.nan,
        tau_exc=r["tau_exc"],
    )


def _worker_b(args):
    exc_mode, sigma, seed = args
    gen = SwitchedMaps(mean_dwell=150.0, seed=45000 + seed)
    priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
    y, reg = gen.run(22000)
    if sigma > 0:
        y = add_noise(y, sigma, seed=46000 + seed)
    y_burn = y[:600]
    y_ev, reg_ev = y[600:], reg[600:]
    # For IV excitation, disjoint-lag cross-covariance singular values are ~0.25x raw eigenvalues,
    # so calibrate gamma_exc at sigma=0 so all 3 modes share similar baseline tau_exc (~8-12 steps)!
    gamma_map = {"raw": 2.0, "debiased": 2.0, "iv": 0.45}
    c = ReLoControllerV8(
        K=3, priors=priors, m=3, tau=1, degree=2, n_min=6,
        gamma_exc=gamma_map[exc_mode],
        eps_stop=0.04, eta_drift=0.12, eta_gate=0.18, m_out=8, n_max=5000,
        standardize="burn_in", persist=True, adapt_in_lock=False,
        selfcal_mode="fifo_mad", selfcal_win=400, exc_mode=exc_mode,
    )
    r = c.run(y_ev, reg_ev, burn_in_y=y_burn)
    return dict(
        part="B", exc_mode=exc_mode, sigma=sigma, seed=seed,
        tau_exc=r["tau_exc"], tau_exc_med=r["tau_exc_median"],
        cov=r["coverage"], lock_purity=r["lock_purity"],
        e_active=r["e_active"], e_full=r["e_full"],
        J_emp=J_empirical(r["coverage"], r["e_active"], ALPHA),
        J_full=J_full(r["e_full"], ALPHA),
    )


def main():
    t0 = time.time()
    tasks_a = []
    noises = [
        ("white", 0.0), ("white", 0.02), ("white", 0.05),
        ("ar1", 0.02),
        ("outliers", 0.02), ("outliers", 0.05), ("outliers", 0.10),
    ]
    modes = ["fixed", "v7_broken_pop0", "fifo_median", "fifo_mad"]
    for fam in ("SwitchedMaps", "SwitchedLogistic"):
        for ntype, npar in noises:
            for mode in modes:
                for s in range(4):
                    tasks_a.append((fam, ntype, npar, mode, s))

    tasks_b = []
    for exc_mode in ("raw", "debiased", "iv"):
        for sigma in (0.0, 0.005, 0.015, 0.03, 0.05, 0.08):
            for s in range(5):
                tasks_b.append((exc_mode, sigma, s))

    print(f"[V8-4] Running {len(tasks_a)} Part-A + {len(tasks_b)} Part-B episodes...")
    with mp.get_context("fork").Pool(14) as pool:
        rows_a = pool.map(_worker_a, tasks_a)
        rows_b = pool.map(_worker_b, tasks_b)

    dfa = pd.DataFrame(rows_a)
    dfb = pd.DataFrame(rows_b)
    dfa.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_4_noise_fifo.csv", index=False)
    dfb.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_4_exc_modes.csv", index=False)

    for fam in ("SwitchedMaps", "SwitchedLogistic"):
        sub = dfa[dfa.fam == fam]
        piv = sub.groupby(["noise", "mode"]).agg(
            J=("J_emp", "mean"), cov=("cov", "mean"),
            e=("e_active", "mean"), purity=("lock_purity", "mean"),
        ).reset_index()
        print(f"\n=== Part A: {fam} (Fixed vs v7_broken vs FIFO_median vs FIFO_mad) ===")
        print(piv.round(4).to_string(index=False))

    agg_b = dfb.groupby(["exc_mode", "sigma"]).agg(
        tau_exc=("tau_exc", "mean"), cov=("cov", "mean"),
        purity=("lock_purity", "mean"), e_act=("e_active", "mean"),
        J_emp=("J_emp", "mean"),
    ).reset_index()
    print("\n=== Part B: Noise-Robust Excitation (raw vs debiased vs IV) ===")
    print(agg_b.round(4).to_string(index=False))
    print(f"\n[V8-4] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
