"""
Experiment V8-1: Exact Causal Renewal Law (GPU Monte Carlo on RTX 3060) +
True Causal Collapse Verification on High-Contrast SwitchedMaps & Properly
Thresholded Chaotic SwitchedLogistic (adapt_in_lock=False).

Tests:
  1. Exact causal renewal equations with false-abort hazard q_fa and switch
     detection delay d_det against 2^23 GPU Monte Carlo renewal trajectories/cell.
  2. Empirical causal ReLoControllerV8 (adapt_in_lock=False) on SwitchedMaps
     (high contrast, switches detected!) and SwitchedLogistic (eta_drift=0.015 < kappa)
     across mu in [4..1200], comparing measured coverage & lock_purity against
     the exact causal renewal law vs v7's blind eta_drift=0.06 artifact.
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedMaps, SwitchedLogistic, ReLoControllerV8,
    J_empirical, J_full, causal_renewal_exact,
)

# ---------------------------------------------------------------------------
# Part A: GPU Monte Carlo verification of exact causal renewal law
# ---------------------------------------------------------------------------

def run_gpu_renewal_verification():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Part A] GPU Causal Renewal Monte Carlo on {dev} "
          f"({torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'})")
    N = 2**22  # 4.19M renewal cycles per grid cell
    tau_exc = 8.0
    rows = []
    for rho in (0.5, 0.8, 1.0, 1.5, 2.5, 5.0, 15.0, 50.0):
        tau_reg = rho * tau_exc
        p = min(1.0, 1.0 / tau_reg)
        for q_fa in (0.0, 0.005, 0.02):
            for d_det in (0.0, 1.0, 3.0):
                # Sample geometric switch dwell D_sw ~ Geom(p) on {1,2,...}
                u = torch.rand(N, device=dev).clamp(min=1e-12, max=1.0 - 1e-7)
                D_sw = torch.floor(torch.log(u) / np.log(1.0 - p)) + 1.0
                # Does COLLECT succeed? D_sw > tau_exc
                locked_mask = D_sw > tau_exc
                collect_t = torch.minimum(D_sw, torch.tensor(tau_exc, device=dev))
                # Memoryless remaining switch dwell after lock: Geom(p)
                u2 = torch.rand(N, device=dev).clamp(min=1e-12, max=1.0 - 1e-7)
                D_rem = torch.floor(torch.log(u2) / np.log(1.0 - p)) + 1.0
                if q_fa > 0.0:
                    u3 = torch.rand(N, device=dev).clamp(min=1e-12, max=1.0 - 1e-7)
                    D_fa = torch.floor(torch.log(u3) / np.log(1.0 - q_fa)) + 1.0
                    # Pure locked time = min(D_rem, D_fa); switch caused reload iff D_rem <= D_fa
                    #Wait: discrete geometric simultaneous tie probability p*q_fa counts as switch!
                    pure_lock = torch.minimum(D_rem, D_fa)
                    is_sw = (D_rem <= D_fa).float()
                else:
                    pure_lock = D_rem
                    is_sw = torch.ones(N, device=dev)
                # Detection delay (geometric with mean d_det if d_det > 0)
                if d_det > 0.0:
                    # Wait: exact analytic formula holds for ANY non-negative delay distribution with mean d_det!
                    # Test with geometric delay on {0,1,2,...} with mean d_det: p_d = 1/(1+d_det)
                    p_d = 1.0 / (1.0 + d_det)
                    u4 = torch.rand(N, device=dev).clamp(min=1e-12, max=1.0 - 1e-7)
                    D_det = torch.floor(torch.log(u4) / np.log(1.0 - p_d))
                    mislock = is_sw * D_det
                else:
                    mislock = torch.zeros(N, device=dev)

                lf = locked_mask.float()
                pure_c = lf * pure_lock
                mis_c = lf * mislock
                tot_c = collect_t + pure_c + mis_c

                mc_cov_tot = ((pure_c.sum() + mis_c.sum()) / tot_c.sum()).item()
                mc_cov_pure = (pure_c.sum() / tot_c.sum()).item()
                mc_mis_share = (mis_c.sum() / (pure_c.sum() + mis_c.sum()).clamp(min=1e-9)).item()

                th_tot, th_pure, th_mis = causal_renewal_exact(tau_reg, tau_exc, q_fa, d_det)
                rows.append(dict(
                    rho=rho, tau_reg=tau_reg, tau_exc=tau_exc, q_fa=q_fa, d_det=d_det,
                    mc_cov_tot=mc_cov_tot, th_cov_tot=th_tot, err_tot=abs(mc_cov_tot - th_tot),
                    mc_cov_pure=mc_cov_pure, th_cov_pure=th_pure, err_pure=abs(mc_cov_pure - th_pure),
                    mc_mis_share=mc_mis_share, th_mis_share=th_mis, err_mis=abs(mc_mis_share - th_mis),
                ))
                del u, D_sw, u2, D_rem, pure_lock, is_sw, mislock, pure_c, mis_c, tot_c
    if dev == "cuda":
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_1_renewal_gpu.csv", index=False)
    print(f"  Max |MC - analytic| across {len(df)} cells: "
          f"cov_tot={df.err_tot.max():.5f}, cov_pure={df.err_pure.max():.5f}, mis_share={df.err_mis.max():.5f}")
    return df


# ---------------------------------------------------------------------------
# Part B: Causal Re-Lo sweep on SwitchedMaps & SwitchedLogistic (eta_drift=0.015 vs 0.06)
# ---------------------------------------------------------------------------

def _sim_worker(args):
    fam, eta_drift, adapt, mu, seed = args
    if fam == "SwitchedMaps":
        gen = SwitchedMaps(mean_dwell=mu, seed=10000 + seed)
        priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
        eps_stop, eta_gate = 0.04, 0.14
    else:
        rs = (3.68, 3.81, 3.96)
        gen = SwitchedLogistic(rs=rs, mean_dwell=mu, seed=11000 + seed)
        priors = rs
        eps_stop = min(0.012, eta_drift * 0.6)
        eta_gate = min(0.05, eta_drift * 2.5)

    y, reg = gen.run(22000)
    y_burn = y[:600]
    y_ev, reg_ev = y[600:], reg[600:]
    ctrl = ReLoControllerV8(
        K=3, priors=priors, m=3, tau=1, degree=2, n_min=6, gamma_exc=1.0,
        eps_stop=eps_stop, eta_drift=eta_drift, eta_gate=eta_gate,
        m_out=8, n_max=5000, standardize="burn_in", persist=True,
        adapt_in_lock=adapt,
    )
    r = ctrl.run(y_ev, reg_ev, burn_in_y=y_burn)
    rho = r["tau_reg"] / r["tau_exc"] if np.isfinite(r["tau_exc"]) and r["tau_exc"] > 0 else np.nan
    # Compute theoretical causal renewal prediction from measured (tau_reg, tau_exc, q_fa, d_det)
    q_fa_est = (r["drift_aborts"] * r["false_abort_rate"]) / max(r["locked"], 1)
    d_det_est = r["mean_detect_delay"] if np.isfinite(r["mean_detect_delay"]) else 0.0
    if np.isfinite(r["tau_exc"]) and np.isfinite(r["tau_reg"]):
        th_tot, th_pure, th_mis = causal_renewal_exact(r["tau_reg"], r["tau_exc"], q_fa_est, d_det_est)
        naive_exp = float(np.exp(-1.0 / max(rho, 1e-6)))
    else:
        th_tot = th_pure = th_mis = naive_exp = np.nan
    return dict(
        fam=fam, eta_drift=eta_drift, adapt=adapt, mu=mu, seed=seed,
        rho=rho, tau_exc=r["tau_exc"], tau_reg=r["tau_reg"],
        coverage=r["coverage"], pure_cov=r["coverage"] * r["lock_purity"],
        lock_purity=r["lock_purity"], e_active=r["e_active"], e_full=r["e_full"],
        J_emp=J_empirical(r["coverage"], r["e_active"]),
        J_full=J_full(r["e_full"]),
        q_fa=q_fa_est, d_det=d_det_est, false_abort_rate=r["false_abort_rate"],
        th_cov_tot=th_tot, th_cov_pure=th_pure, naive_exp=naive_exp,
        lockfails=r["lockfails"], drift_aborts=r["drift_aborts"],
    )


def run_empirical_collapse_check():
    print("\n[Part B] Empirical Causal Renewal & True Collapse Sweep (16-core CPU)...")
    t0 = time.time()
    mus = [4, 6, 8, 12, 18, 26, 40, 60, 90, 150, 300, 600, 1200]
    tasks = []
    # 1. SwitchedMaps (high contrast, pure exclusive adapt_in_lock=False, eta_drift=0.12)
    for mu in mus:
        for s in range(5):
            tasks.append(("SwitchedMaps", 0.12, False, mu, s))
    # 2. SwitchedLogistic properly thresholded (eta_drift=0.015 < kappa_min=0.030, adapt=False)
    for mu in mus:
        for s in range(5):
            tasks.append(("SwitchedLogistic", 0.015, False, mu, s))
    # 3. SwitchedLogistic v7-blind threshold comparison (eta_drift=0.06 > kappa_min, adapt=True)
    for mu in [4, 8, 18, 60, 300]:
        for s in range(4):
            tasks.append(("SwitchedLogistic", 0.06, True, mu, s))

    with mp.get_context("fork").Pool(14) as pool:
        rows = pool.map(_sim_worker, tasks)
    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_1_causal_collapse.csv", index=False)

    for (fam, ed, ad), sub in df.groupby(["fam", "eta_drift", "adapt"]):
        agg = sub.groupby("mu").agg(
            rho=("rho", "mean"), cov=("coverage", "mean"), th_tot=("th_cov_tot", "mean"),
            pure=("pure_cov", "mean"), th_pure=("th_cov_pure", "mean"),
            purity=("lock_purity", "mean"), d_det=("d_det", "mean"),
            e_act=("e_active", "mean"),
        ).reset_index()
        print(f"\n=== {fam} (eta_drift={ed}, adapt_in_lock={ad}) ===")
        print(agg.round(4).to_string(index=False))
    print(f"\n[Part B] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_gpu_renewal_verification()
    run_empirical_collapse_check()
