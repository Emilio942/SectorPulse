"""
Experiment OT-3: End-to-End Causal Two-Tier OT + Residual Re-Lo Controller on GPU.

Tests TwoTierOTReLoController across 3 realistic streaming scenarios (5 seeds each,
strictly causal burn-in reference buffers, zero future leakage):
  - Scenario A (OOD Support-Shift Stream):
      K=3 known regimes (Logistic 3.9, Sine, Tent in [0,1]) interleaved with an
      out-of-support OOD chaotic regime in [1.35, 2.35] (~40% of steps).
      Measures OOD Tier-1 Rejection Rate, Specialist Query Savings (%),
      In-Domain Coverage, Lock Purity, e_active, J_emp, and runtime.
  - Scenario B (In-Support Cross-Family Stream — SwitchedMaps):
      Logistic 3.9 / Sine / Tent all sharing [0,1]^3 support.
      Verifies Tier-2 causal C_drift cleanly catches Tier-1 Cross-Family FNs so
      the Two-Tier system preserves accuracy & purity while still filtering queries!
  - Scenario C (Bifurcation Drift Stream — DriftingLogistic across r_infty ~ 3.57):
      Known specialists at r in {3.55, 3.72, 3.92}; stream sweeps r in [3.50, 3.95].
      Compares Tier-2-only vs Two-Tier Euclidean / Fisher / Output-Pullback.

Output: relo_lab/ot_3_two_tier.csv
"""
import time
import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v7 import DriftingLogistic
from core_v8 import SwitchedMaps
from ot_gate import TwoTierOTReLoController


def gen_ood_interleaved_stream(T=3500, mean_dwell=140.0, ood_prob=0.40, seed=0):
    """
    Interleave SwitchedMaps (regimes 0, 1, 2 in [0, 1]) with an out-of-support
    OOD chaotic logistic attractor shifted to [1.35, 2.35] (regime label = -1).
    """
    rng = np.random.default_rng(seed)
    funcs = SwitchedMaps.FUNCS
    y = np.empty(T, dtype=float)
    reg = np.empty(T, dtype=int)
    x = 0.4123
    is_ood = False
    k = int(rng.integers(3))
    n_left = int(rng.geometric(1.0 / mean_dwell))
    for t in range(T):
        if is_ood:
            x = np.clip(3.88 * x * (1.0 - x), 1e-6, 1.0 - 1e-6)
            y[t] = 1.35 + x
            reg[t] = -1
        else:
            x = funcs[k](x)
            y[t] = x
            reg[t] = k
        n_left -= 1
        if n_left <= 0:
            if rng.random() < ood_prob:
                is_ood = True
            else:
                is_ood = False
                k = int(rng.integers(3))
            n_left = int(rng.geometric(1.0 / mean_dwell))
    return y, reg


def run_exp_ot_3():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXP OT-3] Running on device: {device}")

    modes = [
        ("none", "none", "sw1", "tri_knn", False),
        ("euc_Kres_raw", "euclidean", "sw1", "res", False),
        ("euclidean_sw1", "euclidean", "sw1", "tri_knn", True),
        ("euclidean_w1_upper", "euclidean", "w1_upper", "tri_knn", True),
        ("fisher", "fisher", "sw1", "tri_knn", True),
        ("output", "output", "sw1", "tri_knn", True),
    ]

    seeds = [0, 1, 2, 3, 4]
    rows = []

    # ------------------------------------------------------------------
    # Scenario A: OOD Support-Shift Stream (SwitchedMaps + OOD in [1.35, 2.35])
    # ------------------------------------------------------------------
    priors_maps = [SwitchedMaps.prior_fn(k) for k in range(3)]
    for s in seeds:
        y_burn, _ = SwitchedMaps(mean_dwell=140.0, seed=100 + s).run(600)
        y_st, reg_st = gen_ood_interleaved_stream(T=3200, mean_dwell=140.0, ood_prob=0.40, seed=200 + s)
        for m_lbl, ot_mode, w_type, k_type, self_cal in modes:
            ts = time.time()
            ctrl = TwoTierOTReLoController(
                K=3, priors=priors_maps, m=3, tau=1,
                eps_stop=0.06, eta_drift=0.14, eta_gate=0.18,
                ot_mode=ot_mode, ot_win=32, ot_stride=4,
                ot_eps_cert=0.22, ot_k_type=k_type, ot_w_type=w_type,
                ot_self_cal=self_cal,
                ot_n_proj=64, ot_ref_n=400, device=device,
            )
            res = ctrl.run(y_st, reg=reg_st, burn_in_y=y_burn)
            dt = time.time() - ts
            rows.append(dict(
                scenario="A_ood_support_shift",
                seed=s,
                mode_label=m_lbl,
                ot_mode=ot_mode,
                ot_w_type=w_type,
                ot_k_type=k_type,
                ot_self_cal=int(self_cal),
                coverage=res["coverage"],
                in_domain_coverage=res["in_domain_coverage"],
                ood_t1_reject_rate=res["ood_t1_reject_rate"],
                ood_false_lock_rate=res["ood_false_lock_rate"],
                lock_purity=res["lock_purity"],
                e_active=res["e_active"],
                e_full=res["e_full"],
                J_emp=res["J_emp"],
                J_full=res["J_full"],
                t1_reject_frac=res["t1_reject_frac"],
                t1_query_savings=res["t1_query_savings"],
                t2_drift_aborts=res["t2_drift_aborts"],
                runtime_s=dt,
            ))

    # ------------------------------------------------------------------
    # Scenario B: In-Support Cross-Family Stream (SwitchedMaps, all in [0,1])
    # ------------------------------------------------------------------
    for s in seeds:
        y_burn, _ = SwitchedMaps(mean_dwell=140.0, seed=300 + s).run(600)
        y_st, reg_st = SwitchedMaps(mean_dwell=140.0, seed=400 + s).run(3200)
        for m_lbl, ot_mode, w_type, k_type, self_cal in modes:
            if m_lbl == "euc_Kres_raw":
                continue
            ts = time.time()
            ctrl = TwoTierOTReLoController(
                K=3, priors=priors_maps, m=3, tau=1,
                eps_stop=0.06, eta_drift=0.14, eta_gate=0.18,
                ot_mode=ot_mode, ot_win=32, ot_stride=4,
                ot_eps_cert=0.22, ot_k_type=k_type, ot_w_type=w_type,
                ot_self_cal=self_cal,
                ot_n_proj=64, ot_ref_n=400, device=device,
            )
            res = ctrl.run(y_st, reg=reg_st, burn_in_y=y_burn)
            dt = time.time() - ts
            rows.append(dict(
                scenario="B_cross_family_insupport",
                seed=s,
                mode_label=m_lbl,
                ot_mode=ot_mode,
                ot_w_type=w_type,
                ot_k_type=k_type,
                ot_self_cal=int(self_cal),
                coverage=res["coverage"],
                in_domain_coverage=res["in_domain_coverage"],
                ood_t1_reject_rate=res["ood_t1_reject_rate"],
                ood_false_lock_rate=res["ood_false_lock_rate"],
                lock_purity=res["lock_purity"],
                e_active=res["e_active"],
                e_full=res["e_full"],
                J_emp=res["J_emp"],
                J_full=res["J_full"],
                t1_reject_frac=res["t1_reject_frac"],
                t1_query_savings=res["t1_query_savings"],
                t2_drift_aborts=res["t2_drift_aborts"],
                runtime_s=dt,
            ))

    # ------------------------------------------------------------------
    # Scenario C: Bifurcation Drift Stream (DriftingLogistic across r_infty ~ 3.57)
    # ------------------------------------------------------------------
    priors_log = [3.55, 3.72, 3.92]
    for s in seeds:
        y_burn, _ = DriftingLogistic(r_lo=3.50, r_hi=3.95, drift=4e-4, seed=500 + s).run(600)
        y_st, reg_st = DriftingLogistic(r_lo=3.50, r_hi=3.95, drift=4e-4, seed=600 + s).run(3200)
        for m_lbl, ot_mode, w_type, k_type, self_cal in modes:
            if m_lbl == "euc_Kres_raw":
                continue
            ts = time.time()
            ctrl = TwoTierOTReLoController(
                K=3, priors=priors_log, m=3, tau=1,
                eps_stop=0.04, eta_drift=0.10, eta_gate=0.12,
                ot_mode=ot_mode, ot_win=32, ot_stride=4,
                ot_eps_cert=0.10, ot_k_type=k_type, ot_w_type=w_type,
                ot_self_cal=self_cal,
                ot_n_proj=64, ot_ref_n=400, device=device,
            )
            res = ctrl.run(y_st, reg=reg_st, burn_in_y=y_burn)
            dt = time.time() - ts
            rows.append(dict(
                scenario="C_bifurcation_drift",
                seed=s,
                mode_label=m_lbl,
                ot_mode=ot_mode,
                ot_w_type=w_type,
                ot_k_type=k_type,
                ot_self_cal=int(self_cal),
                coverage=res["coverage"],
                in_domain_coverage=res["in_domain_coverage"],
                ood_t1_reject_rate=res["ood_t1_reject_rate"],
                ood_false_lock_rate=res["ood_false_lock_rate"],
                lock_purity=res["lock_purity"],
                e_active=res["e_active"],
                e_full=res["e_full"],
                J_emp=res["J_emp"],
                J_full=res["J_full"],
                t1_reject_frac=res["t1_reject_frac"],
                t1_query_savings=res["t1_query_savings"],
                t2_drift_aborts=res["t2_drift_aborts"],
                runtime_s=dt,
            ))

    df = pd.DataFrame(rows)
    out_path = "/home/emilio/Documents/ai/SectorPulse/relo_lab/ot_3_two_tier.csv"
    df.to_csv(out_path, index=False)

    print("\n=== EXP OT-3 SUMMARY (Mean over 5 Seeds) ===")
    grp = df.groupby(["scenario", "mode_label"], sort=False)[
        ["in_domain_coverage", "ood_t1_reject_rate", "ood_false_lock_rate",
         "lock_purity", "e_active", "J_emp", "t1_query_savings", "t2_drift_aborts", "runtime_s"]
    ].mean()
    print(grp.to_string())
    print(f"\nSaved {len(df)} rows to {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    run_exp_ot_3()
