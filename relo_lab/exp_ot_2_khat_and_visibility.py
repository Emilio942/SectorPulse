"""
Experiment OT-2: Closed-Form K_hat_i Benchmark, Directional K_eff Asymmetry,
Visibility Lemma (m=1 vs m=3), and FN/FP Measurement on:
  (i)  Logistic Period-Doubling Bifurcation Boundary (r_infty ~ 3.56995)
  (ii) Cross-Family sine <-> tent Pair

Outputs:
  - relo_lab/ot_2_pairs_khat.csv
  - relo_lab/ot_2_fn_fp.csv
"""
import time
import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import PolySpecialist, prior_dataset
from ot_gate import PolyRidgeGeometry, GPUWasserstein, kr_certificate_accept


def f_log(r):
    return lambda x, r=r: np.clip(r * x * (1.0 - x), 1e-6, 1.0 - 1e-6)


def f_sine(x):
    return np.clip(np.sin(np.pi * x), 1e-6, 1.0 - 1e-6)


def f_sine_freq3(x):
    return np.clip(np.sin(0.97 * np.pi * x), 1e-6, 1.0 - 1e-6)


def f_sine_amp3(x):
    return np.clip(0.97 * np.sin(np.pi * x), 1e-6, 1.0 - 1e-6)


def f_tent(x):
    return np.clip(np.minimum(1.8 * x, 1.8 * (1.0 - x)), 1e-6, 1.0 - 1e-6)


def f_log4(x):
    return np.clip(4.0 * x * (1.0 - x), 1e-6, 1.0 - 1e-6)


def f_inv_log4(x):
    return np.clip(1.0 - 4.0 * x * (1.0 - x), 1e-6, 1.0 - 1e-6)


def run_exp_ot_2():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXP OT-2] Running on device: {device}")

    # =========================================================================
    # PART A: Held-Out Pairs, Closed-Form K_hat_i, Directional Asymmetry & Metrics
    # =========================================================================
    pairs = [
        ("log3.9->log3.68", "same_family", f_log(3.9), f_log(3.68), 3),
        ("log3.68->log3.9", "same_family", f_log(3.68), f_log(3.9), 3),
        ("sine->sin(0.97pi)", "same_family", f_sine, f_sine_freq3, 3),
        ("sine->0.97*sine", "same_family", f_sine, f_sine_amp3, 3),
        ("sine->tent", "cross_family", f_sine, f_tent, 3),
        ("tent->sine", "cross_family", f_tent, f_sine, 3),
        ("log4->inv_log4_m1", "invisible_m1", f_log4, f_inv_log4, 1),
        ("log4->inv_log4_m3", "lifted_m3", f_log4, f_inv_log4, 3),
    ]

    pair_rows = []
    for pname, family, fn_ref, fn_new, m_dim in pairs:
        X_all, y_all = prior_dataset(fn_ref, m=m_dim, tau=1, n=2600, x0=0.4123)
        X_tr, y_tr = X_all[:1500], y_all[:1500]
        X_ref, y_ref = X_all[1500:2300], y_all[1500:2300]

        X_new_all, y_new_all = prior_dataset(fn_new, m=m_dim, tau=1, n=2600, x0=0.3179)
        X_new, y_new = X_new_all[600:1400], y_new_all[600:1400]

        sp = PolySpecialist(m=m_dim, degree=2, prior_data=(X_tr, y_tr), prior_weight=40.0)
        geom = PolyRidgeGeometry(sp, X_ref, y_ref, fisher_reg=1e-4, normalized_err=False)

        f_new = geom.eval_f(X_new)
        e_new_abs = np.abs(f_new - y_new)
        e_new_rel = e_new_abs / (np.abs(y_new) + 0.1)

        E_ref_abs = float(np.mean(geom.e_ref_abs))
        E_new_abs = float(np.mean(e_new_abs))
        dE_abs = E_new_abs - E_ref_abs

        E_ref_rel = float(np.mean(geom.e_ref_rel))
        E_new_rel = float(np.mean(e_new_rel))
        dE_rel = E_new_rel - E_ref_rel

        ot_m = GPUWasserstein(m=m_dim, n_proj=128, seed=13, device=device)

        for metric in ["euclidean", "fisher", "output"]:
            kh = geom.estimate_K_hat(metric=metric, quantile=0.95, seed=31)
            if metric == "euclidean":
                Zr, Zn = X_ref, X_new
                ot_ex = ot_m.exact_empirical_ot(Zr, Zn, p=1, max_n=400, seed=5)
                sw = ot_m.sliced_w(Zr, Zn)
                w1_ex, sw1, w1_up = ot_ex["w1"], sw["sw1"], sw["w1_upper"]
            elif metric == "fisher":
                Zr, Zn = geom.transform_fisher(X_ref), geom.transform_fisher(X_new)
                ot_ex = ot_m.exact_empirical_ot(Zr, Zn, p=1, max_n=400, seed=5)
                sw = ot_m.sliced_w(Zr, Zn)
                w1_ex, sw1, w1_up = ot_ex["w1"], sw["sw1"], sw["w1_upper"]
            else:
                ur, un = geom.transform_output(X_ref), geom.transform_output(X_new)
                w1_1d, _ = ot_m.w1_1d(ur, un)
                w1_ex, sw1, w1_up = w1_1d, w1_1d, w1_1d

            k_eff_abs = abs(dE_abs) / max(w1_ex, 1e-9)
            k_eff_rel = abs(dE_rel) / max(w1_ex, 1e-9)
            k_eff_rel_sw1 = abs(dE_rel) / max(sw1, 1e-9)
            acc_tri_15, _, cert_tri = kr_certificate_accept(w1_ex, 0.15, E_ref_abs, kh["K_tri_knn"])
            acc_res_15, _, cert_res = kr_certificate_accept(w1_ex, 0.15, E_ref_abs, kh["K_res_knn"])
            acc_tri_25, _, _ = kr_certificate_accept(w1_ex, 0.25, E_ref_abs, kh["K_tri_knn"])
            acc_res_25, _, _ = kr_certificate_accept(w1_ex, 0.25, E_ref_abs, kh["K_res_knn"])

            pair_rows.append(dict(
                pair=pname,
                family=family,
                m=m_dim,
                metric=metric,
                E_ref_abs=E_ref_abs,
                E_new_abs=E_new_abs,
                dE_abs=dE_abs,
                E_ref_rel=E_ref_rel,
                E_new_rel=E_new_rel,
                dE_rel=dE_rel,
                w1_exact=w1_ex,
                sw1_gpu=sw1,
                w1_upper=w1_up,
                K_eff_abs=k_eff_abs,
                K_eff_rel=k_eff_rel,
                K_eff_rel_sw1=k_eff_rel_sw1,
                L_f_box=kh["L_f_box"],
                L_f_spectral=kh["L_f_spectral"],
                L_y_knn=kh["L_y_knn"],
                K_tri_consec=kh["K_tri_consec"],
                K_tri_knn=kh["K_tri_knn"],
                K_res_knn=kh["K_res_knn"],
                cert_E_tri=cert_tri,
                cert_E_res=cert_res,
                accept_tri_eps15=int(acc_tri_15),
                accept_res_eps15=int(acc_res_15),
                accept_tri_eps25=int(acc_tri_25),
                accept_res_eps25=int(acc_res_25),
            ))

    df_pairs = pd.DataFrame(pair_rows)
    out_pairs = "/home/emilio/Documents/ai/SectorPulse/relo_lab/ot_2_pairs_khat.csv"
    df_pairs.to_csv(out_pairs, index=False)

    print("\n=== PART A: HELD-OUT PAIRS (Euclidean W1, Closed-Form K_hat, Directional Asymmetry) ===")
    euc_p = df_pairs[df_pairs["metric"] == "euclidean"]
    cols_show = ["pair", "m", "E_ref_abs", "dE_abs", "w1_exact", "sw1_gpu", "w1_upper", "K_eff_abs", "L_f_box", "K_tri_knn", "K_res_knn"]
    print(euc_p[cols_show].to_string(index=False))

    print("\n=== PART A2: METRIC COMPARISON (Euclidean vs Fisher vs Output-Pullback) ===")
    cols_m = ["pair", "metric", "w1_exact", "K_eff_abs", "K_tri_knn", "K_res_knn", "accept_res_eps15"]
    print(df_pairs[df_pairs["pair"].isin(["log3.9->log3.68", "sine->tent", "tent->sine", "log4->inv_log4_m1"])][cols_m].to_string(index=False))

    # =========================================================================
    # PART B: FN / FP Measurement
    #   (i)  Logistic Period-Doubling Bifurcation Boundary (r_infty ~ 3.56995)
    #   (ii) Cross-Family sine <-> tent
    # =========================================================================
    fnfp_rows = []
    ot3 = GPUWasserstein(m=3, n_proj=128, seed=19, device=device)

    # ---- B(i): Logistic Period-Doubling Bifurcation Sweep ----
    # Train on chaotic r_ref=3.68 (and also pre-chaos r_ref=3.55 -> period-4!)
    # Note: for Logistic map, degree-2 Poly-Ridge is EXACT for a single r,
    # so |f_{r_ref}(x) - g_{r_test}(x)| = |r_ref - r_test| * x(1-x) <= 0.25 * |r_ref - r_test|!
    # Adding small observation noise sigma=0.005 makes reference residuals non-degenerate.
    rng = np.random.default_rng(77)

    def gen_noisy_log_windows(r_val, n_win=40, W=64, sigma=0.005, x0=0.4123, seed_offset=0):
        r_rng = np.random.default_rng(1000 + seed_offset)
        # Generate long trajectory with tiny process jitter to avoid identical period-4 repeats
        T_tot = 600 + n_win * (W + 10)
        xs = np.empty(T_tot)
        x = x0
        for t in range(T_tot):
            xs[t] = x
            x = np.clip(r_val * x * (1.0 - x) + r_rng.normal(0.0, 1e-4), 1e-6, 1.0 - 1e-6)
        ys_obs = xs + r_rng.normal(0.0, sigma, size=T_tot)
        X_emb = np.column_stack([ys_obs[2:-1], ys_obs[1:-2], ys_obs[:-3]])
        y_nxt = ys_obs[3:]
        wins = []
        for w_i in range(n_win):
            s = 500 + w_i * (W + 5)
            wins.append((X_emb[s: s + W], y_nxt[s: s + W]))
        return wins

    bif_configs = [
        ("bifurcation_pre_to_chaos_r3.55", 3.55, [3.46, 3.50, 3.53, 3.55, 3.56, 3.57, 3.58, 3.60, 3.64, 3.68, 3.75], 0.025),
        ("bifurcation_chaos_r3.68", 3.68, [3.50, 3.54, 3.56, 3.58, 3.62, 3.66, 3.68, 3.72, 3.78, 3.85, 3.92], 0.025),
    ]

    for bname, r_ref, r_grid, eps_comp in bif_configs:
        wins_ref = gen_noisy_log_windows(r_ref, n_win=35, W=64, sigma=0.005, seed_offset=1)
        X_tr = np.vstack([w[0] for w in wins_ref[:22]])
        y_tr = np.concatenate([w[1] for w in wins_ref[:22]])
        X_ref = np.vstack([w[0] for w in wins_ref[22:]])
        y_ref = np.concatenate([w[1] for w in wins_ref[22:]])

        sp = PolySpecialist(m=3, degree=2, prior_data=(X_tr, y_tr), prior_weight=40.0)
        geom = PolyRidgeGeometry(sp, X_ref, y_ref, fisher_reg=1e-4, normalized_err=False)

        ref_cache = {}
        for met in ["euclidean", "fisher", "output"]:
            kh = geom.estimate_K_hat(metric=met, quantile=0.95, seed=41)
            rc = X_ref if met == "euclidean" else (geom.transform_fisher(X_ref) if met == "fisher" else geom.transform_output(X_ref))
            ref_cache[met] = (rc, kh)

        for W_len in [32, 64, 128]:
            for idx_r, r_test in enumerate(r_grid):
                test_wins = gen_noisy_log_windows(r_test, n_win=30, W=W_len, sigma=0.005, x0=0.3179, seed_offset=50 + idx_r * 7 + W_len)
                # Ground-truth competence on each window
                true_errs = [float(np.mean(np.abs(geom.eval_f(Xw) - yw))) for Xw, yw in test_wins]
                is_incomp = np.array([e > eps_comp for e in true_errs], dtype=bool)
                mean_true_e = float(np.mean(true_errs))

                # Tier-2 residual gate (uses causal window mean error vs eps_comp)
                t2_reject = np.array([e > eps_comp for e in true_errs], dtype=bool)

                for met in ["euclidean", "fisher", "output"]:
                    rc, kh = ref_cache[met]
                    w_vals = []
                    for Xw, _ in test_wins:
                        if met == "output":
                            wv, _ = ot3.w1_1d(geom.transform_output(Xw), rc)
                        elif met == "fisher":
                            wv = ot3.sliced_w(geom.transform_fisher(Xw), rc)["sw1"]
                        else:
                            wv = ot3.sliced_w(Xw, rc)["sw1"]
                        w_vals.append(wv)
                    w_vals = np.asarray(w_vals)

                    for k_label, k_val in [("K_res_knn", kh["K_res_knn"]), ("K_tri_knn", kh["K_tri_knn"])]:
                        acc_arr = np.array([kr_certificate_accept(wv, eps_comp, geom.E_ref, k_val)[0] for wv in w_vals], dtype=bool)
                        # Convention from OT_GATE_PLAN.md:
                        #   Positive event = Incompetent / Drift (e > eps_comp)
                        #   FN = Tier-1 ACCEPTS an incompetent window (dangerous: lets bad specialist through!)
                        #   FP = Tier-1 REJECTS a competent window (wasteful: blocks valid specialist!)
                        n_pos = int(np.sum(is_incomp))
                        n_neg = int(np.sum(~is_incomp))
                        fn_rate = float(np.sum(acc_arr & is_incomp) / n_pos) if n_pos > 0 else np.nan
                        fp_rate = float(np.sum((~acc_arr) & (~is_incomp)) / n_neg) if n_neg > 0 else np.nan
                        t1_accept_rate = float(np.mean(acc_arr))
                        fnfp_rows.append(dict(
                            benchmark=bname,
                            param_x=r_test,
                            W=W_len,
                            eps=eps_comp,
                            metric=met,
                            k_type=k_label,
                            mean_w1=float(np.mean(w_vals)),
                            mean_true_err=mean_true_e,
                            frac_incompetent=float(np.mean(is_incomp)),
                            t1_accept_rate=t1_accept_rate,
                            fn_rate=fn_rate,
                            fp_rate=fp_rate,
                            t2_fn_rate=0.0 if n_pos > 0 else np.nan,
                            t2_fp_rate=0.0 if n_neg > 0 else np.nan,
                        ))

    # ---- B(ii): Cross-Family sine <-> tent FN/FP Threshold Sweep ----
    cf_configs = [
        ("cross_family_sine_vs_tent", f_sine, f_tent),
        ("cross_family_tent_vs_sine", f_tent, f_sine),
    ]
    for cname, fn_own, fn_other in cf_configs:
        X_all, y_all = prior_dataset(fn_own, m=3, tau=1, n=3200, x0=0.4123)
        X_tr, y_tr = X_all[:1500], y_all[:1500]
        X_ref, y_ref = X_all[1500:2100], y_all[1500:2100]
        # Independent held-out own windows (for FP) and other-family windows (for FN)
        X_own_te, y_own_te = prior_dataset(fn_own, m=3, tau=1, n=4000, x0=0.2718)
        X_oth_te, y_oth_te = prior_dataset(fn_other, m=3, tau=1, n=4000, x0=0.3141)

        W_len = 64
        n_win = 40
        own_wins = [(X_own_te[500 + i * 70: 500 + i * 70 + W_len], y_own_te[500 + i * 70: 500 + i * 70 + W_len]) for i in range(n_win)]
        oth_wins = [(X_oth_te[500 + i * 70: 500 + i * 70 + W_len], y_oth_te[500 + i * 70: 500 + i * 70 + W_len]) for i in range(n_win)]

        sp = PolySpecialist(m=3, degree=2, prior_data=(X_tr, y_tr), prior_weight=40.0)
        geom = PolyRidgeGeometry(sp, X_ref, y_ref, fisher_reg=1e-4, normalized_err=False)

        own_errs = np.array([float(np.mean(np.abs(geom.eval_f(Xw) - yw))) for Xw, yw in own_wins])
        oth_errs = np.array([float(np.mean(np.abs(geom.eval_f(Xw) - yw))) for Xw, yw in oth_wins])

        for met in ["euclidean", "fisher", "output"]:
            kh = geom.estimate_K_hat(metric=met, quantile=0.95, seed=53)
            rc = X_ref if met == "euclidean" else (geom.transform_fisher(X_ref) if met == "fisher" else geom.transform_output(X_ref))

            def compute_ws(wins):
                out = []
                for Xw, _ in wins:
                    if met == "output":
                        wv, _ = ot3.w1_1d(geom.transform_output(Xw), rc)
                    elif met == "fisher":
                        wv = ot3.sliced_w(geom.transform_fisher(Xw), rc)["sw1"]
                    else:
                        wv = ot3.sliced_w(Xw, rc)["sw1"]
                    out.append(wv)
                return np.asarray(out)

            w_own = compute_ws(own_wins)
            w_oth = compute_ws(oth_wins)

            for k_label, k_val in [("K_res_knn", kh["K_res_knn"]), ("K_tri_knn", kh["K_tri_knn"])]:
                for eps_val in [0.06, 0.10, 0.15, 0.22, 0.30, 0.45, 0.65]:
                    acc_own = np.array([kr_certificate_accept(wv, eps_val, geom.E_ref, k_val)[0] for wv in w_own])
                    acc_oth = np.array([kr_certificate_accept(wv, eps_val, geom.E_ref, k_val)[0] for wv in w_oth])
                    # Tier-2 residual gate on the exact same eps_val
                    t2_acc_own = own_errs <= eps_val
                    t2_acc_oth = oth_errs <= eps_val
                    fnfp_rows.append(dict(
                        benchmark=cname,
                        param_x=eps_val,
                        W=W_len,
                        eps=eps_val,
                        metric=met,
                        k_type=k_label,
                        mean_w1=float(np.mean(w_oth)),
                        mean_true_err=float(np.mean(oth_errs)),
                        frac_incompetent=float(np.mean(oth_errs > eps_val)),
                        t1_accept_rate=float(np.mean(acc_oth)),
                        fn_rate=float(np.mean(acc_oth)),       # accepts cross-family!
                        fp_rate=float(np.mean(~acc_own)),      # rejects own family!
                        t2_fn_rate=float(np.mean(t2_acc_oth)),
                        t2_fp_rate=float(np.mean(~t2_acc_own)),
                    ))

    df_fnfp = pd.DataFrame(fnfp_rows)
    out_fnfp = "/home/emilio/Documents/ai/SectorPulse/relo_lab/ot_2_fn_fp.csv"
    df_fnfp.to_csv(out_fnfp, index=False)

    print("\n=== PART B(i): BIFURCATION FN/FP (r_ref=3.68, W=64, K_res_knn) ===")
    b_sub = df_fnfp[(df_fnfp["benchmark"] == "bifurcation_chaos_r3.68") & (df_fnfp["W"] == 64) & (df_fnfp["k_type"] == "K_res_knn") & (df_fnfp["metric"] == "euclidean")]
    print(b_sub[["param_x", "mean_w1", "mean_true_err", "frac_incompetent", "t1_accept_rate", "fn_rate", "fp_rate"]].to_string(index=False))

    print("\n=== PART B(ii): CROSS-FAMILY SINE <-> TENT FN/FP (W=64, K_res_knn) ===")
    c_sub = df_fnfp[(df_fnfp["benchmark"].str.startswith("cross_family")) & (df_fnfp["k_type"] == "K_res_knn") & (df_fnfp["eps"].isin([0.10, 0.22, 0.45]))]
    print(c_sub[["benchmark", "metric", "eps", "mean_w1", "fn_rate", "fp_rate", "t2_fn_rate", "t2_fp_rate"]].to_string(index=False))
    print(f"\nSaved {len(df_pairs)} pair rows + {len(df_fnfp)} FN/FP rows in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    run_exp_ot_2()
