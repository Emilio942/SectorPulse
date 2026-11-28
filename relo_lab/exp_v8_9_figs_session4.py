"""
Generate publication-grade summary figures for Session IV (Cycles 6027-6035):
  1. figs_session4_sweetspot.png  (4-panel: causal renewal, TrueContrast sweet-spot Delta(rho),
                                   GPU O(rho^-1) vs O(rho^-1/2) theorem, dwell-law universality)
  2. figs_session4_mechanisms.png (4-panel: FIFO vs v7 broken pop(0), noise-robust excitation,
                                   pure vs contaminated landscape, Takens (m*, tau*) trade-off)
  3. figs_session4_frontier.png   (4-panel: end-to-end causal multi-step h, per-specialist vs global
                                   eta_drift, prior-free discovery, causal Delta-mutation GA attractor)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "/home/emilio/Documents/ai/SectorPulse/relo_lab"
plt.rcParams.update({
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
})


def make_fig_sweetspot():
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    # --- Panel A: Exact Causal Renewal Law & False-Abort Ceiling ---
    ax = axes[0, 0]
    df1 = pd.read_csv(f"{LAB}/v8_1_causal_collapse.csv")
    s_log = df1[(df1.fam == "SwitchedLogistic") & (df1.eta_drift == 0.015)].groupby("mu").mean(numeric_only=True).reset_index()
    s_v7 = df1[(df1.fam == "SwitchedLogistic") & (df1.eta_drift == 0.06)].groupby("mu").mean(numeric_only=True).reset_index()
    s_map = df1[(df1.fam == "SwitchedMaps")].groupby("mu").mean(numeric_only=True).reset_index()

    ax.semilogx(s_log["rho"], s_log["coverage"], "o-", color="#1f77b4", lw=2, label="Logistic (ed=0.015, causal cov)")
    ax.semilogx(s_log["rho"], s_log["th_cov_tot"], "--", color="#1f77b4", alpha=0.8, label="Exact causal renewal theory")
    ax.semilogx(s_map["rho"], s_map["coverage"], "s-", color="#d62728", lw=2, label="SwitchedMaps (ed=0.12, false-abort ceiling)")
    ax.semilogx(s_map["rho"], s_map["th_cov_tot"], "--", color="#d62728", alpha=0.8, label="Exact theory (with q_FA > 0)")
    ax.semilogx(s_v7["rho"], s_v7["pure_cov"], "^:", color="#7f7f7f", lw=1.8, label="v7 blind ed=0.06 PURE cov (purity ~0.34-0.50)")
    ax.axvline(1.0, color="black", ls=":", alpha=0.5)
    ax.set_xlabel(r"Resonance $\rho = \tau_{\mathrm{reg}} / \tau_{\mathrm{exc}}$")
    ax.set_ylabel("Coverage / Pure Coverage")
    ax.set_title("A. Causal Renewal Law & False-Abort Ceiling")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7.2, loc="lower right")

    # --- Panel B: THE CAUSAL OPERATIONAL SWEET-SPOT (SwitchedTrueContrast) ---
    ax = axes[0, 1]
    df2b = pd.read_csv(f"{LAB}/v8_2b_true_contrast.csv")
    tc = df2b[df2b.tier == "SwitchedTrueContrast"].groupby("mu").agg(
        rho=("rho", "mean"),
        d_emp=("d_emp_statp", "mean"), d_emp_se=("d_emp_statp", "sem"),
        d_full=("d_full_statp", "mean"), d_full_se=("d_full_statp", "sem"),
        d_rls=("d_full_rls", "mean"), d_rls_se=("d_full_rls", "sem"),
    ).reset_index()
    ax.errorbar(tc["rho"], tc["d_emp"], yerr=1.96 * tc["d_emp_se"], fmt="o-", color="#d62728", lw=2, capsize=3,
                label=r"$\Delta_{\mathrm{emp}}$ vs Prior-Informed Static")
    ax.errorbar(tc["rho"], tc["d_full"], yerr=1.96 * tc["d_full_se"], fmt="s-", color="#2ca02c", lw=2, capsize=3,
                label=r"$\Delta_{\mathrm{full}}$ (100% full-stream) vs Static")
    ax.errorbar(tc["rho"], tc["d_rls"], yerr=1.96 * tc["d_rls_se"], fmt="^--", color="#ff7f0e", lw=1.8, capsize=3,
                label=r"$\Delta_{\mathrm{full}}$ vs Causal Ridge-RLS")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axvline(30.1, color="#d62728", ls=":", alpha=0.55)
    ax.annotate(r"Interior Sweet-Spot $\rho^* \approx 30$" + "\n" + r"$\Delta_{\mathrm{emp}}=+0.117,\ \Delta_{\mathrm{full}}=+0.141$",
                xy=(30.1, 0.141), xytext=(4.5, 0.28),
                arrowprops=dict(arrowstyle="->", color="black", lw=0.9), fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.85))
    ax.set_xscale("log")
    ax.set_xlabel(r"Resonance $\rho$")
    ax.set_ylabel(r"Causal Advantage $\Delta(\rho)$")
    ax.set_title("B. True Causal Interior Sweet-Spot (SwitchedTrueContrast, 99.4% Purity)")
    ax.legend(fontsize=7.3, loc="lower right")

    # --- Panel C: GPU Scaling Law O(rho^-1) vs O(rho^-1/2) ---
    ax = axes[1, 0]
    df8 = pd.read_csv(f"{LAB}/v8_8_gpu_rls_vs_relo.csv")
    ax.loglog(df8["rho"], df8["def_relo"], "o-", color="#d62728", lw=2.2, label=r"Hard-Reset Re-Lo: $\rho^{-0.989}$ [theory: $-1$]")
    ax.loglog(df8["rho"], df8["def_rls"], "s-", color="#ff7f0e", lw=2.0, label=r"Optimal Forgetting RLS: $\rho^{-0.438}$ [theory: $-1/2$]")
    ax.loglog(df8["rho"], df8["def_stat"], "^-", color="#1f77b4", lw=2.0, label=r"Optimal Fixed Static: $\rho^{-0.455}$ [theory: $-1/2$]")
    r_ref = np.array([16.0, 512.0])
    ax.loglog(r_ref, 0.07 * (r_ref / 16.0) ** (-1.0), ":", color="#d62728", alpha=0.6)
    ax.loglog(r_ref, 0.21 * (r_ref / 16.0) ** (-0.5), ":", color="#1f77b4", alpha=0.6)
    ax.set_xlabel(r"Resonance $\rho$")
    ax.set_ylabel(r"Deficit Below Ideal $J_{\mathrm{ideal}} - J$")
    ax.set_title(r"C. GPU Theorem: Hard-Reset $O(\rho^{-1})$ Breaks $O(\rho^{-1/2})$ Wall")
    ax.legend(fontsize=7.6, loc="lower left")

    # --- Panel D: GPU Dwell-Law Universality (Stationary Phase) ---
    ax = axes[1, 1]
    df12 = pd.read_csv(f"{LAB}/v8_12_gpu_dwell_delta.csv")
    styles = {
        "deterministic": ("#1f77b4", "o-"),
        "geometric": ("#d62728", "s-"),
        "bimodal": ("#2ca02c", "^-"),
        "lognormal": ("#9467bd", "d--"),
        "pareto2.0": ("#ff7f0e", "v-"),
    }
    for dist, (col, mk) in styles.items():
        sub = df12[df12.dist == dist].sort_values("rho")
        ax.semilogx(sub["rho"], sub["delta"], mk, color=col, lw=1.8, label=f"{dist} (CV={sub.cv.mean():.2f})")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xlabel(r"Resonance $\rho$")
    ax.set_ylabel(r"Causal Advantage $\Delta(\rho)$")
    ax.set_title("D. GPU Dwell-Distribution Universality (Stationary Phase)")
    ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("SectorPulse / Re-Lo Session IV (I): Exact Causal Renewal & Interior Sweet-Spot Theorem",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = f"{LAB}/figs_session4_sweetspot.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_mechanisms():
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    # --- Panel A: FIFO vs v7 broken pop(0) vs Fixed under Noise ---
    ax = axes[0, 0]
    df4a = pd.read_csv(f"{LAB}/v8_4_noise_fifo.csv")
    sub = df4a[df4a.fam == "SwitchedLogistic"].groupby(["noise", "mode"]).J_emp.mean().unstack()
    order = ["white_0.0", "white_0.02", "white_0.05", "ar1_0.02", "outliers_0.02", "outliers_0.05", "outliers_0.1"]
    order = [o for o in order if o in sub.index]
    sub = sub.loc[order]
    x = np.arange(len(order))
    w = 0.20
    for idx, (m, col, lbl) in enumerate([
        ("fixed", "#7f7f7f", "Fixed"),
        ("v7_broken_pop0", "#d62728", "v7 broken pop(0)"),
        ("fifo_median", "#1f77b4", "v8 FIFO Median"),
        ("fifo_mad", "#2ca02c", "v8 FIFO MAD"),
    ]):
        if m in sub.columns:
            ax.bar(x + (idx - 1.5) * w, sub[m].values, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([o.replace("_", "\n") for o in order], fontsize=7.5)
    ax.set_ylabel(r"Causal $J_{\mathrm{emp}}$")
    ax.set_title("A. Noise Calibration: True FIFO Beats Fixed on ALL Noise Types")
    ax.legend(fontsize=7.4, loc="upper right")

    # --- Panel B: Noise-Robust Excitation (raw vs debiased vs IV) ---
    ax = axes[0, 1]
    df4b = pd.read_csv(f"{LAB}/v8_4_exc_modes.csv")
    for em, col, mk, lbl in [
        ("raw", "#d62728", "o-", r"Raw $\lambda_{\min}(I_n)$ (noise-philic)"),
        ("debiased", "#2ca02c", "s-", r"Debiased $\lambda_{\min}(I_n - n\hat\sigma^2 I)$ (noise-averse!)"),
        ("iv", "#1f77b4", "^-", r"Disjoint-Lag IV $\sigma_{\min}(\sum x_t x_{t-m}^\top)$"),
    ]:
        s = df4b[df4b.exc_mode == em].groupby("sigma").mean(numeric_only=True).reset_index()
        ax.plot(s["sigma"], s["tau_exc"], mk, color=col, lw=2, label=lbl)
    ax.set_xlabel(r"Observation Noise $\sigma$")
    ax.set_ylabel(r"Measured Identification Time $\tau_{\mathrm{exc}}$ (steps)")
    ax.set_title("B. Reversing Cycle 6006: Noise-Averse Debiased & IV Excitation")
    ax.legend(fontsize=7.6)

    # --- Panel C: Pure-Exclusive Landscape (adapt_in_lock=False vs True) ---
    ax = axes[1, 0]
    df5a = pd.read_csv(f"{LAB}/v8_5_pure_landscape.csv")
    for ad, col, lbl in [(False, "#2ca02c", "Pure (adapt=False)"), (True, "#d62728", "Contaminated (adapt=True)")]:
        s = df5a[(df5a.fam == "SwitchedMaps") & (df5a.adapt == ad)].groupby("eta_drift").mean(numeric_only=True).reset_index()
        ax.semilogx(s["eta_drift"], s["J_emp"], "o-", color=col, lw=2, label=f"{lbl}: J_emp")
        ax.semilogx(s["eta_drift"], s["lock_purity"], "s--", color=col, alpha=0.65, label=f"{lbl}: lock_purity")
    ax.set_xlabel(r"Drift Threshold $\eta_{\mathrm{drift}}$")
    ax.set_ylabel(r"$J_{\mathrm{emp}}$ / True Sector Purity")
    ax.set_title(r"C. SwitchedMaps Landscape: adapt=True Hides Mis-Lock Collapse")
    ax.legend(fontsize=7.2, loc="lower left")

    # --- Panel D: Takens (m*, tau*) Trade-Off on 3D SwitchedOscillator ---
    ax = axes[1, 1]
    df5b = pd.read_csv(f"{LAB}/v8_5_takens_m_sweep.csv")
    ax2 = ax.twinx()
    for mu, col in [(40.0, "#1f77b4"), (150.0, "#ff7f0e"), (500.0, "#2ca02c")]:
        s = df5b[(df5b.tau == 4) & (df5b.mu == mu)].groupby("m").mean(numeric_only=True).reset_index()
        ax.plot(s["m"], s["J_emp"], "o-", color=col, lw=2, label=f"J_emp (mu={int(mu)}, tau=4)")
    s150 = df5b[(df5b.tau == 4) & (df5b.mu == 150.0)].groupby("m").mean(numeric_only=True).reset_index()
    ax2.plot(s150["m"], s150["tau_exc"], "k^--", lw=1.8, alpha=0.75, label=r"$\tau_{\mathrm{exc}}(m)$ (right axis)")
    ax.set_xlabel("Delay-Embedding Dimension $m$")
    ax.set_ylabel(r"Causal $J_{\mathrm{emp}}$")
    ax2.set_ylabel(r"Identification Time $\tau_{\mathrm{exc}}$ (steps)")
    ax.set_title(r"D. Takens Dimension Optimum $m^*=2 < m_{\mathrm{Takens}}$ (3D Chaos)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="center right")

    fig.suptitle("SectorPulse / Re-Lo Session IV (II): Noise Calibration, Debiased Excitation, Purity & Takens Trade-Off",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = f"{LAB}/figs_session4_mechanisms.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_frontier():
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    # --- Panel A: End-to-End Causal Multi-Step Horizon Law ---
    ax = axes[0, 0]
    p3 = f"{LAB}/v8_3_multistep_causal.csv"
    if os.path.exists(p3):
        df3 = pd.read_csv(p3)
        for tier, col in [("SwitchedTrueContrast", "#d62728"), ("SwitchedLogistic", "#1f77b4")]:
            for mu, ls in [(120, "-"), (350, "--")]:
                s = df3[(df3.tier == tier) & (df3.mu == mu)].groupby("h").mean(numeric_only=True).reset_index()
                ax.plot(s["h"], s["delta_full"], "o" + ls, color=col, lw=1.9,
                        label=f"{tier} mu={mu} (vs Static)")
        ax.axhline(0.0, color="black", lw=1.0)
        ax.set_xlabel("Causal Forecast Horizon $h$ (steps)")
        ax.set_ylabel(r"Full-Stream Causal Advantage $\Delta_{\mathrm{full}}(h)$")
        ax.set_title("A. End-to-End Causal Multi-Step Advantage")
        ax.legend(fontsize=7.3, loc="best")

    # --- Panel B: Heteroscedastic Sector Law (Global vs Per-Specialist eta_drift) ---
    ax = axes[0, 1]
    p11 = f"{LAB}/v8_11_per_specialist.csv"
    if os.path.exists(p11):
        df11 = pd.read_csv(p11).groupby("mu").mean(numeric_only=True).reset_index()
        ax.semilogx(df11["mu"], df11["J_emp_gl"], "s--", color="#d62728", lw=2, label=r"Global $\eta_{\mathrm{drift}}$ ($J_{\mathrm{emp}}$)")
        ax.semilogx(df11["mu"], df11["J_emp_ps"], "o-", color="#2ca02c", lw=2.2, label=r"Per-specialist $\eta_{\mathrm{drift},k}$ ($J_{\mathrm{emp}}$)")
        ax.semilogx(df11["mu"], df11["J_full_ps"], "^-", color="#1f77b4", lw=1.8, label=r"Per-specialist $\eta_{\mathrm{drift},k}$ ($J_{\mathrm{full}}$)")
        ax.semilogx(df11["mu"], df11["J_stat"], "k:", lw=1.8, label="Causal Static (same priors)")
        ax.set_xlabel(r"Mean Dwell $\mu$ (SwitchedMaps)")
        ax.set_ylabel("Causal Score $J$")
        ax.set_title(r"B. Heteroscedastic Sector Law: Per-Specialist $\eta_{\mathrm{drift},k}$ (+8%)")
        ax.legend(fontsize=7.5, loc="lower right")

    # --- Panel C: Prior-Free Online Discovery ---
    ax = axes[1, 0]
    p6 = f"{LAB}/v8_6_prior_free.csv"
    if os.path.exists(p6):
        df6 = pd.read_csv(p6)
        s = df6[df6.tier == "SwitchedTrueContrast"].groupby("mu").mean(numeric_only=True).reset_index()
        ax.semilogx(s["mu"], s["J_pf_full"], "o-", color="#2ca02c", lw=2.2, label="Prior-Free Re-Lo (K=0 start, full-stream)")
        ax.semilogx(s["mu"], s["J_stat"], "s--", color="#1f77b4", lw=2, label="Prior-Free Causal Static")
        ax.semilogx(s["mu"], s["J_rls"], "^:", color="#ff7f0e", lw=2, label="Causal Ridge-RLS")
        ax.set_xlabel(r"Mean Dwell $\mu$ (SwitchedTrueContrast, ZERO Priors)")
        ax.set_ylabel(r"Full-Stream Causal Score $J_{\mathrm{full}}$")
        ax.set_title("C. Genuine Prior-Free Discovery (Zero Ground-Truth Equations)")
        ax.legend(fontsize=7.5, loc="lower right")

    # --- Panel D: Clean Symmetric Causal Delta-Mutation GA Attractor ---
    ax = axes[1, 1]
    p10 = f"{LAB}/v8_10_causal_ga_delta.csv"
    if os.path.exists(p10):
        df10 = pd.read_csv(p10)
        ax2 = ax.twinx()
        ax.plot(df10["gen"], df10["rho_med"], "o-", color="#2ca02c", lw=2.2, label=r"Population median $\rho$")
        ax.fill_between(df10["gen"], df10["mu_q25"] / 7.0, df10["mu_q75"] / 7.0, color="#2ca02c", alpha=0.15, label="Approx IQR")
        ax2.plot(df10["gen"], df10["fit_max"], "s--", color="#d62728", lw=1.8, label=r"Best causal $\Delta_{\mathrm{emp}}$ (right)")
        ax.axhline(16.0, color="black", ls=":", alpha=0.5, label=r"Interior attractor $\rho^* \approx 16$")
        ax.set_xlabel("Generation")
        ax.set_ylabel(r"Evolved Resonance $\rho$")
        ax2.set_ylabel(r"Best Causal $\Delta_{\mathrm{emp}}$")
        ax.set_title(r"D. Causal $\Delta$-Mutation Converges to Interior $\rho^*$ (Non-Degenerate!)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="best")

    fig.suptitle("SectorPulse / Re-Lo Session IV (III): Multi-Step, Heteroscedastic Thresholds, Prior-Free & Causal GA",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = f"{LAB}/figs_session4_frontier.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig_sweetspot()
    make_fig_mechanisms()
    make_fig_frontier()
