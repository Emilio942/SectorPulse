"""
Generate 4-panel publication-grade summary figure for the OT Wasserstein-Gate
formulas (a)-(d) and GPU validation experiments OT-1, OT-2, OT-3.

Output: relo_lab/figs_ot_gate.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 180,
})


def build_fig():
    df1 = pd.read_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/ot_1_tail_transfer.csv")
    df2p = pd.read_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/ot_2_pairs_khat.csv")
    df2f = pd.read_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/ot_2_fn_fp.csv")
    df3 = pd.read_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/ot_3_two_tier.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    fig.subplots_adjust(hspace=0.36, wspace=0.26, top=0.92, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "Wasserstein-Gate (Formulas a–d): Tail-Transfer, Visibility, Bifurcation FN & Two-Tier GPU Validation",
        fontsize=12.5, fontweight="bold", y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel A: Tail-Transfer-Lemma + Fisher Nuisance Invariance (OT-1)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    sub_n = df1[(df1["part"] == "A2_nuisance_shift") & (df1["eps"] == 0.22)]
    euc_n = sub_n[sub_n["metric"] == "euclidean"].sort_values("shift_mag")
    fis_n = sub_n[sub_n["metric"] == "fisher"].sort_values("shift_mag")

    ax.plot(euc_n["shift_mag"], euc_n["bound_w1"], "o--", color="#d62728", alpha=0.75, lw=1.6, label="Euclidean $W_1$-Markov")
    ax.plot(euc_n["shift_mag"], euc_n["bound_pi"], "o-", color="#d62728", lw=2.2, label="Euclidean Exact $\\pi^*$")
    ax.plot(fis_n["shift_mag"], fis_n["bound_pi"], "s-", color="#1f77b4", lw=2.4, label="Fisher/Jacobi $c_i$ Exact $\\pi^*$")
    ax.plot(euc_n["shift_mag"], euc_n["p_true_mc"], "k^-", lw=1.8, ms=6, label="True Tail (100k GPU MC)")

    ax.annotate(
        "4.9x tighter\n(0/80 violations\nin Part A1+A2)",
        xy=(0.45, 0.187), xytext=(0.24, 0.08),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
        fontsize=8.2, color="#1f77b4", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec="#1f77b4", alpha=0.9),
    )
    ax.set_title("A. Tail-Transfer (a) & Fisher Invariance (d): Nuisance Shift")
    ax.set_xlabel("Nuisance-Coordinate Shift $\\Delta_\\perp$ (orthogonal to $J_{f_i}$)")
    ax.set_ylabel("Tail Probability Upper Bound $\\mathbb{P}(e_i > 0.22)$")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Directional K_eff Asymmetry & Visibility Lemma (OT-2 Part A)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    euc_p = df2p[df2p["metric"] == "euclidean"].copy()
    order = [
        "log3.9->log3.68",
        "sine->sin(0.97pi)",
        "sine->tent",
        "tent->sine",
        "log4->inv_log4_m3",
        "log4->inv_log4_m1",
    ]
    labels = [
        "log3.9→3.68\n(same fam.)",
        "sine→sin(.97π)\n(same fam.)",
        "sine→tent\n(cross fam.)",
        "tent→sine\n(mirrored!)",
        "log4→inv\n(m=3 lifted)",
        "log4→inv\n(m=1 invis.)",
    ]
    sub_p = euc_p.set_index("pair").loc[order].reset_index()
    y_pos = np.arange(len(order))
    colors = ["#2ca02c", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c1515"]

    bars = ax.barh(y_pos, sub_p["K_eff_rel_sw1"], color=colors, height=0.58, alpha=0.88, edgecolor="black", lw=0.6)
    # Overlay K_eff_abs / K_tri_knn reference markers
    ax.scatter(sub_p["K_tri_knn"], y_pos, marker="D", color="black", s=38, zorder=5, label="Closed-form $\\hat{K}_i^{\\mathrm{tri}}$ (Bauer+$\\hat{L}_y$)")
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("$K_{\\mathrm{eff}} = |\\Delta\\bar{E}_{\\mathrm{rel}}| / \\mathrm{SW}_1$  vs.  $\\hat{K}_i^{\\mathrm{tri}}$ (log scale)")
    ax.set_title("B. Directional $K_{\\mathrm{eff}}$ Asymmetry (b) & Visibility Lemma (c)")
    ax.set_xlim(0.15, 420)
    ax.grid(True, axis="x", which="both", alpha=0.25)

    for i, (val, fam) in enumerate(zip(sub_p["K_eff_rel_sw1"], sub_p["family"])):
        ax.text(val * 1.18, i, f"{val:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Bifurcation FN/FP Sweep Across Feigenbaum r_infty (OT-2 Part B)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    bsub = df2f[(df2f["benchmark"] == "bifurcation_pre_to_chaos_r3.55") & (df2f["W"] == 64) & (df2f["k_type"] == "K_res_knn")]
    for met, col, mk, lbl in [
        ("euclidean", "#d62728", "o-", "Tier-1 Euclidean (Bifurcation-FN: 83–100%)"),
        ("fisher", "#1f77b4", "s-", "Tier-1 Fisher $c_i$ (FN drops to 10–37%)"),
        ("output", "#2ca02c", "^-", "Tier-1 Output-Pullback 1D (0% FN!)"),
    ]:
        s = bsub[bsub["metric"] == met].sort_values("param_x")
        ax.plot(s["param_x"], s["t1_accept_rate"], mk, color=col, lw=2.0, ms=5.5, label=lbl)

    # Shade incompetent region (mean_true_err > 0.025, r >= 3.64)
    ax.axvspan(3.635, 3.76, color="#ffdddd", alpha=0.45, label="Incompetent Zone ($\\bar{E} > 0.025$)")
    ax.axvline(3.56995, color="black", ls="--", lw=1.3, alpha=0.8)
    ax.text(3.573, 0.56, "Feigenbaum\n$r_\\infty \\approx 3.57$", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85))

    ax.set_title("C. Logistic Period-Doubling Bifurcation ($r_{\\mathrm{ref}}=3.55, W=64$)")
    ax.set_xlabel("Test Logistic Parameter $r_{\\mathrm{test}}$")
    ax.set_ylabel("Tier-1 Accept Rate (in red zone = False Negative!)")
    ax.set_xlim(3.45, 3.76)
    ax.set_ylim(-0.06, 1.08)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel D: End-to-End Two-Tier Causal Controller on GPU (OT-3)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    scA = df3[df3["scenario"] == "A_ood_support_shift"].groupby("mode_label").mean(numeric_only=True)
    scC = df3[df3["scenario"] == "C_bifurcation_drift"].groupby("mode_label").mean(numeric_only=True)

    m_order = ["none", "euclidean_sw1", "euclidean_w1_upper", "fisher", "output"]
    m_lbls = ["Tier-2\nOnly", "Euc\n(SW1)", "Euc\n(W1_up)", "Fisher\n(c_i)", "Output\n(1D W1)"]
    x = np.arange(len(m_order))
    w = 0.25

    ood_rej = [scA.loc[m, "ood_t1_reject_rate"] * 100.0 for m in m_order]
    q_sav_a = [scA.loc[m, "t1_query_savings"] * 100.0 for m in m_order]
    pur_c = [scC.loc[m, "lock_purity"] * 100.0 for m in m_order]

    b1 = ax.bar(x - w, ood_rej, width=w, color="#1f77b4", edgecolor="black", lw=0.5, label="Scen. A: OOD Tier-1 Reject (%)")
    b2 = ax.bar(x, q_sav_a, width=w, color="#ff7f0e", edgecolor="black", lw=0.5, label="Scen. A: Query Savings (%)")
    b3 = ax.bar(x + w, pur_c, width=w, color="#2ca02c", edgecolor="black", lw=0.5, label="Scen. C: Bifurc. Lock Purity (%)")

    for bars_g in (b1, b2, b3):
        for rect in bars_g:
            h = rect.get_height()
            if h >= 5:
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Percentage (%)  [5-Seed Mean, Causal GPU]")
    ax.set_title("D. End-to-End Two-Tier OT + Residual Controller (Scen. A & C)")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.4)

    out_fig = "/home/emilio/Documents/ai/SectorPulse/relo_lab/figs_ot_gate.png"
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f"Saved figure to {out_fig}")


if __name__ == "__main__":
    build_fig()
