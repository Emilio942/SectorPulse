"""
Experiment V8-13 (GPU RTX 3060):
High-Resolution 2D Operational Phase Diagram in (rho, kappa) Space & Exact
Critical Boundary kappa_crit(rho, q_fa) separating:
  - Region I  (Collapse):          rho < rho_min(kappa)  -> Static wins (Delta < 0)
  - Region II (Causal Sweet-Spot): rho_min < rho < rho_max -> Re-Lo wins (Delta > 0)
  - Region III (False-Abort Wall): rho > rho_max(q_fa)   -> Static overtakes Re-Lo if q_fa > 0
"""
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import causal_renewal_exact


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[V8-13 GPU] High-Res (rho, kappa) Causal Phase Diagram on {dev}")

    tau_exc = 8.0
    d_det = 1.5
    b0 = 0.60
    alpha = 4.0
    e_in = 0.01
    nfix_grid = [12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536]
    rhos = np.geomspace(0.5, 400.0, 28)
    kappas = np.linspace(0.01, 0.45, 25)
    M = 2**14

    # Precompute GPU exact Markov majority-regime mismatch P_mix(N, rho)
    pmix = {}
    for ri, rho in enumerate(rhos):
        p = min(0.99, 1.0 / (rho * tau_exc))
        pmix[ri] = {}
        for N in nfix_grid:
            half = N // 2
            u = torch.rand((M, N), device=dev)
            sw = u < p
            inc = torch.randint(1, 3, (M, N), device=dev)
            reg = torch.cumsum(sw.to(torch.int64) * inc, dim=1) % 3
            tr, ev = reg[:, :half], reg[:, half:]
            c0 = (tr == 0).sum(dim=1)
            c1 = (tr == 1).sum(dim=1)
            c2 = (tr == 2).sum(dim=1)
            maj = torch.stack([c0, c1, c2], dim=1).argmax(dim=1, keepdim=True)
            pmix[ri][N] = (ev != maj).float().mean().item()
            del u, sw, inc, reg, tr, ev, c0, c1, c2, maj
    if dev == "cuda":
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    rows = []
    for ax, q_fa, title in [
        (axes[0], 0.0, r"Ideal Specialist Class ($q_{\mathrm{FA}} = 0$): Unbounded Right Tail"),
        (axes[1], 0.012, r"Misspecified Specialist ($q_{\mathrm{FA}} = 0.012$): Bounded $[\rho_{\min}, \rho_{\max}]$"),
    ]:
        Z = np.zeros((len(kappas), len(rhos)))
        rho_stars = []
        for ki, kap in enumerate(kappas):
            for ri, rho in enumerate(rhos):
                cov_t, cov_p, mis = causal_renewal_exact(rho * tau_exc, tau_exc, q_fa, d_det)
                j_relo = cov_t * np.exp(-alpha * (e_in + mis * kap))
                j_stat = max(np.exp(-alpha * (e_in + b0 / (N / 2.0) + pmix[ri][N] * kap)) for N in nfix_grid)
                delta = j_relo - j_stat
                Z[ki, ri] = delta
                rows.append(dict(q_fa=q_fa, kappa=kap, rho=rho, delta=delta))
            best_ri = int(np.argmax(Z[ki]))
            rho_stars.append(rhos[best_ri] if Z[ki, best_ri] > 0 else np.nan)

        R, K = np.meshgrid(rhos, kappas)
        vmax = 0.25
        im = ax.pcolormesh(R, K, Z, cmap="RdBu", vmin=-vmax, vmax=vmax, shading="auto")
        cs = ax.contour(R, K, Z, levels=[0.0], colors="black", linewidths=2.0)
        ax.clabel(cs, fmt={0.0: r"$\Delta=0$"}, fontsize=8.5)
        ax.plot(rho_stars, kappas, "y--", lw=2.0, label=r"Sweet-spot ridge $\rho^*(\kappa)$")
        ax.set_xscale("log")
        ax.set_xlabel(r"Sampling Resonance $\rho = \tau_{\mathrm{reg}} / \tau_{\mathrm{exc}}$")
        ax.set_ylabel(r"Cross-Regime Model Contrast $\kappa$")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5)
        fig.colorbar(im, ax=ax, label=r"Causal Advantage $\Delta(\rho, \kappa)$")

    fig.suptitle("Re-Lo Operational Phase Diagram (RTX 3060 GPU Exact Renewal + Static Optimal Horizon)",
                 fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = "/home/emilio/Documents/ai/SectorPulse/relo_lab/figs_session4_phase_diagram.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_13_gpu_phase_2d.csv", index=False)
    print(f"Saved {out_png} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
