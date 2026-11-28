"""
Experiment V8-12 (GPU RTX 3060):
Dwell-Variance Amplification Law — How Does Dwell Distribution Shape
(Deterministic, Geometric, Lognormal, Bimodal, Pareto) Shift the Causal
Sweet-Spot Peak Delta(rho*) Over Optimal Fixed-Horizon Static Testing?

Hypothesis: Under high-variance / multimodal dwell distributions, no single
fixed horizon N_fix can match both short bursts and long plateaus, whereas
adaptive Re-Lo tracks each individual dwell realization — amplifying Delta(rho*)
relative to constant-dwell or memoryless geometric switching!
"""
import time
import numpy as np
import pandas as pd
import torch


def sample_regimes_gpu(dist_name, mean_dwell, B, T, dev):
    """Generate B independent K=3 regime trajectories of length T with exact dwell distribution."""
    # Sample enough dwell durations per batch element to cover T + phase offset
    n_seg = int(max(40, min(T + 40, ((T + 2 * mean_dwell) / max(mean_dwell, 1.0)) * 3.5 + 40)))
    if dist_name == "deterministic":
        D = torch.full((B, n_seg), max(1, int(round(mean_dwell))), device=dev, dtype=torch.int64)
    elif dist_name == "geometric":
        p = min(0.999, 1.0 / mean_dwell)
        u = torch.rand((B, n_seg), device=dev).clamp(min=1e-12, max=1.0 - 1e-7)
        D = (torch.floor(torch.log(u) / np.log(1.0 - p)) + 1).to(torch.int64)
    elif dist_name == "lognormal":
        cv = 1.5
        sig = np.sqrt(np.log(1.0 + cv * cv))
        mu_l = np.log(mean_dwell) - 0.5 * sig * sig
        D = torch.exp(torch.randn((B, n_seg), device=dev) * sig + mu_l).round().clamp(min=1).to(torch.int64)
    elif dist_name == "bimodal":
        # 50% short burst (0.2*mu), 50% long plateau (1.8*mu)
        pick = torch.rand((B, n_seg), device=dev) < 0.5
        p1 = min(0.999, 1.0 / max(1.0, 0.2 * mean_dwell))
        p2 = min(0.999, 1.0 / max(1.0, 1.8 * mean_dwell))
        u1 = torch.rand((B, n_seg), device=dev).clamp(min=1e-12, max=1.0 - 1e-7)
        u2 = torch.rand((B, n_seg), device=dev).clamp(min=1e-12, max=1.0 - 1e-7)
        d1 = (torch.floor(torch.log(u1) / np.log(1.0 - p1)) + 1).to(torch.int64)
        d2 = (torch.floor(torch.log(u2) / np.log(1.0 - p2)) + 1).to(torch.int64)
        D = torch.where(pick, d1, d2)
    elif dist_name == "pareto2.0":
        alpha_p = 2.0
        x_min = mean_dwell * (alpha_p - 1.0) / alpha_p
        u = torch.rand((B, n_seg), device=dev).clamp(min=1e-7, max=1.0)
        D = (x_min * torch.pow(u, -1.0 / alpha_p)).round().clamp(min=1, max=T * 4).to(torch.int64)
    else:
        raise ValueError(dist_name)

    # Assign distinct consecutive regimes (step +1 or +2 mod 3)
    # Apply random stationary phase offset so static windows are NOT artificially phase-locked to t=0!
    ends = torch.cumsum(D, dim=1)
    inc = torch.randint(1, 3, (B, n_seg), device=dev)
    seg_reg = torch.cumsum(inc, dim=1) % 3
    phase = torch.randint(0, max(1, int(round(mean_dwell * 2))), (B, 1), device=dev)
    t_grid = (torch.arange(T, device=dev).unsqueeze(0) + phase).contiguous()
    seg_idx = torch.searchsorted(ends.contiguous(), t_grid, right=True).clamp(max=n_seg - 1)
    reg = torch.gather(seg_reg, 1, seg_idx)
    return D.float(), reg


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[V8-12 GPU] Dwell-Variance Amplification Law on {dev}")

    tau_exc = 8.0
    d_det = 1.5
    b0 = 0.60
    kappa = 0.20
    alpha = 4.0
    e_in = 0.01
    B = 4096
    T = 2048
    nfix_grid = [12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    rhos = [0.6, 1.0, 1.5, 2.5, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
    dists = ["deterministic", "geometric", "bimodal", "lognormal", "pareto2.0"]

    rows = []
    for dist in dists:
        for rho in rhos:
            mu = rho * tau_exc
            D, reg = sample_regimes_gpu(dist, mu, B, T, dev)

            # Causal Re-Lo on exact dwell samples D (with d_det detection delay on locked cycles):
            locked_mask = (D > tau_exc).float()
            collect_t = torch.minimum(D, torch.tensor(tau_exc, device=dev))
            pure_lock = (D - tau_exc).clamp(min=0.0)
            mislock = locked_mask * d_det
            tot_t = collect_t + pure_lock + mislock
            cov = ((pure_lock.sum() + mislock.sum()) / tot_t.sum()).item()
            mis_share = (mislock.sum() / (pure_lock.sum() + mislock.sum()).clamp(min=1e-9)).item()
            e_relo = e_in + mis_share * kappa
            j_relo = cov * float(np.exp(-alpha * e_relo))

            # Optimal Fixed-Horizon Causal Static on exact same GPU trajectories
            best_j_st, best_n = -1.0, 16
            for N in nfix_grid:
                half = N // 2
                nw = T // N
                r_blk = reg[:, :nw * N].reshape(B * nw, N)
                tr, ev = r_blk[:, :half], r_blk[:, half:]
                c0 = (tr == 0).sum(dim=1)
                c1 = (tr == 1).sum(dim=1)
                c2 = (tr == 2).sum(dim=1)
                maj = torch.stack([c0, c1, c2], dim=1).argmax(dim=1, keepdim=True)
                pmix = (ev != maj).float().mean().item()
                e_st = e_in + b0 / half + pmix * kappa
                j_st = float(np.exp(-alpha * e_st))
                if j_st > best_j_st:
                    best_j_st, best_n = j_st, N

            cv_emp = (D.std() / D.mean()).item()
            rows.append(dict(
                dist=dist, rho=rho, mu=mu, cv=cv_emp,
                cov=cov, J_relo=j_relo, J_stat=best_j_st, best_nfix=best_n,
                delta=j_relo - best_j_st,
            ))
            del D, reg
        if dev == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_12_gpu_dwell_delta.csv", index=False)

    print("\n=== Peak Causal Sweet-Spot by Dwell Distribution Shape ===")
    for dist in dists:
        sub = df[df.dist == dist].sort_values("rho")
        pk = sub.loc[sub.delta.idxmax()]
        pos = sub[sub.delta > 0]
        rmin = pos.rho.min() if len(pos) else np.nan
        print(f"  {dist:14s} (CV={sub.cv.mean():4.2f}): peak Delta={pk.delta:+.4f} at rho*={pk.rho:5.1f} | "
              f"rho_min={rmin:4.1f} | Delta(1.0)={sub[sub.rho==1.0].delta.values[0]:+.4f} | "
              f"Delta(128)={sub[sub.rho==128.0].delta.values[0]:+.4f}")
    print(f"[V8-12 GPU] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
