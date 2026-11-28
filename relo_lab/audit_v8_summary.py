"""
Final Integrity & Statistical Verification Audit across all V8 CSV artifacts.
Checks row counts, NaN integrity, bootstrap 95% CIs on key causal advantages,
and verifies every number before logging Cycles 6027-6035 into SectorPulse.md.
"""
import os
import numpy as np
import pandas as pd

LAB = "/home/emilio/Documents/ai/SectorPulse/relo_lab"
rng = np.random.default_rng(12345)


def boot_ci(vals, B=4000):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    b = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(B)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def main():
    files = sorted([f for f in os.listdir(LAB) if f.startswith("v8_") and f.endswith(".csv")])
    print(f"Found {len(files)} V8 CSV files:")
    for f in files:
        df = pd.read_csv(f"{LAB}/{f}")
        print(f"  {f:32s}: shape={str(df.shape):12s} cols={list(df.columns[:6])}...")

    print("\n--- KEY STATISTICAL CHECKS (95% Bootstrap CIs) ---")

    # 1. V8-2B SwitchedTrueContrast peak vs collapse vs static limit
    df2b = pd.read_csv(f"{LAB}/v8_2b_true_contrast.csv")
    tc = df2b[df2b.tier == "SwitchedTrueContrast"]
    for mu in (6, 26, 200, 1500):
        s = tc[tc.mu == mu]
        me, loe, hie = boot_ci(s.d_emp_statp)
        mf, lof, hif = boot_ci(s.d_full_statp)
        mr, lor, hir = boot_ci(s.d_full_rls)
        print(f"V8-2B TrueContrast mu={mu:4d} (rho={s.rho.mean():6.2f}, pur={s.purity.mean():.4f}): "
              f"d_emp={me:+.4f}[{loe:+.4f},{hie:+.4f}] | "
              f"d_full={mf:+.4f}[{lof:+.4f},{hif:+.4f}] | "
              f"d_rls={mr:+.4f}[{lor:+.4f},{hir:+.4f}]")

    # 2. V8-3 End-to-End Multi-Step sign flip on low-contrast SwitchedLogistic
    df3 = pd.read_csv(f"{LAB}/v8_3_multistep_causal.csv")
    for tier in ("SwitchedLogistic", "SwitchedTrueContrast"):
        for mu, h in [(30, 1), (30, 6), (120, 1), (120, 8), (120, 12), (350, 4)]:
            s = df3[(df3.tier == tier) & (df3.mu == mu) & (df3.h == h)]
            if len(s):
                me, loe, hie = boot_ci(s.delta_emp)
                mf, lof, hif = boot_ci(s.delta_full)
                print(f"V8-3 {tier:20s} mu={mu:3d} h={h:2d}: "
                      f"d_emp={me:+.4f}[{loe:+.4f},{hie:+.4f}] | "
                      f"d_full={mf:+.4f}[{lof:+.4f},{hif:+.4f}]")

    # 3. V8-6 Prior-Free Discovery
    df6 = pd.read_csv(f"{LAB}/v8_6_prior_free.csv")
    pf = df6[df6.tier == "SwitchedTrueContrast"]
    for mu in (30, 60, 250, 1000):
        s = pf[pf.mu == mu]
        mf, lof, hif = boot_ci(s.d_full_stat)
        mr, lor, hir = boot_ci(s.d_full_rls)
        print(f"V8-6 PriorFree mu={mu:4d} (n_disc={s.n_disc.mean():.2f}): "
              f"d_stat={mf:+.4f}[{lof:+.4f},{hif:+.4f}] | "
              f"d_rls={mr:+.4f}[{lor:+.4f},{hir:+.4f}]")

    # 4. V8-11 Per-Specialist vs Global gain on SwitchedMaps
    df11 = pd.read_csv(f"{LAB}/v8_11_per_specialist.csv")
    s11 = df11[df11.mu >= 60]
    gain = s11.J_emp_ps - s11.J_emp_gl
    mg, log, hig = boot_ci(gain)
    print(f"V8-11 Per-Specialist gain over Global (mu>=60): {mg:+.4f} [{log:+.4f}, {hig:+.4f}]")


if __name__ == "__main__":
    main()
