"""
Experiment V8-10: Resolving Quarantined Cycle 6012(c) — Symmetric Causal Delta-Mutation!
Tests whether evolving generator dwell mu under STRICTLY CAUSAL symmetric Delta(rho)
(using core_v8 ReLoControllerV8 vs causal Static on identical held-out evaluation segment)
converges to a GENUINE INTERIOR SWEET-SPOT ATTRACTOR rho* (neither static limit rho->inf
nor collapse boundary rho->1!).

Uses high-contrast SwitchedMaps with adapt_in_lock=False (true exclusive specialists)
and degree=3 polynomial specialists (eliminating the tent-map false-abort ceiling!).
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedTrueContrast, ReLoControllerV8, eval_causal_static, J_empirical, J_full,
)

ALPHA = 4.0
PRIORS = tuple(SwitchedTrueContrast.prior_fn(k) for k in range(3))


def _eval_genome(args):
    log_mu, gen_idx = args
    mu = float(np.exp(np.clip(log_mu, 1.4, 7.6)))  # mu in [4, 2000]
    d_full_list, d_emp_list, rho_list = [], [], []
    # Common random numbers per generation across population for low-variance selection!
    for s in range(3):
        seed = 90000 + gen_idx * 10 + s
        gen = SwitchedTrueContrast(mean_dwell=mu, seed=seed)
        y, reg = gen.run(14000)
        y_burn = y[:600]
        y_tr, reg_tr = y[600:5600], reg[600:5600]
        y_ev, reg_ev = y[5600:], reg[5600:]

        # Causal Static tuned on train half
        best_nfix, best_sc = 64, -1.0
        for nfix in (32, 64, 160, 400):
            rs = eval_causal_static(
                y_tr, nfix, m=3, tau=1, degree=3, priors=PRIORS,
                clip_bounds=(0.001, 0.999), burn_in_offset=0,
            )
            sc = float(np.exp(-ALPHA * rs["e1"]))
            if sc > best_sc:
                best_sc, best_nfix = sc, nfix
        st_ev = eval_causal_static(
            y_ev, best_nfix, m=3, tau=1, degree=3, priors=PRIORS,
            clip_bounds=(0.001, 0.999), burn_in_offset=0,
        )
        j_stat = float(np.exp(-ALPHA * st_ev["e1"]))

        # Strictly causal Re-Lo (degree=3, adapt_in_lock=False)
        c = ReLoControllerV8(
            K=3, priors=PRIORS, m=3, tau=1, degree=3, n_min=6, gamma_exc=1.0,
            eps_stop=0.03, eta_drift=0.10, eta_gate=0.16, m_out=8, n_max=5000,
            standardize="burn_in", persist=True, adapt_in_lock=False,
        )
        r = c.run(y_ev, reg_ev, burn_in_y=y_burn)
        rho = r["tau_reg"] / r["tau_exc"] if np.isfinite(r["tau_exc"]) and r["tau_exc"] > 0 else 500.0
        j_emp = J_empirical(r["coverage"], r["e_active"], ALPHA)
        j_full = J_full(r["e_full"], ALPHA)
        d_emp_list.append(j_emp - j_stat)
        d_full_list.append(j_full - j_stat)
        rho_list.append(rho)

    return float(np.mean(d_emp_list)), float(np.mean(d_full_list)), float(np.mean(rho_list)), mu


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    pop_size = 24
    # Start broadly spanning collapse to static limit: log(mu) in [1.6, 7.2] -> mu in [5, 1340]
    pop = rng.uniform(1.6, 7.2, size=pop_size)
    hist = []
    n_gens = 14
    print(f"[V8-10] Running Causal Symmetric Delta-Mutation ({n_gens} gens x {pop_size} pop)...")
    with mp.get_context("fork").Pool(12) as pool:
        for g in range(n_gens):
            res = pool.map(_eval_genome, [(lm, g) for lm in pop])
            fits = np.array([r[0] for r in res])       # optimize Delta_emp
            dfulls = np.array([r[1] for r in res])
            rhos = np.array([r[2] for r in res])
            mus = np.array([r[3] for r in res])
            order = np.argsort(-fits)
            hist.append(dict(
                gen=g,
                fit_max=float(fits.max()),
                fit_mean=float(fits.mean()),
                dfull_best=float(dfulls[order[0]]),
                mu_med=float(np.median(mus)),
                mu_q25=float(np.percentile(mus, 25)),
                mu_q75=float(np.percentile(mus, 75)),
                mu_best=float(mus[order[0]]),
                rho_med=float(np.median(rhos)),
                rho_best=float(rhos[order[0]]),
            ))
            print(f"  gen {g:2d}: max_d={fits.max():+.4f} (dfull={dfulls[order[0]]:+.4f}) | "
                  f"mu_med={np.median(mus):6.1f} [IQR {np.percentile(mus,25):5.1f}-{np.percentile(mus,75):5.1f}] | "
                  f"rho_med={np.median(rhos):5.1f} (best rho={rhos[order[0]]:5.1f}) ({time.time()-t0:.0f}s)")
            # Elitism + fitness-weighted crossover + small immigration
            elite = pop[order[:6]].copy()
            w = np.exp(4.0 * (fits - fits.min()) / (fits.max() - fits.min() + 1e-12))
            w /= w.sum()
            kids = []
            for _ in range(pop_size - 6 - 3):
                i, j = rng.choice(pop_size, 2, p=w, replace=False)
                child = 0.5 * (pop[i] + pop[j]) + rng.normal(0.0, 0.25)
                kids.append(float(np.clip(child, 1.4, 7.6)))
            imm = rng.uniform(1.6, 7.2, size=3)
            pop = np.concatenate([elite, np.array(kids), imm])

    df = pd.DataFrame(hist)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_10_causal_ga_delta.csv", index=False)
    print(f"\n[V8-10] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
