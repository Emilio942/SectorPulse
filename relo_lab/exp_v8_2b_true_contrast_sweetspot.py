"""
Experiment V8-2B: THE CLEAN CAUSAL SWEET-SPOT VERIFICATION!
Tests our Causal Sweet-Spot Existence Theorem directly on real dynamical systems
where the model-class separability condition max_k e_in(k) << min_{i!=j} kappa(i,j)
actually holds (unlike SwitchedMaps where e_in(tent)=0.067 > kappa(log,sin)=0.040!):

  1. SwitchedTrueContrast (exact deg-3 chaotic maps: Logistic, Inverted-Logistic, Chebyshev T_3;
     kappa > 0.50 for all pairs, e_in = 0, q_fa = 0!)
  2. SwitchedOscillator with decorrelated Takens lag tau=4, m=3 (fixing tau=1 collinearity!)

Compares strictly causal ReLoControllerV8 (adapt_in_lock=False) vs:
  - Causal Static (with identical priors, tuned nfix on train)
  - Causal Static (prior-free, tuned nfix on train)
  - Causal Ridge-RLS (tuned forgetting factor on train)
Reports BOTH Delta_emp AND 100% symmetric Delta_full + bootstrap 95% CIs!
"""
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/emilio/Documents/ai/SectorPulse/relo_lab")
from core_v8 import (
    SwitchedTrueContrast, SwitchedOscillator, ReLoControllerV8,
    eval_causal_static, eval_causal_rls_static, J_empirical, J_full,
)

ALPHA = 4.0
NFIX_LIST = [16, 32, 64, 128, 256, 512, 1024]
FORGET_LIST = [0.92, 0.96, 0.985, 0.995]
_OSC_PRIORS_TAU4 = None


def _worker(args):
    global _OSC_PRIORS_TAU4
    tier, mu, seed = args
    if tier == "SwitchedTrueContrast":
        m, tau, deg = 3, 1, 3
        priors = tuple(SwitchedTrueContrast.prior_fn(k) for k in range(3))
        gen = SwitchedTrueContrast(mean_dwell=mu, seed=70000 + seed)
        thr_grid = [(0.12, 0.06, 0.02), (0.18, 0.10, 0.03), (0.25, 0.15, 0.04)]
        clip_b = (0.001, 0.999)
    else:  # SwitchedOscillator_tau4
        m, tau, deg = 3, 4, 2
        if _OSC_PRIORS_TAU4 is None:
            _OSC_PRIORS_TAU4 = tuple(
                SwitchedOscillator.prior_dataset_osc(k, m=3, tau=4, n=2500) for k in range(3)
            )
        priors = _OSC_PRIORS_TAU4
        gen = SwitchedOscillator(mean_dwell=mu, seed=71000 + seed)
        thr_grid = [(0.08, 0.04, 0.02), (0.12, 0.06, 0.03), (0.18, 0.10, 0.04)]
        clip_b = (-2.0, 3.0)

    y, reg = gen.run(22000)
    y_burn = y[:600]
    y_tr, reg_tr = y[600:8600], reg[600:8600]
    y_ev, reg_ev = y[8600:], reg[8600:]

    # 1. Causal Static WITH identical priors (tuned on train)
    best_nfix, best_sc = 64, -1.0
    for nfix in NFIX_LIST:
        rs = eval_causal_static(
            y_tr, nfix, m=m, tau=tau, degree=deg, priors=priors,
            clip_bounds=clip_b, burn_in_offset=0,
        )
        sc = float(np.exp(-ALPHA * rs["e1"]))
        if sc > best_sc:
            best_sc, best_nfix = sc, nfix
    st_p_ev = eval_causal_static(
        y_ev, best_nfix, m=m, tau=tau, degree=deg, priors=priors,
        clip_bounds=clip_b, burn_in_offset=0,
    )
    j_stat_prior = float(np.exp(-ALPHA * st_p_ev["e1"]))

    # 2. Causal Static WITHOUT priors (tuned on train)
    best_nfix0, best_sc0 = 64, -1.0
    for nfix in NFIX_LIST:
        if nfix < 32 and deg == 3:
            continue
        rs = eval_causal_static(
            y_tr, nfix, m=m, tau=tau, degree=deg, priors=None,
            clip_bounds=clip_b, burn_in_offset=0,
        )
        sc = float(np.exp(-ALPHA * rs["e1"]))
        if sc > best_sc0:
            best_sc0, best_nfix0 = sc, nfix
    st_0_ev = eval_causal_static(
        y_ev, best_nfix0, m=m, tau=tau, degree=deg, priors=None,
        clip_bounds=clip_b, burn_in_offset=0,
    )
    j_stat_noprior = float(np.exp(-ALPHA * st_0_ev["e1"]))

    # 3. Causal Ridge-RLS (tuned on train)
    best_fg, best_rls_sc = 0.96, -1.0
    for fg in FORGET_LIST:
        rr = eval_causal_rls_static(
            y_tr, forget=fg, m=m, tau=tau, degree=deg, clip_bounds=clip_b, burn_in_offset=200,
        )
        sc = float(np.exp(-ALPHA * rr["e1"]))
        if sc > best_rls_sc:
            best_rls_sc, best_fg = sc, fg
    rls_ev = eval_causal_rls_static(
        y_ev, forget=best_fg, m=m, tau=tau, degree=deg, clip_bounds=clip_b, burn_in_offset=200,
    )
    j_rls = float(np.exp(-ALPHA * rls_ev["e1"]))

    # 4. Strictly Causal ReLoControllerV8 (adapt_in_lock=False, tuned on train)
    best_cfg, best_relo_sc = thr_grid[0], -1.0
    for (eg, ed, es) in thr_grid:
        c = ReLoControllerV8(
            K=3, priors=priors, m=m, tau=tau, degree=deg, n_min=6, gamma_exc=1.0,
            eps_stop=es, eta_drift=ed, eta_gate=eg, m_out=8, n_max=5000,
            standardize="burn_in", persist=True, adapt_in_lock=False,
            clip_bounds=clip_b,
        )
        r = c.run(y_tr, reg_tr, burn_in_y=y_burn)
        sc = J_empirical(r["coverage"], r["e_active"], ALPHA)
        if sc > best_relo_sc:
            best_relo_sc, best_cfg = sc, (eg, ed, es)

    eg, ed, es = best_cfg
    c_ev = ReLoControllerV8(
        K=3, priors=priors, m=m, tau=tau, degree=deg, n_min=6, gamma_exc=1.0,
        eps_stop=es, eta_drift=ed, eta_gate=eg, m_out=8, n_max=5000,
        standardize="burn_in", persist=True, adapt_in_lock=False,
        clip_bounds=clip_b,
    )
    r_ev = c_ev.run(y_ev, reg_ev, burn_in_y=y_burn)
    rho = r_ev["tau_reg"] / r_ev["tau_exc"] if np.isfinite(r_ev["tau_exc"]) and r_ev["tau_exc"] > 0 else np.nan
    j_emp = J_empirical(r_ev["coverage"], r_ev["e_active"], ALPHA)
    j_full = J_full(r_ev["e_full"], ALPHA)

    return dict(
        tier=tier, mu=mu, seed=seed, rho=rho,
        tau_exc=r_ev["tau_exc"], tau_reg=r_ev["tau_reg"],
        cov=r_ev["coverage"], purity=r_ev["lock_purity"],
        e_act=r_ev["e_active"], e_full=r_ev["e_full"],
        J_emp=j_emp, J_full=j_full,
        J_stat_p=j_stat_prior, J_stat_0=j_stat_noprior, J_rls=j_rls,
        d_emp_statp=j_emp - j_stat_prior,
        d_full_statp=j_full - j_stat_prior,
        d_emp_stat0=j_emp - j_stat_noprior,
        d_full_rls=j_full - j_rls,
    )


def main():
    t0 = time.time()
    tasks = []
    for mu in (6, 10, 16, 26, 40, 65, 110, 200, 400, 800, 1500):
        for s in range(6):
            tasks.append(("SwitchedTrueContrast", mu, s))
    for mu in (20, 40, 80, 150, 300, 600, 1200):
        for s in range(4):
            tasks.append(("SwitchedOscillator_tau4", mu, s))

    print(f"[V8-2B] Running {len(tasks)} clean high-contrast & decorrelated-3D episodes...")
    with mp.get_context("fork").Pool(14) as pool:
        rows = pool.map(_worker, tasks)

    df = pd.DataFrame(rows)
    df.to_csv("/home/emilio/Documents/ai/SectorPulse/relo_lab/v8_2b_true_contrast.csv", index=False)

    rng = np.random.default_rng(7)
    for tier in ("SwitchedTrueContrast", "SwitchedOscillator_tau4"):
        sub = df[df.tier == tier]
        agg = sub.groupby("mu").agg(
            rho=("rho", "mean"), cov=("cov", "mean"), purity=("purity", "mean"),
            J_emp=("J_emp", "mean"), J_full=("J_full", "mean"),
            J_stp=("J_stat_p", "mean"), J_rls=("J_rls", "mean"),
            d_emp=("d_emp_statp", "mean"), d_full=("d_full_statp", "mean"),
            d_rls=("d_full_rls", "mean"),
        ).reset_index()
        pk = agg.loc[agg.d_emp.idxmax()]
        pk_mu = pk["mu"]
        v_emp = sub[sub.mu == pk_mu]["d_emp_statp"].values
        v_ful = sub[sub.mu == pk_mu]["d_full_statp"].values
        v_rls = sub[sub.mu == pk_mu]["d_full_rls"].values
        ci_e = np.percentile([rng.choice(v_emp, len(v_emp), replace=True).mean() for _ in range(4000)], [2.5, 97.5])
        ci_f = np.percentile([rng.choice(v_ful, len(v_ful), replace=True).mean() for _ in range(4000)], [2.5, 97.5])
        ci_r = np.percentile([rng.choice(v_rls, len(v_rls), replace=True).mean() for _ in range(4000)], [2.5, 97.5])
        print(f"\n================ {tier} ================")
        print(agg.round(4).to_string(index=False))
        print(f"PEAK at mu={pk_mu:.0f} (rho={pk['rho']:.2f}): "
              f"d_emp={pk['d_emp']:+.4f} CI[{ci_e[0]:+.4f},{ci_e[1]:+.4f}] | "
              f"d_full={pk['d_full']:+.4f} CI[{ci_f[0]:+.4f},{ci_f[1]:+.4f}] | "
              f"d_rls={pk['d_rls']:+.4f} CI[{ci_r[0]:+.4f},{ci_r[1]:+.4f}]")
    print(f"\n[V8-2B] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
