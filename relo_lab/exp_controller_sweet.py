"""Controller-space sweet-spot: J_tilde vs (eta_gate, eta_drift) at fixed generator.

Prediction: interior optimum exists in controller space (not generator space):
- too-small eta_drift -> false aborts inside regimes -> coverage loss
- too-large eta_drift -> long mis-lock episodes at switches -> e_active growth
J_tilde = exp(-1/rho) * exp(-alpha*e_active), frozen-lock (verification) semantics.
"""
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

ALPHA = 4.0
m, tau = 3, 1
priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
eta_drift_grid = [0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50]
eta_gate_grid  = [0.14, 0.20, 0.30]
rows = []
t0 = time.time()
for mu in (90., 300.):
    for ed in eta_drift_grid:
        for eg in eta_gate_grid:
            js, es, covs, rhos = [], [], [], []
            for seed in range(3):
                gen = SwitchedMaps(mean_dwell=mu, seed=1100+seed)
                y, reg = gen.run(26000)
                c = ReLoController(K=3, priors=priors, m=m, tau=tau, gamma_exc=1.0,
                                   eps_stop=0.04, eta_drift=ed, eta_gate=eg,
                                   persist=True, adapt_in_lock=False, n_max=4000)
                r = c.run(y[13000:], reg[13000:])
                rho = r['tau_reg']/r['tau_exc'] if np.isfinite(r['tau_exc']) else 400.
                js.append(np.exp(-1/max(rho,0.3)) * np.exp(-ALPHA*r['e_active']))
                es.append(r['e_active']); covs.append(r['coverage']); rhos.append(rho)
            rows.append(dict(mu=mu, eta_drift=ed, eta_gate=eg, J_t=np.mean(js),
                             e=np.mean(es), cov=np.mean(covs), rho=np.mean(rhos)))
    print(f"mu={mu} done ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/controller_sweet.csv', index=False)
for mu in (90., 300.):
    sub = df[df.mu==mu]
    piv = sub.pivot(index='eta_drift', columns='eta_gate', values='J_t')
    best = sub.loc[sub.J_t.idxmax()]
    print(f"\nmu={mu}  J_t landscape (rows=eta_drift, cols=eta_gate):")
    print(piv.round(4).to_string())
    print(f"argmax: eta_drift={best.eta_drift} eta_gate={best.eta_gate} J_t={best.J_t:.4f} "
          f"(e={best.e:.4f}, cov={best.cov:.3f}, rho={best.rho:.1f})")
    # interior or boundary?
    ed_vals = sorted(eta_drift_grid)
    at_best = sub[np.isclose(sub.eta_gate, best.eta_gate)].sort_values('eta_drift')
    print("eta_drift profile at best eta_gate:", dict(zip(at_best.eta_drift.round(3), at_best.J_t.round(4))))
