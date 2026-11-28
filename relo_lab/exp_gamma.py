"""Delta(rho) power-law exponent with bootstrap CI: finer mu grid, 4 seeds."""
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *
from exp_static4 import static_scores_oracle, prior_mats
ALPHA = 4.0

m, tau = 3, 1
priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
pmats = prior_mats(m, priors)
nfix_list = [16, 32, 64, 128, 256, 512, 1024]
thr_grid = [(0.14,0.08,0.02),(0.20,0.10,0.03),(0.25,0.12,0.04),(0.30,0.10,0.05),(0.40,0.20,0.06)]
mu_grid = [8, 12, 18, 26, 40, 60, 90, 140, 220, 350, 600, 1200]
rows = []
t0 = time.time()
for mu in mu_grid:
    for seed in range(4):
        gen = SwitchedMaps(mean_dwell=mu, seed=2000+seed)
        y, reg = gen.run(30000)
        y_tr, y_ev = y[:15000], y[15000:]
        st_tr = static_scores_oracle(y_tr, reg[:15000], nfix_list, pmats)
        n_best = max(nfix_list, key=lambda n: np.exp(-ALPHA*st_tr[n]))
        st_ev = static_scores_oracle(y_ev, reg[15000:], [n_best], pmats)
        stat = np.exp(-ALPHA*st_ev[n_best])
        best_j, best_cfg = -1, None
        for (eg, ed, es) in thr_grid:
            c = ReLoController(K=3, priors=priors, m=m, tau=tau, gamma_exc=1.0,
                               eps_stop=es, eta_drift=ed, eta_gate=eg, persist=True)
            r = c.run(y_tr, reg[:15000])
            j = r['coverage']*np.exp(-ALPHA*r['e_active'])
            if j > best_j: best_j, best_cfg = j, (eg, ed, es)
        c = ReLoController(K=3, priors=priors, m=m, tau=tau, gamma_exc=1.0,
                           eps_stop=best_cfg[2], eta_drift=best_cfg[1], eta_gate=best_cfg[0], persist=True)
        r = c.run(y_ev, reg[15000:])
        rho = r['tau_reg']/r['tau_exc'] if np.isfinite(r['tau_exc']) else np.inf
        rows.append(dict(mu=mu, seed=seed, rho=rho,
                         J_relo=r['coverage']*np.exp(-ALPHA*r['e_active']),
                         static=float(stat), delta=float(r['coverage']*np.exp(-ALPHA*r['e_active']))-float(stat)))
    print(f"mu={mu:5.0f} done ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/gamma_data.csv', index=False)
agg = df.groupby('mu').agg(rho=('rho','mean'), delta=('delta','mean')).reset_index()
x, y = np.log(agg.rho.values), np.log(agg.delta.values)
gamma, intercept = np.polyfit(x, y, 1)
resid = y - (intercept + gamma*x)
# bootstrap over seeds
rng = np.random.default_rng(0)
boots = []
for _ in range(2000):
    idx = []
    for mu in mu_grid:
        sub = df[df.mu==mu]
        idx += list(rng.choice(sub.index.values, len(sub), replace=True))
    b = df.loc[idx].groupby('mu').agg(rho=('rho','mean'), delta=('delta','mean'))
    bx, by = np.log(b.rho.values), np.log(b.delta.values)
    g, c0 = np.polyfit(bx, by, 1)
    boots.append(g)
boots = np.array(boots)
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"\ngamma = {gamma:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (bootstrap over seeds, B=2000)")
print(f"Delta(rho) = {np.exp(intercept):.3f} * rho^({gamma:.3f})")
print(agg.round(4).to_string(index=False))
