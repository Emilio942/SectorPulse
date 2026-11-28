"""Warm-restart identification: tau_exc^cold (cycle 0) vs tau_exc^warm (cycles >= 1)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *
m, tau = 3, 1
rs = (3.45, 3.74, 3.95)
rows = []
for mu in (30., 60., 120., 300., 900.):
    for seed in range(4):
        gen = SwitchedLogistic(rs=rs, mean_dwell=mu, seed=1300+seed)
        y, reg = gen.run(30000)
        c = ReLoController(K=3, priors=rs, m=m, tau=tau, gamma_exc=1.0,
                           eps_stop=0.02, eta_drift=0.06, eta_gate=0.10, persist=True)
        r = c.run(y[15000:], reg[15000:])
        lt = np.array(r['lock_times']); lc = np.array(r['lock_cycles'])
        cold = lt[lc == 0]; warm = lt[lc >= 1]
        if len(warm) == 0: continue
        rows.append(dict(mu=mu, seed=seed,
                         cold=float(np.mean(cold)) if len(cold) else np.nan,
                         warm=float(np.mean(warm)),
                         n_cold=len(cold), n_warm=len(warm),
                         tau_reg=r['tau_reg']))
df = pd.DataFrame(rows)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/warm_start.csv', index=False)
agg = df.groupby('mu').agg(cold=('cold','mean'), warm=('warm','mean'), tau_reg=('tau_reg','mean'))
agg['rho_cold'] = agg.tau_reg/agg.cold
agg['rho_warm'] = agg.tau_reg/agg.warm
agg['speedup'] = agg.cold/agg.warm
print(agg.round(2).to_string())
