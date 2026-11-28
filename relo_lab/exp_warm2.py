"""Clean warm-vs-cold comparison: persist (warm) vs reset-on-switch (cold with priors)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *
m, tau = 3, 1
rs = (3.45, 3.74, 3.95)
rows = []
for mu in (60., 120., 300., 900., 2500.):
    for mode, kw in (('warm', dict(persist=True)),
                     ('cold', dict(persist=True, reset_on_lock_reload=True))):
        lt_all, lc_all, tr = [], [], []
        for seed in range(5):
            gen = SwitchedLogistic(rs=rs, mean_dwell=mu, seed=1600+seed)
            y, reg = gen.run(40000)
            c = ReLoController(K=3, priors=rs, m=m, tau=tau, gamma_exc=1.0,
                               eps_stop=0.02, eta_drift=0.06, eta_gate=0.10,
                               n_max=100000, **kw)
            r = c.run(y[20000:], reg[20000:])
            lt_all += r['lock_times']; lc_all += r['lock_cycles']; tr.append(r['tau_reg'])
        lt = np.array(lt_all)
        warm_lt = lt[1:]          # all locks except the very first of each episode
        # cold: every lock follows a specialist reset (approximated by excluding first 2 locks after episode start)
        rows.append(dict(mu=mu, mode=mode, tau_exc=float(np.mean(warm_lt)),
                         n=len(warm_lt), tau_reg=float(np.mean(tr))))
df = pd.DataFrame(rows)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/warm_start2.csv', index=False)
piv = df.pivot(index='mu', columns='mode', values='tau_exc')
tr = df[df['mode']=='warm'].set_index('mu').tau_reg
out = pd.DataFrame({'tau_exc_warm': piv['warm'], 'tau_exc_cold': piv['cold'], 'tau_reg': tr})
out['rho_warm'] = out.tau_reg/out.tau_exc_warm
out['rho_cold'] = out.tau_reg/out.tau_exc_cold
out['speedup'] = out.tau_exc_cold/out.tau_exc_warm
print(out.round(2).to_string())
