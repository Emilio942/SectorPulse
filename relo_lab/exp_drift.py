"""Drift coupling: staleness error e_active vs rho for drifting generators."""
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

m, tau = 3, 1
rows = []
t0 = time.time()
r_lo, r_hi = 3.55, 3.97
span = r_hi - r_lo
band_centers = (r_lo + span*(np.arange(3)+0.5)/3).round(4)
for d in [3.2e-3, 1.6e-3, 8e-4, 4e-4, 2e-4, 1e-4, 5e-5]:
    for freeze in (True, False):
        for seed in range(3):
            gen = DriftingLogistic(r_lo=r_lo, r_hi=r_hi, drift=d, seed=200+seed)
            y, reg = gen.run(26000)
            ctrl = ReLoController(K=3, priors=tuple(band_centers), m=m, tau=tau,
                                  gamma_exc=1.0, eps_stop=0.02, eta_drift=0.09,
                                  eta_gate=0.14, n_max=3000, persist=True,
                                  adapt_in_lock=not freeze)
            res = ctrl.run(y[13000:], reg[13000:])
            rho = res['tau_reg']/res['tau_exc'] if np.isfinite(res['tau_exc']) else np.inf
            rows.append(dict(drift=d, freeze=freeze, seed=seed, rho=rho,
                             tau_reg=res['tau_reg'], tau_exc=res['tau_exc'],
                             coverage=res['coverage'], e_active=res['e_active'],
                             J_closed=J_closed(rho, res['e_active']),
                             J_emp=J_empirical(res['coverage'], res['e_active'])))
    print(f"drift={d:.1e} done ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/drift_sweep.csv', index=False)
agg = df[df.rho.notna()].groupby(['freeze','drift']).agg(
    rho=('rho','mean'), cov=('coverage','mean'), e=('e_active','mean'),
    Jc=('J_closed','mean'), Je=('J_emp','mean')).reset_index()
print(agg.round(4).to_string())
