import numpy as np, pandas as pd, sys, time
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

m, tau = 3, 1
rs = (3.45, 3.74, 3.95)
rows = []
t0 = time.time()
for mu in [4, 6, 8, 12, 18, 26, 40, 60, 90, 140, 220, 350, 600, 1200, 3000]:
    for persist in (True, False):
        for seed in range(4):
            gen = SwitchedLogistic(rs=rs, mean_dwell=mu, seed=100+seed)
            y, reg = gen.run(26000)
            ctrl = ReLoController(K=3, priors=rs, m=m, tau=tau, gamma_exc=1.0,
                                  eps_stop=0.02, eta_drift=0.06, eta_gate=0.10,
                                  persist=persist)
            res = ctrl.run(y[13000:], reg[13000:])
            rho = res['tau_reg']/res['tau_exc'] if np.isfinite(res['tau_exc']) else np.inf
            rows.append(dict(mu=mu, persist=persist, seed=seed,
                             rho=rho, coverage=res['coverage'], e_active=res['e_active'],
                             J_closed=J_closed(rho, res['e_active']),
                             J_emp=J_empirical(res['coverage'], res['e_active']),
                             thrash_frac=res['thrash']/max(res['cycles'],1),
                             tau_exc=res['tau_exc'], tau_reg=res['tau_reg']))
    print(f"mu={mu:6.0f} done ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/rho_sweep.csv', index=False)
agg = df.groupby(['persist','mu']).agg(
    rho=('rho','mean'), cov=('coverage','mean'), e=('e_active','mean'),
    Jc=('J_closed','mean'), Je=('J_emp','mean'), thr=('thrash_frac','mean')).reset_index()
print(agg.round(4).to_string())
