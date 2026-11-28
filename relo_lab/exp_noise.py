"""Noise-philic excitation: tau_exc falls with observation noise while e_active rises."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *
m, tau = 3, 1
rs = (3.45, 3.74, 3.95)
rows=[]
for sigma in [0.0, 0.003, 0.008, 0.015, 0.03, 0.06]:
    for seed in range(3):
        gen = SwitchedLogistic(rs=rs, mean_dwell=150.0, seed=700+seed)
        y, reg = gen.run(22000)
        if sigma > 0: y = add_noise(y, sigma, seed=800+seed)
        ctrl = ReLoController(K=3, priors=rs, m=m, tau=tau, gamma_exc=1.0,
                              eps_stop=0.02, eta_drift=0.06, eta_gate=0.10, persist=True)
        res = ctrl.run(y[11000:], reg[11000:])
        rho = res['tau_reg']/res['tau_exc'] if np.isfinite(res['tau_exc']) else np.inf
        rows.append(dict(sigma=sigma, seed=seed, tau_exc=res['tau_exc'],
                         e_active=res['e_active'], coverage=res['coverage'],
                         J_emp=J_empirical(res['coverage'], res['e_active'])))
    print(f"sigma={sigma:5.3f} tau_exc={np.mean([r['tau_exc'] for r in rows if r['sigma']==sigma]):.1f} "
          f"e_active={np.mean([r['e_active'] for r in rows if r['sigma']==sigma]):.4f} "
          f"J_emp={np.mean([r['J_emp'] for r in rows if r['sigma']==sigma]):.4f}")
pd.DataFrame(rows).to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/noise_sweep.csv', index=False)
