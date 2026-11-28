"""Noise-adaptive thresholds: does sigma-scaled calibration restore J alignment?"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

def calibrate_thresholds(y, base=(0.02, 0.06, 0.10)):
    """Robust noise estimate from successive differences + observed scale."""
    dy = np.diff(y)
    sigma_hat = 1.4826*np.median(np.abs(dy - np.median(dy)))/np.sqrt(2)
    scale = np.median(np.abs(y)) + 0.1
    rel = sigma_hat/scale
    eps  = max(base[0], 3.0*rel)
    edr  = max(base[1], 6.0*rel)
    egt  = max(base[2], 8.0*rel)
    return eps, edr, egt, rel

m, tau = 3, 1
rs = (3.45, 3.74, 3.95)
rows = []
for sigma in (0.0, 0.003, 0.008, 0.015, 0.03, 0.06):
    for mode in ('fixed', 'adaptive'):
        js, es, covs = [], [], []
        for seed in range(4):
            gen = SwitchedLogistic(rs=rs, mean_dwell=150., seed=1400+seed)
            y, reg = gen.run(24000)
            if sigma > 0: y = add_noise(y, sigma, seed=1500+seed)
            if mode == 'adaptive':
                eps, edr, egt, rel = calibrate_thresholds(y)
            else:
                eps, edr, egt = 0.02, 0.06, 0.10
            c = ReLoController(K=3, priors=rs, m=m, tau=tau, gamma_exc=1.0,
                               eps_stop=eps, eta_drift=edr, eta_gate=egt, persist=True)
            r = c.run(y[12000:], reg[12000:])
            js.append(J_empirical(r['coverage'], r['e_active']))
            es.append(r['e_active']); covs.append(r['coverage'])
        rows.append(dict(sigma=sigma, mode=mode, J=np.mean(js), e=np.mean(es), cov=np.mean(covs)))
    a = [r for r in rows if r['sigma']==sigma]
    print(f"sigma={sigma:5.3f}  fixed: J={a[0]['J']:.4f} cov={a[0]['cov']:.3f}  "
          f"adaptive: J={a[1]['J']:.4f} cov={a[1]['cov']:.3f}")
pd.DataFrame(rows).to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/adaptive_thresholds.csv', index=False)
