"""Static vs Re-Lo on the strong-contrast family (SwitchedMaps)."""
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

ALPHA = 4.0

def static_scores(y, nfix_list):
    m, tau = 3, 1
    X = embed(y, m, tau); T=len(X); out={}
    for nfix in nfix_list:
        half=nfix//2; errs=[]
        for s in range(0, T-nfix-1, nfix):
            Xw=X[s:s+nfix]
            Phi_tr=poly_features(Xw[:half]); y_tr=y[s+(m-1)*tau+1:s+half+(m-1)*tau+1]
            n=min(len(Phi_tr),len(y_tr))
            A=Phi_tr[:n].T@Phi_tr[:n]+1e-4*np.eye(Phi_tr.shape[1]); A[-1,-1]-=1e-4
            w=np.linalg.solve(A,Phi_tr[:n].T@y_tr[:n])
            Phi_ev=poly_features(Xw[half:]); y_ev=y[s+half+(m-1)*tau+1:s+nfix+(m-1)*tau+1]
            nev=min(len(Phi_ev),len(y_ev))
            e=np.abs(y_ev[:nev]-Phi_ev[:nev]@w)/(np.abs(y_ev[:nev])+0.1)
            errs.append(e.mean())
        out[nfix]=float(np.mean(errs)) if errs else np.nan
    return out

m, tau = 3, 1
priors = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
nfix_list = [16, 32, 64, 128, 256, 512, 1024]
rows = []
t0=time.time()
for mu in [8, 12, 18, 26, 40, 60, 90, 140, 220, 350, 600, 1200]:
    relo_Js, rhos, e_act = [], [], []
    per_nfix = {n: [] for n in nfix_list}
    for seed in range(3):
        gen = SwitchedMaps(mean_dwell=mu, seed=400+seed)
        y, reg = gen.run(36000)
        y_tr, y_ev = y[:18000], y[18000:]
        ctrl = ReLoController(K=3, priors=priors, m=m, tau=tau, gamma_exc=1.0,
                              eps_stop=0.02, eta_drift=0.06, eta_gate=0.14, persist=True)
        res = ctrl.run(y_ev, reg[18000:])
        rho = res['tau_reg']/res['tau_exc'] if np.isfinite(res['tau_exc']) else np.inf
        rhos.append(rho); e_act.append(res['e_active'])
        relo_Js.append(J_empirical(res['coverage'], res['e_active']))
        st = static_scores(y_tr, nfix_list)
        for n in nfix_list: per_nfix[n].append(np.exp(-ALPHA*st[n]))
    best_static = np.mean([max(v) for v in zip(*[per_nfix[n] for n in nfix_list])])
    rows.append(dict(mu=mu, rho=float(np.mean(rhos)), J_relo=float(np.mean(relo_Js)),
                     e_active=float(np.mean(e_act)), static_best=best_static,
                     delta=float(np.mean(relo_Js))-best_static))
    print(f"mu={mu:5.0f} rho={np.mean(rhos):8.2f} J_relo={np.mean(relo_Js):.4f} "
          f"static_best={best_static:.4f} delta={np.mean(relo_Js)-best_static:+.4f} ({time.time()-t0:.0f}s)")
pd.DataFrame(rows).to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/static_vs_relo_strong.csv', index=False)
