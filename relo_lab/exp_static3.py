"""Static vs Re-Lo, strong contrast, both tuned on a held-out train segment."""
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
thr_grid = [(0.10,0.06,0.02),(0.14,0.08,0.02),(0.20,0.10,0.03),(0.25,0.12,0.04),
            (0.30,0.15,0.04),(0.20,0.06,0.03),(0.30,0.10,0.05),(0.40,0.20,0.06)]
rows=[]
t0=time.time()
for mu in [8, 12, 18, 26, 40, 60, 90, 140, 220, 350, 600, 1200]:
    rho_v, jrelo_v, stat_v = [], [], []
    for seed in range(2):
        gen = SwitchedMaps(mean_dwell=mu, seed=500+seed)
        y, reg = gen.run(30000)
        y_tr, y_ev = y[:15000], y[15000:]
        # tune static Nfix on train
        st_tr = static_scores(y_tr, nfix_list)
        n_best = max(nfix_list, key=lambda n: np.exp(-ALPHA*st_tr[n]))
        st_ev = static_scores(y_ev, [n_best])
        stat_v.append(np.exp(-ALPHA*st_ev[n_best]))
        # tune Re-Lo thresholds on train
        best_j, best_cfg = -1, None
        for (eg, ed, es) in thr_grid:
            c = ReLoController(K=3, priors=priors, m=m, tau=tau, gamma_exc=1.0,
                               eps_stop=es, eta_drift=ed, eta_gate=eg, persist=True)
            r = c.run(y_tr, reg[:15000])
            j = J_empirical(r['coverage'], r['e_active'])
            if j > best_j: best_j, best_cfg = j, (eg, ed, es)
        c = ReLoController(K=3, priors=priors, m=m, tau=tau, gamma_exc=1.0,
                           eps_stop=best_cfg[2], eta_drift=best_cfg[1], eta_gate=best_cfg[0],
                           persist=True)
        r = c.run(y_ev, reg[15000:])
        rho = r['tau_reg']/r['tau_exc'] if np.isfinite(r['tau_exc']) else np.inf
        rho_v.append(rho); jrelo_v.append(J_empirical(r['coverage'], r['e_active']))
    rows.append(dict(mu=mu, rho=float(np.mean(rho_v)), J_relo=float(np.mean(jrelo_v)),
                     static=float(np.mean(stat_v)),
                     delta=float(np.mean(jrelo_v))-float(np.mean(stat_v))))
    print(f"mu={mu:5.0f} rho={np.mean(rho_v):9.2f} J_relo={np.mean(jrelo_v):.4f} "
          f"static={np.mean(stat_v):.4f} delta={rows[-1]['delta']:+.4f} ({time.time()-t0:.0f}s)")
pd.DataFrame(rows).to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/static_vs_relo_tuned.csv', index=False)
