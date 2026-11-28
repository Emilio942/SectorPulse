"""Static snap-test vs Re-Lo as a function of rho.

Static test: fixed-horizon window; train poly-ridge on first half of the window
(delay vectors), evaluate normalized error on second half. Score_static = exp(-alpha * e_eval).
Re-Lo score = J_emp = coverage * exp(-alpha * e_active) (same alpha).
Advantage Delta(rho) = J_ReLo - Score_static(best over Nfix in-stream).
"""
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

ALPHA = 4.0

def static_scores(y, reg, nfix_list):
    m, tau = 3, 1
    X = embed(y, m, tau)
    T = len(X)
    out = {}
    for nfix in nfix_list:
        half = nfix//2
        errs = []
        for s in range(0, T - nfix - 1, nfix):
            Xw = X[s:s+nfix]
            Phi_tr = poly_features(Xw[:half])
            y_tr = y[s + (m-1)*tau + 1: s + half + (m-1)*tau + 1]
            n = min(len(Phi_tr), len(y_tr))
            A = Phi_tr[:n].T @ Phi_tr[:n] + 1e-4*np.eye(Phi_tr.shape[1]); A[-1,-1] -= 1e-4
            w = np.linalg.solve(A, Phi_tr[:n].T @ y_tr[:n])
            Phi_ev = poly_features(Xw[half:])
            y_ev = y[s + half + (m-1)*tau + 1: s + nfix + (m-1)*tau + 1]
            nev = min(len(Phi_ev), len(y_ev))
            pred = Phi_ev[:nev] @ w
            e = np.abs(y_ev[:nev] - pred)/(np.abs(y_ev[:nev]) + 0.1)
            errs.append(e.mean())
        out[nfix] = float(np.mean(errs)) if errs else np.nan
    return out

m, tau = 3, 1
rs = (3.45, 3.74, 3.95)
nfix_list = [16, 32, 64, 128, 256, 512, 1024, 2048]
rows = []
t0 = time.time()
for mu in [8, 12, 18, 26, 40, 60, 90, 140, 220, 350, 600]:
    relo_Js, rhos = [], []
    stats = {n: [] for n in nfix_list}
    for seed in range(3):
        gen = SwitchedLogistic(rs=rs, mean_dwell=mu, seed=300+seed)
        y, reg = gen.run(36000)
        y_tr, y_ev = y[:18000], y[18000:]
        ctrl = ReLoController(K=3, priors=rs, m=m, tau=tau, gamma_exc=1.0,
                              eps_stop=0.02, eta_drift=0.06, eta_gate=0.10, persist=True)
        res = ctrl.run(y_ev, reg[18000:])
        rho = res['tau_reg']/res['tau_exc'] if np.isfinite(res['tau_exc']) else np.inf
        rhos.append(rho)
        relo_Js.append(J_empirical(res['coverage'], res['e_active']))
        st = static_scores(y_tr, reg[:18000], nfix_list)   # tune Nfix on train segment
        for n in nfix_list:
            stats[n].append(np.exp(-ALPHA*st[n]))
    best_static = np.mean([max(v) for v in zip(*[stats[n] for n in nfix_list])])
    rows.append(dict(mu=mu, rho=float(np.mean(rhos)), J_relo=float(np.mean(relo_Js)),
                     static_best=best_static, delta=float(np.mean(relo_Js) - best_static)))
    print(f"mu={mu:5.0f} rho={np.mean(rhos):8.2f} J_relo={np.mean(relo_Js):.4f} "
          f"static_best={best_static:.4f} delta={np.mean(relo_Js)-best_static:+.4f} ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/static_vs_relo.csv', index=False)
