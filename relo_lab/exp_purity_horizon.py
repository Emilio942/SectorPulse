"""E2: Does sector purity matter at multi-step horizons?

Prediction (Lyapunov amplification): cross-regime model error kappa amplifies as
kappa_h ~ kappa * e^{lambda_1 * h} until saturation at O(1). Hence purity is
worthless at h=1 for low-contrast families (Cycle 6005) but becomes valuable for
h >~ ln(1/kappa)/lambda_1 (~ 8 for kappa=0.03, lambda=0.45).
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

M, TAU = 3, 1

def train_poly(Xs, ys, lam=1e-4):
    Phi = poly_features(Xs)
    D = Phi.shape[1]
    A = Phi.T@Phi + lam*np.eye(D); A[-1,-1] -= lam
    return np.linalg.solve(A, Phi.T@ys)

def rollout(w, x0, h):
    """Domain-aware iteration: predictions projected back into [0,1] (bounded-map prior)."""
    x = x0.copy(); out = np.empty(h)
    Phi = poly_features(x[None, :])[0]
    for k in range(h):
        yh = float(np.clip(w @ Phi, 0.001, 0.999))
        out[k] = yh
        x = np.array([yh, x[0], x[1]])
        Phi = poly_features(x[None, :])[0]
    return out

H = 16
results = []
for fam in ('lowcontrast', 'maps'):
    if fam == 'lowcontrast':
        maps = [lambda x, r=r: np.clip(r*x*(1-x), 1e-6, 1-1e-6) for r in (3.45, 3.74, 3.95)]
        name_r = (3.45, 3.74, 3.95)
    else:
        maps = list(SwitchedMaps.FUNCS)
        name_r = ('log3.9', 'sine1.0', 'tent1.8')
    K = len(maps)
    # per-regime oracle models: train on dedicated single-regime streams
    Ws = []
    for k in range(K):
        x = 0.4123; xs = np.empty(3000+M*TAU); ys = []
        for i in range(len(xs)):
            xs[i] = x; x = maps[k](x)
        X = embed(xs, M, TAU); yn = xs[M*TAU:]
        n = min(len(X), len(yn))
        Ws.append(train_poly(X[:n], yn[:n]))
    # global model: trained on switched stream (mu=60)
    gen = SwitchedMaps.__new__(SwitchedMaps) if fam=='maps' else None
    if fam == 'maps':
        g = SwitchedMaps(mean_dwell=60., seed=3000)
        y_tr, _ = g.run(14000)
    else:
        g = SwitchedLogistic(rs=name_r, mean_dwell=60., seed=3000)
        y_tr, _ = g.run(14000)
    Xg = embed(y_tr, M, TAU); yg = y_tr[M*TAU:]
    n = min(len(Xg), len(yg))
    Wglob = train_poly(Xg[:n], yg[:n])
    # evaluation stream
    if fam == 'maps':
        g = SwitchedMaps(mean_dwell=60., seed=3100)
    else:
        g = SwitchedLogistic(rs=name_r, mean_dwell=60., seed=3100)
    y_ev, reg = g.run(8000)
    X = embed(y_ev, M, TAU)
    starts = np.arange(0, len(X)-H-1, 12)
    for h in (1, 2, 3, 4, 6, 8, 12, 16):
        errs_g = []; errs_o = []; errs_w = []
        for s in starts:
            x0 = X[s]
            truth = y_ev[s+(M-1)*TAU+1 : s+(M-1)*TAU+1+h]
            r_true = reg[s+(M-1)*TAU]
            eg = rollout(Wglob, x0, h)
            eo = rollout(Ws[r_true], x0, h)
            ew = rollout(Ws[(r_true+1)%K], x0, h)
            nn = np.abs(truth)+0.1
            errs_g.append(np.abs(eg-truth[:len(eg)])/nn[:len(eg)])
            errs_o.append(np.abs(eo-truth[:len(eo)])/nn[:len(eo)])
            errs_w.append(np.abs(ew-truth[:len(ew)])/nn[:len(ew)])
        results.append(dict(fam=fam, h=h, e_global=float(np.mean(errs_g)),
                            e_oracle=float(np.mean(errs_o)),
                            e_wrong=float(np.mean(errs_w))))
    print(fam, "done")

df = pd.DataFrame(results)
df['purity_gain'] = (df.e_global - df.e_oracle)/df.e_global
df['wrong_cost'] = (df.e_wrong - df.e_oracle)/df.e_oracle
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/purity_horizon.csv', index=False)
for fam in df.fam.unique():
    print(f"\n=== {fam} ===")
    print(df[df.fam==fam][['h','e_global','e_oracle','e_wrong','purity_gain','wrong_cost']].round(4).to_string(index=False))
