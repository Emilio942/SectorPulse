"""R1: causal rho-sweep (persist variants). R2: symmetric causal Delta(rho)."""
import numpy as np, pandas as pd, sys, time
import multiprocessing as mp
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core_v7 import *
ALPHA = 4.0
M, TAU = 3, 1
RS = (3.68, 3.81, 3.96)

def r1_episode(args):
    mu, persist, seed = args
    gen = SwitchedLogistic(rs=RS, mean_dwell=mu, seed=4000+seed)
    y, reg = gen.run(26000)
    c = ReLoController(K=3, priors=RS, m=M, tau=TAU, gamma_exc=1.0,
                       eps_stop=0.02, eta_drift=0.06, eta_gate=0.10,
                       persist=persist, n_max=4000)
    r = c.run(y[13000:], reg[13000:])
    rho = r['tau_reg']/r['tau_exc'] if np.isfinite(r['tau_exc']) else np.inf
    return dict(mu=mu, persist=persist, seed=seed, rho=rho, coverage=r['coverage'],
                e_active=r['e_active'], tau_exc=r['tau_exc'], tau_reg=r['tau_reg'],
                thrash=r['thrash'], lockfails=r['lockfails'], expiries=r['expiries'],
                J=J_empirical(r['coverage'], r['e_active']))

def static_score(y_eval, weight=25.0):
    """Causal static baseline: per-window affine-poly model with SAME prior data,
    evaluated over the full eval segment (one-step-ahead, coverage=1)."""
    nfix = 256; half = nfix//2
    pmats = []
    for r in RS:
        f = (lambda g, r=r: np.clip(r*g*(1-g), 1e-6, 1-1e-6))
        Xg, yg = prior_dataset(f, M, TAU, n=1500)
        Phi = poly_features(Xg)
        pmats.append((weight*(Phi.T@Phi)/len(yg), weight*(Phi.T@yg)/len(yg)))
    X = embed(y_eval, M, TAU); T = len(X)
    D = M + M*(M+1)//2 + 1
    errs = []
    for s in range(0, T-nfix-1, nfix):
        Xw = X[s:s+nfix]
        Phi_tr = poly_features(Xw[:half]); y_tr = y_eval[s+(M-1)*TAU+1:s+half+(M-1)*TAU+1]
        n = min(len(Phi_tr), len(y_tr))
        # best prior is chosen causally: from the TRAIN half residuals
        best_e, best_pm = np.inf, pmats[0]
        for pm in pmats:
            XtXp, Xtyp = pm
            A = Phi_tr[:n].T@Phi_tr[:n] + XtXp + 1e-4*np.eye(D); A[-1,-1] -= 1e-4
            w = np.linalg.solve(A, Phi_tr[:n].T@y_tr[:n] + Xtyp)
            e = np.abs(y_tr[:n] - Phi_tr[:n]@w)/(np.abs(y_tr[:n])+0.1)
            if e.mean() < best_e: best_e, best_pm = e.mean(), pm
        XtXp, Xtyp = best_pm
        A = Phi_tr[:n].T@Phi_tr[:n] + XtXp + 1e-4*np.eye(D); A[-1,-1] -= 1e-4
        w = np.linalg.solve(A, Phi_tr[:n].T@y_tr[:n] + Xtyp)
        Phi_ev = poly_features(Xw[half:]); y_ev = y_eval[s+half+(M-1)*TAU+1:s+nfix+(M-1)*TAU+1]
        nev = min(len(Phi_ev), len(y_ev))
        e = np.abs(y_ev[:nev] - Phi_ev[:nev]@w)/(np.abs(y_ev[:nev]) + 0.1)
        errs.append(e.mean())
    return float(np.mean(errs)) if errs else np.nan

def r2_episode(args):
    mu, seed = args
    gen = SwitchedLogistic(rs=RS, mean_dwell=mu, seed=5000+seed)
    y, reg = gen.run(30000)
    y_ev = y[15000:]; reg_ev = reg[15000:]
    c = ReLoController(K=3, priors=RS, m=M, tau=TAU, gamma_exc=1.0,
                       eps_stop=0.02, eta_drift=0.06, eta_gate=0.10, persist=True, n_max=4000)
    r = c.run(y_ev, reg_ev)
    rho = r['tau_reg']/r['tau_exc'] if np.isfinite(r['tau_exc']) else np.inf
    j_relo = r['coverage']*np.exp(-ALPHA*r['e_active'])
    st = static_score(y_ev)
    return dict(mu=mu, seed=seed, rho=rho, J_relo=j_relo, static=float(np.exp(-ALPHA*st)),
                delta=j_relo - float(np.exp(-ALPHA*st)))

if __name__ == '__main__':
    t0 = time.time()
    # R1
    tasks = [(mu, p, s) for mu in (4,6,8,12,18,26,40,60,90,140,220,350,600,1200,3000)
             for p in (True, False) for s in range(4)]
    with mp.get_context('fork').Pool(12) as p:
        r1 = p.map(r1_episode, tasks)
    df1 = pd.DataFrame(r1); df1.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/audit_r1_rho.csv', index=False)
    agg1 = df1.groupby(['persist','mu']).agg(rho=('rho','mean'), cov=('coverage','mean'),
             e=('e_active','mean'), J=('J','mean'), lf=('lockfails','mean')).reset_index()
    print("R1 causal rho-sweep:"); print(agg1.round(4).to_string(index=False))
    print(f"R1 done ({time.time()-t0:.0f}s)")

    # R2
    tasks2 = [(mu, s) for mu in (8,12,18,26,40,60,90,140,220,350,600,1200) for s in range(3)]
    with mp.get_context('fork').Pool(12) as p:
        r2 = p.map(r2_episode, tasks2)
    df2 = pd.DataFrame(r2); df2.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/audit_r2_delta.csv', index=False)
    agg2 = df2.groupby('mu').agg(rho=('rho','mean'), J_relo=('J_relo','mean'),
             static=('static','mean'), delta=('delta','mean')).reset_index()
    print("\nR2 symmetric causal Delta(rho):"); print(agg2.round(4).to_string(index=False))
    x, yv = np.log(agg2.rho.values), np.log(np.maximum(agg2.delta.values, 1e-6))
    keep = np.isfinite(x) & np.isfinite(yv)
    g, c0 = np.polyfit(x[keep], yv[keep], 1)
    print(f"power-law fit: delta = {np.exp(c0):.3f} * rho^({g:.3f})")
    print(f"R2 done ({time.time()-t0:.0f}s)")
