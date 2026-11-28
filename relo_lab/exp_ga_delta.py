"""Mutation with Delta-fitness: does benchmark-generation selection push generators
toward the Re-Lo-relevant edge (rho ~ 1) instead of the static limit?"""
import numpy as np, pandas as pd, sys, time
import multiprocessing as mp
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

ALPHA = 4.0
M, TAU = 3, 1
PRIORS = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
NFIX = [64, 256, 1024]

def static_oracle_score(y, nfix_list, weight=25.0):
    X = embed(y, M, TAU); T = len(X)
    pmats = []
    for f in map(SwitchedMaps.prior_fn, range(3)):
        Xg, yg = prior_dataset(f, M, TAU, n=1500)
        Phi = poly_features(Xg)
        pmats.append((weight*(Phi.T@Phi)/len(yg), weight*(Phi.T@yg)/len(yg)))
    out = {}
    for nfix in nfix_list:
        half = nfix//2; errs = []
        for s in range(0, T-nfix-1, nfix):
            Xw = X[s:s+nfix]
            rw = np.zeros(3)  # oracle: majority regime unknown here -> use best prior
            best_e = np.inf
            for k in range(3):
                XtXp, Xtyp = pmats[k]
                Phi_tr = poly_features(Xw[:half]); y_tr = y[s+(M-1)*TAU+1:s+half+(M-1)*TAU+1]
                n = min(len(Phi_tr), len(y_tr))
                A = Phi_tr[:n].T@Phi_tr[:n] + XtXp + 1e-4*np.eye(len(XtXp)); A[-1,-1] -= 1e-4
                w = np.linalg.solve(A, Phi_tr[:n].T@y_tr[:n] + Xtyp)
                Phi_ev = poly_features(Xw[half:]); y_ev = y[s+half+(M-1)*TAU+1:s+nfix+(M-1)*TAU+1]
                nev = min(len(Phi_ev), len(y_ev))
                e = np.abs(y_ev[:nev] - Phi_ev[:nev]@w)/(np.abs(y_ev[:nev]) + 0.1)
                best_e = min(best_e, e.mean())
            errs.append(best_e)
        out[nfix] = float(np.exp(-ALPHA*np.mean(errs))) if errs else 0.0
    return max(out.values())

def fitness(args):
    log_mu, sigma, seed = args
    mu = float(np.exp(np.clip(log_mu, 1.0, 8.0)))
    sigma = float(np.clip(sigma, 0.0, 0.04))
    dls, rhos, mus, sgs = [], [], [], []
    for s in range(3):
        gen = SwitchedMaps(mean_dwell=mu, seed=17000+s)
        y, reg = gen.run(16000)
        if sigma > 0: y = add_noise(y, sigma, seed=18000+s)
        y_tr, y_ev = y[:8000], y[8000:]
        c = ReLoController(K=3, priors=PRIORS, m=M, tau=TAU, gamma_exc=1.0,
                           eps_stop=0.03, eta_drift=0.10, eta_gate=0.20, persist=True)
        r = c.run(y_ev, reg[8000:])
        j_relo = r['coverage'] * np.exp(-ALPHA*r['e_active'])
        rho = r['tau_reg']/r['tau_exc'] if np.isfinite(r['tau_exc']) else 400.
        st = static_oracle_score(y_tr, NFIX)
        dls.append(j_relo - st); rhos.append(rho); mus.append(mu); sgs.append(sigma)
    return float(np.mean(dls)), float(np.mean(rhos)), float(np.mean(mus)), float(np.mean(sgs))

def eval_pop(pop):
    with mp.get_context('fork').Pool(10) as p:
        return p.map(fitness, [(g[0], g[1], i % 12) for i, g in enumerate(pop)])

rng = np.random.default_rng(7)
pop = np.column_stack([rng.uniform(1.5, 7.0, 24), np.zeros(24)])
hist = []
t0 = time.time()
for g in range(12):
    res = eval_pop(pop)
    fits = np.array([r[0] for r in res]); rhos = np.array([r[1] for r in res])
    mus = np.array([r[2] for r in res]); sigs = np.array([r[3] for r in res])
    hist.append(dict(gen=g, fit_max=fits.max(), fit_mean=fits.mean(),
                     mu_med=np.median(mus), sig_med=np.median(sigs), rho_med=np.median(rhos)))
    order = np.argsort(-fits)
    elite = pop[order[:6]].copy()
    w = np.exp(3*(fits-fits.min())/(fits.max()-fits.min()+1e-12)); w /= w.sum()
    kids = []
    for _ in range(24-6-4):
        i, j = rng.choice(24, 2, p=w, replace=False)
        kids.append(np.array([(pop[i][0]+pop[j][0])/2 + rng.normal(0, 0.3), 0.0]))
    imm = np.column_stack([rng.uniform(1.5, 7.0, 4), np.zeros(4)])
    pop = np.vstack([elite, np.array(kids), imm])
    print(f"gen {g:2d} fit_max={fits.max():+.4f} fit_mean={fits.mean():+.4f} "
          f"mu_med={np.median(mus):7.1f} sig_med={np.median(sigs):.4f} rho_med={np.median(rhos):6.1f} ({time.time()-t0:.0f}s)")

df = pd.DataFrame(hist); df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/ga_delta.csv', index=False)
res = eval_pop(pop)
fits = np.array([r[0] for r in res]); rhos = np.array([r[1] for r in res]); mus = np.array([r[2] for r in res])
b = np.argmax(fits)
print(f"\nBEST: mu={mus[b]:.1f} rho={rhos[b]:.1f} delta={fits[b]:+.4f} | pop med: mu={np.median(mus):.1f} rho={np.median(rhos):.1f}")
