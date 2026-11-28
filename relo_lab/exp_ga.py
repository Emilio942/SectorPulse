"""Evolutionary mutation loop: does J-selection drive generators into the
sweet-spot, or degenerate them toward the static limit?

Genome: (log mu, sigma) for SwitchedMaps + observation noise.
Fitness: J_emp = coverage * exp(-alpha * e_active), measured by the Re-Lo controller.
"""
import numpy as np, pandas as pd, sys, time
import multiprocessing as mp
Pool = lambda procs: mp.get_context('fork').Pool(procs)
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *

ALPHA = 4.0
CFG = dict(eta_gate=0.20, eta_drift=0.10, eps_stop=0.03)
PRIORS = tuple(SwitchedMaps.prior_fn(k) for k in range(3))
M, TAU = 3, 1

def fitness(args):
    log_mu, sigma, seed = args
    mu = float(np.exp(np.clip(log_mu, 0.0, 8.5)))
    sigma = float(np.clip(sigma, 0.0, 0.08))
    gen = SwitchedMaps(mean_dwell=mu, seed=9000 + seed)
    y, reg = gen.run(10000)
    if sigma > 0:
        y = add_noise(y, sigma, seed=9500 + seed)
    c = ReLoController(K=3, priors=PRIORS, m=M, tau=TAU, gamma_exc=1.0,
                       eta_gate=CFG['eta_gate'], eta_drift=CFG['eta_drift'],
                       eps_stop=CFG['eps_stop'], persist=True)
    r = c.run(y[5000:], reg[5000:])
    rho = r['tau_reg']/r['tau_exc'] if np.isfinite(r['tau_exc']) else 500.0
    j = J_empirical(r['coverage'], r['e_active'])
    return j, rho, mu, sigma

def eval_pop(pop):
    with Pool(10) as p:
        res = p.map(fitness, [(g[0], g[1], i % 20) for i, g in enumerate(pop)])
    return res

rng = np.random.default_rng(42)
pop = np.column_stack([rng.uniform(1.5, 6.0, 40), rng.uniform(0.0, 0.06, 40)])
hist = []
t0 = time.time()
NG = 25
for g in range(NG):
    res = eval_pop(pop)
    fits = np.array([r[0] for r in res])
    rhos = np.array([r[1] for r in res])
    order = np.argsort(-fits)
    elite = pop[order[:8]].copy()
    hist.append(dict(gen=g, fit_max=fits.max(), fit_mean=fits.mean(),
                     mu_med=np.exp(np.median(pop[:,0])), sigma_med=np.median(pop[:,1]),
                     rho_med=np.median(rhos)))
    # reproduction
    w = np.exp(3*(fits - fits.min())/(fits.max()-fits.min()+1e-12)); w /= w.sum()
    children = []
    for _ in range(40 - 8 - 6):
        i, j = rng.choice(40, 2, p=w, replace=False)
        a, b = pop[i].copy(), pop[j].copy()
        child = (a + b)/2 + rng.normal(0, [0.25, 0.012], 2)
        children.append(child)
    immigrants = np.column_stack([rng.uniform(1.5, 6.0, 6), rng.uniform(0.0, 0.06, 6)])
    pop = np.vstack([elite, np.array(children), immigrants])
    if g % 5 == 0 or g == NG-1:
        print(f"gen {g:3d} fit_max={fits.max():.4f} fit_mean={fits.mean():.4f} "
              f"mu_med={np.exp(np.median(pop[:,0])):8.1f} sig_med={np.median(pop[:,1]):.4f} "
              f"rho_med={np.median(rhos):7.1f} ({time.time()-t0:.0f}s)")

df = pd.DataFrame(hist)
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/ga_history.csv', index=False)
final = eval_pop(pop)
fits = np.array([r[0] for r in final]); rhos = np.array([r[1] for r in final])
mus = np.array([r[2] for r in final]); sigs = np.array([r[3] for r in final])
best = np.argmax(fits)
print(f"\nBEST genome: mu={mus[best]:.1f} sigma={sigs[best]:.4f} rho={rhos[best]:.1f} J={fits[best]:.4f}")
print(f"population medians: mu={np.median(mus):.1f} sigma={np.median(sigs):.4f} rho={np.median(rhos):.1f}")
