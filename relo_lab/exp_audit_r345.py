"""R3: causal controller landscape. R4: noise structure causal. R5: K-scaling causal."""
import numpy as np, pandas as pd, sys, time
import multiprocessing as mp
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core_v7 import *
from core_v7 import SwitchedMaps
ALPHA = 4.0
M, TAU = 3, 1

def r3_episode(args):
    ed, eg, seed = args
    gen = SwitchedMaps(mean_dwell=300., seed=6000+seed)
    y, reg = gen.run(26000)
    c = ReLoController(K=3, priors=tuple(SwitchedMaps.prior_fn(k) for k in range(3)),
                       m=M, tau=TAU, gamma_exc=1.0, eps_stop=0.04,
                       eta_drift=ed, eta_gate=eg, persist=True, n_max=4000)
    r = c.run(y[13000:], reg[13000:])
    return dict(eta_drift=ed, eta_gate=eg, seed=seed, J=r['coverage']*np.exp(-ALPHA*r['e_active']),
                cov=r['coverage'], e=r['e_active'],
                tau_exc=r['tau_exc'], thrash=r['thrash'], lockfails=r['lockfails'])

def r4_episode(args):
    noise, mode, seed = args
    gen = SwitchedLogistic(rs=(3.68, 3.81, 3.96), mean_dwell=150., seed=7000+seed)
    y, reg = gen.run(24000)
    if noise == 'white': y = add_noise(y, 0.02, seed=7500+seed)
    elif noise == 'ar1':
        rng = np.random.default_rng(7500+seed); w = rng.normal(0, 0.02, len(y))
        e = np.empty(len(y)); acc = 0.0
        for i in range(len(y)):
            acc = 0.9*acc + np.sqrt(1-0.81)*w[i]; e[i] = acc
        y = y + e
    else:
        rng = np.random.default_rng(7500+seed); m = rng.random(len(y)) < 0.02
        v = rng.uniform(0, 1, len(y)); v[~m] = 0.0; y = y + v
    kw = dict(persist=True, n_max=4000)
    if mode == 'fixed':
        c = ReLoController(K=3, priors=(3.68,3.81,3.96), m=M, tau=TAU, gamma_exc=1.0,
                           eps_stop=0.02, eta_drift=0.06, eta_gate=0.10, **kw)
    else:  # selfcal (causal online quantile calibration)
        c = ReLoController(K=3, priors=(3.68,3.81,3.96), m=M, tau=TAU, gamma_exc=1.0,
                           eps_stop=0.02, eta_drift=0.02, eta_gate=0.05,
                           selfcal=True, **kw)
    r = c.run(y[12000:], reg[12000:])
    return dict(noise=noise, mode=mode, seed=seed,
                J=r['coverage']*np.exp(-ALPHA*r['e_active']), cov=r['coverage'], e=r['e_active'])

L = lambda r: (lambda x, r=r: np.clip(r*x*(1-x), 1e-6, 1-1e-6))
S = lambda mu: (lambda x, mu=mu: np.clip(mu*np.sin(np.pi*x), 1e-6, 1-1e-6))
Tt = lambda a: (lambda x, a=a: np.clip(np.minimum(a*x, a*(1-x)), 1e-6, 1-1e-6))
VARIANT = {3:  [L(3.9), S(1.0), Tt(1.8)],
           6:  [L(3.9), S(1.0), Tt(1.8), L(3.6), Tt(1.6), S(0.99)],
           12: [L(3.9), S(1.0), Tt(1.8), L(3.6), Tt(1.6), S(0.99),
                L(3.72), L(3.82), Tt(1.7), S(0.97), L(3.66), Tt(1.9)]}

class GenSwitched:
    def __init__(self, funcs, mean_dwell, seed=0):
        self.funcs = funcs; self.K = len(funcs)
        self.mu = mean_dwell; self.rng = np.random.default_rng(seed)
    def run(self, T, x0=0.4123):
        rng = self.rng; y = np.empty(T); reg = np.empty(T, int)
        x = x0; k = rng.integers(self.K); n_left = rng.geometric(1.0/self.mu)
        for t in range(T):
            x = self.funcs[k](x)
            y[t] = x; reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + rng.integers(1, self.K)) % self.K
                n_left = rng.geometric(1.0/self.mu)
        return y, reg

def r5_episode(args):
    K, seed = args
    funcs = VARIANT[K]
    gen = GenSwitched(funcs, 90., seed=8000+seed)
    y, reg = gen.run(24000)
    c = ReLoController(K=K, priors=tuple(funcs), m=M, tau=TAU, gamma_exc=1.0,
                       eps_stop=0.03, eta_drift=0.10, eta_gate=0.20, persist=True, n_max=4000)
    r = c.run(y[12000:], reg[12000:])
    return dict(K=K, seed=seed, J=r['coverage']*np.exp(-ALPHA*r['e_active']),
                cov=r['coverage'], e=r['e_active'], tau_exc=r['tau_exc'],
                thrash=r['thrash'], lockfails=r['lockfails'])

if __name__ == '__main__':
    t0 = time.time()
    with mp.get_context('fork').Pool(12) as p:
        r3 = p.map(r3_episode, [(ed, eg, s) for ed in (0.03,0.05,0.08,0.12,0.20,0.35,0.55,0.85,1.30)
                                for eg in (0.10,0.20,0.35) for s in range(3)])
        r4 = p.map(r4_episode, [(n, m, s) for n in ('white','ar1','outliers')
                                for m in ('fixed','selfcal') for s in range(3)])
        r5 = p.map(r5_episode, [(K, s) for K in (3,6,12) for s in range(4)])
    df3 = pd.DataFrame(r3); df3.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/audit_r3_landscape.csv', index=False)
    piv = df3.groupby(['eta_drift','eta_gate']).J.mean().unstack()
    print("R3 causal landscape (J*):"); print(piv.round(4).to_string())
    b = df3.loc[df3.J.idxmax()]
    print(f"argmax: eta_drift={b['eta_drift']} eta_gate={b['eta_gate']} J={b['J']:.4f} cov={b['cov']:.3f} e={b['e']:.4f}")

    df4 = pd.DataFrame(r4); df4.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/audit_r4_noise.csv', index=False)
    print("\nR4 causal noise:"); print(df4.groupby(['noise','mode']).agg(J=('J','mean'), cov=('cov','mean'), e=('e','mean')).round(4).to_string())

    df5 = pd.DataFrame(r5); df5.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/audit_r5_kscale.csv', index=False)
    print("\nR5 causal K-scaling:"); print(df5.groupby('K').agg(J=('J','mean'), cov=('cov','mean'),
          e=('e','mean'), tau_exc=('tau_exc','mean'), lf=('lockfails','mean')).round(4).to_string())
    print(f"\nall done ({time.time()-t0:.0f}s)")
