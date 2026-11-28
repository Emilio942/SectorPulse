"""E3 (contrast sweep), E4 (noise structure), E5 (K scaling + unknown regime)."""
import numpy as np, pandas as pd, sys, time
sys.path.insert(0, '/home/emilio/Documents/ai/SectorPulse/relo_lab')
from core import *
from exp_purity_horizon import train_poly, rollout
M, TAU = 3, 1
t0 = time.time()

# ---------------- generic switched generator ----------------
class GenSwitched:
    def __init__(self, funcs, mean_dwell, seed=0):
        self.funcs = funcs; self.K = len(funcs)
        self.mu = mean_dwell; self.rng = np.random.default_rng(seed)
    def run(self, T, x0=0.4123):
        rng = self.rng; y = np.empty(T); reg = np.empty(T, int)
        x = x0; k = rng.integers(self.K); n_left = rng.geometric(1.0/self.mu)
        for t in range(T):
            x = np.clip(self.funcs[k](x), 1e-6, 1-1e-6)
            y[t] = x; reg[t] = k
            n_left -= 1
            if n_left <= 0:
                k = (k + rng.integers(1, self.K)) % self.K
                n_left = rng.geometric(1.0/self.mu)
        return y, reg

L = lambda r: (lambda x, r=r: np.clip(r*x*(1-x), 1e-6, 1-1e-6))
S = lambda mu: (lambda x, mu=mu: np.clip(mu*np.sin(np.pi*x), 1e-6, 1-1e-6))
Tt = lambda a: (lambda x, a=a: np.clip(np.minimum(a*x, a*(1-x)), 1e-6, 1-1e-6))

# ---------------- E3: contrast sweep ----------------
rows = []
for s in (0.06, 0.12, 0.24, 0.42):
    rs = (3.78-s/2, 3.78, 3.78+s/2)
    maps = [L(r) for r in rs]
    # analytic kappa: mean attractor disagreement
    g = np.linspace(0.02, 0.98, 2001)
    kap = np.mean([np.abs(maps[0](g)-maps[1](g))/(maps[0](g)+0.1)])/1.0
    kap = float(np.mean(np.abs(maps[0](g)-maps[1](g))/(maps[0](g)+0.1)))
    # purity at h=1 and h=8
    gen = GenSwitched(maps, 60., seed=3200)
    y_tr, _ = gen.run(14000)
    Xg = embed(y_tr, M, TAU); yg = y_tr[M*TAU:]; n=min(len(Xg), len(yg))
    Ws = []
    for k in range(3):
        x=0.4123; xs=np.empty(3000+M*TAU)
        for i in range(len(xs)): xs[i]=x; x=maps[k](x)
        X=embed(xs,M,TAU); yn=xs[M*TAU:]; m_=min(len(X),len(yn))
        Ws.append(train_poly(X[:m_], yn[:m_]))
    Wglob = train_poly(Xg[:n], yg[:n])
    gen2 = GenSwitched(maps, 60., seed=3300)
    y_ev, reg = gen2.run(8000)
    X = embed(y_ev, M, TAU)
    starts = np.arange(0, len(X)-17, 12)
    for h in (1, 8):
        eg_l=[]; eo_l=[]
        for st in starts:
            x0=X[st]; truth = y_ev[st+(M-1)*TAU+1:st+(M-1)*TAU+1+h]
            r_true = reg[st+(M-1)*TAU]
            eg_l.append(np.abs(rollout(Wglob,x0,h)-truth)/(np.abs(truth)+0.1))
            eo_l.append(np.abs(rollout(Ws[r_true],x0,h)-truth)/(np.abs(truth)+0.1))
        egl, eol = float(np.mean(eg_l)), float(np.mean(eo_l))
        rows.append(dict(exp='E3', s=s, kappa=kap, h=h, purity_gain=(egl-eol)/egl, e_global=egl, e_oracle=eol))
    print(f"E3 s={s} kappa={kap:.4f} done ({time.time()-t0:.0f}s)")

# ---------------- E4: noise structure ----------------
def ar1(n, sigma, phi=0.9, seed=0):
    rng = np.random.default_rng(seed); w = rng.normal(0, sigma, n)
    e = np.empty(n); acc = 0.0
    for i in range(n):
        acc = phi*acc + np.sqrt(1-phi*phi)*w[i]; e[i] = acc
    return e
def outliers(n, p=0.02, seed=0):
    rng = np.random.default_rng(seed); m = rng.random(n) < p
    v = rng.uniform(0, 1, n); v[~m] = 0.0
    return v

def mad_thresholds(y, base=(0.02,0.06,0.10)):
    dy = np.diff(y); sig = 1.4826*np.median(np.abs(dy-np.median(dy)))/np.sqrt(2)
    rel = sig/(np.median(np.abs(y))+0.1)
    return max(base[0],3*rel), max(base[1],6*rel), max(base[2],8*rel)

for noise in ('white','ar1','outliers'):
    for mode in ('fixed','adaptive'):
        js=[]; covs=[]; es=[]
        for seed in range(3):
            gen = SwitchedLogistic(rs=(3.45,3.74,3.95), mean_dwell=150., seed=3400+seed)
            y, reg = gen.run(24000)
            if noise=='white': y = add_noise(y, 0.02, seed=3500+seed)
            elif noise=='ar1': y = y + ar1(len(y), 0.02, seed=3500+seed)
            else: y = y + outliers(len(y), 0.02, seed=3500+seed)
            eps, edr, egt = mad_thresholds(y) if mode=='adaptive' else (0.02,0.06,0.10)
            c = ReLoController(K=3, priors=(3.45,3.74,3.95), m=M, tau=TAU, gamma_exc=1.0,
                               eps_stop=eps, eta_drift=edr, eta_gate=egt, persist=True)
            r = c.run(y[12000:], reg[12000:])
            js.append(J_empirical(r['coverage'], r['e_active'])); covs.append(r['coverage']); es.append(r['e_active'])
        rows.append(dict(exp='E4', noise=noise, mode=mode, J=float(np.mean(js)),
                         cov=float(np.mean(covs)), e=float(np.mean(es))))
        print(f"E4 {noise}/{mode} J={np.mean(js):.4f} done ({time.time()-t0:.0f}s)")

# ---------------- E5: K scaling + unknown regime ----------------
variant_sets = {
    3:  [L(3.9), S(1.0), Tt(1.8)],
    6:  [L(3.9), S(1.0), Tt(1.8), L(3.6), Tt(1.6), S(0.99)],
    12: [L(3.9), S(1.0), Tt(1.8), L(3.6), Tt(1.6), S(0.99),
         L(3.72), L(3.82), Tt(1.7), S(0.97), L(3.66), Tt(1.9)],
}
for K in (3, 6, 12):
    funcs = variant_sets[K]
    js=[]; covs=[]; es=[]; texc=[]
    for seed in range(3):
        gen = GenSwitched(funcs, 90., seed=3600+seed)
        y, reg = gen.run(24000)
        c = ReLoController(K=K, priors=tuple(funcs), m=M, tau=TAU, gamma_exc=1.0,
                           eps_stop=0.03, eta_drift=0.10, eta_gate=0.20, persist=True)
        r = c.run(y[12000:], reg[12000:])
        js.append(J_empirical(r['coverage'], r['e_active'])); covs.append(r['coverage'])
        es.append(r['e_active']); texc.append(r['tau_exc'] if np.isfinite(r['tau_exc']) else np.nan)
    rows.append(dict(exp='E5', K=K, J=float(np.mean(js)), cov=float(np.mean(covs)),
                     e=float(np.mean(es)), tau_exc=float(np.nanmean(texc))))
    print(f"E5 K={K} J={np.mean(js):.4f} tau_exc={np.nanmean(texc):.1f} done ({time.time()-t0:.0f}s")

# unknown regime: K_true=4, controller knows 3
funcs4 = variant_sets[3] + [L(3.58)]
js=[]; covs=[]; es=[]
for seed in range(3):
    gen = GenSwitched(funcs4, 150., seed=3700+seed)
    y, reg = gen.run(24000)
    c = ReLoController(K=3, priors=tuple(variant_sets[3]), m=M, tau=TAU, gamma_exc=1.0,
                       eps_stop=0.03, eta_drift=0.10, eta_gate=0.20, persist=True)
    r = c.run(y[12000:], reg[12000:])
    js.append(J_empirical(r['coverage'], r['e_active'])); covs.append(r['coverage']); es.append(r['e_active'])
    # dwell fraction of regime 3 (the unknown one)
unknown_frac = None
rows.append(dict(exp='E5u', K=4, J=float(np.mean(js)), cov=float(np.mean(covs)),
                 e=float(np.mean(es)), tau_exc=np.nan))
print(f"E5-unknown J={np.mean(js):.4f} cov={np.mean(covs):.3f} done ({time.time()-t0:.0f}s")

pd.DataFrame(rows).to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/edge_batch.csv', index=False)
print("\nE3:"); print(df3 := pd.DataFrame([r for r in rows if r['exp']=='E3']).round(4).to_string(index=False))
print("\nE4:"); print(pd.DataFrame([r for r in rows if r['exp']=='E4']).round(4).to_string(index=False))
print("\nE5:"); print(pd.DataFrame([r for r in rows if r['exp'] in ('E5','E5u')]).round(4).to_string(index=False))
