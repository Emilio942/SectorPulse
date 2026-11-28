"""E1: Dwell-distribution classification of the exploitation law (GPU Monte Carlo).

Universal identity: active fraction eta = 1 - E[min(D, tau_exc)] / E[D].
Closed forms: deterministic D=mu -> 1 - 1/rho (the FRAMEWORK factor!)
              geometric        -> e^{-1/rho}
              Pareto(alpha)    -> 1 - [x_min^a (a^{1-alpha} - x_min^{1-alpha})/((alpha-1))]/mu ... via integral
"""
import torch, numpy as np, pandas as pd
dev = 'cuda'
N = 2**26
tau_exc = 30.0
MU = 150.0   # baseline mean; rho = mu/tau_exc

def geom(n, mean): return torch.empty(n, device=dev).exponential_(1.0/mean).ceil_().clamp_(min=1.0)
def pareto(n, alpha, mean):
    x_min = mean*(alpha-1.0)/alpha
    return x_min * torch.pow(torch.rand(n, device=dev), -1.0/alpha)
def lognormal(n, mean, cv):
    sigma = np.sqrt(np.log(1+cv*cv)); mu_log = np.log(mean) - sigma*sigma/2
    return torch.exp(torch.randn(n, device=dev)*sigma + mu_log)
def bimodal(n, mean):
    m1, m2 = mean/5, mean*2.25 - mean/5   # weights .5/.5 -> total mean*... fix below
    # mixture 0.5*Geom(m1_mean) + 0.5*Geom(m2_mean), overall mean = (m1m+m2m)/2 = mean
    m1m, m2m = mean*0.25, mean*1.75
    pick = torch.rand(n, device=dev) < 0.5
    d1 = torch.empty(n, device=dev).exponential_(1.0/m1m).ceil_().clamp_(min=1.0)
    d2 = torch.empty(n, device=dev).exponential_(1.0/m2m).ceil_().clamp_(min=1.0)
    return torch.where(pick, d1, d2)

dists = {
    'deterministic': lambda n, mu: torch.full((n,), mu, device=dev),
    'geometric':     lambda n, mu: geom(n, mu),
    'pareto1.5':     lambda n, mu: pareto(n, 1.5, mu),
    'pareto2.5':     lambda n, mu: pareto(n, 2.5, mu),
    'lognormal':     lambda n, mu: lognormal(n, mu, 1.5),
    'bimodal':       lambda n, mu: bimodal(n, mu),
}

rows = []
for name, gen in dists.items():
    for mu in (18.0, 30.0, 60.0, 150.0, 300.0):
        D = gen(N, mu).clamp(min=1.0)
        if name.startswith('pareto'):
            x_min = mu*({'pareto1.5':0.5/1.5,'pareto2.5':1.5/2.5}[name])
            D = D.clamp(min=x_min)
        a = tau_exc
        active = (D - a).clamp(min=0)
        eta = (active.sum()/D.sum()).item()
        thrash = (D <= a).float().mean().item()
        one_minus = max(0.0, 1 - 1/(mu/a))
        expm1r = float(np.exp(-a/mu))
        rows.append(dict(dist=name, mu=mu, rho=mu/a, eta_mc=eta, thrash=thrash,
                         fw_1m1rho=one_minus, geom_e=expm1r,
                         uni=1 - (torch.minimum(D, torch.tensor(a)).sum()/D.sum()).item()))
        del D, active
    torch.cuda.empty_cache()
    print(name, "done")

df = pd.DataFrame(rows)
df['check_uni'] = (df.eta_mc - df.uni).abs()
df.to_csv('/home/emilio/Documents/ai/SectorPulse/relo_lab/dwell_laws.csv', index=False)
piv = df.pivot(index='dist', columns='rho', values='eta_mc')
ref_fw = df.pivot(index='dist', columns='rho', values='fw_1m1rho')
ref_e  = df.pivot(index='dist', columns='rho', values='geom_e')
print("\nActive fraction eta by distribution (rows) and rho (cols):")
print(piv.round(4).to_string())
print("\nframework 1-1/rho:"); print(ref_fw.round(4).to_string())
print("\ngeometric e^-1/rho:"); print(ref_e.round(4).to_string())
print("\nmax |MC - universal identity|:", df.check_uni.max())
print("GPU:", torch.cuda.get_device_name(0))
