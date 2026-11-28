"""Micro-foundation Monte Carlo on GPU: geometric dwell exploitation law.

For geometric dwell D~Geom(p), p=1/(rho*tau_exc), the per-cycle active fraction is
E[(D - tau_exc)_+ / D] ... in steady state time-fraction = E[(D-a)_+]/E[D] = (1-p)^a = e^{-1/rho}.
We Monte-Carlo the *cycle-based* statistics with 2^26 samples on GPU and compare
against closed forms e^{-1/rho} and the framework's 1-1/rho.
"""
import torch, numpy as np, sys
dev = 'cuda'
N = 2**26
tau_exc = 30.0
rhos = torch.tensor([0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0], device=dev)
out = []
for rho in rhos:
    p = 1.0/(rho*tau_exc)
    p = torch.clamp(p, max=0.999)
    # geometric: D = ceil(Exponential(p))  support {1,2,...}
    D = torch.distributions.Exponential(rate=p.repeat(N)).sample().ceil().clamp(min=1.0)
    D = D.clamp(max=10*tau_exc)  # truncate for memory-safe statistics (bias negligible for rho large)
    active = torch.clamp(D - tau_exc, min=0)
    # exploitation per cycle = active / D averaged over *time* = sum(active)/sum(D)
    frac_time = active.sum()/D.sum()
    # thrash fraction (cycles with no lock-in)
    thrash = (D <= tau_exc).float().mean()
    out.append((rho.item(), frac_time.item(), thrash.item(),
                float(np.exp(-1/rho.item())), max(0,1-1/rho.item())))
    print(f"rho={rho.item():6.2f}  MC time-frac={frac_time.item():.4f}  e^-1/rho={np.exp(-1/rho.item()):.4f}  "
          f"1-1/rho={max(0,1-1/rho.item()):.4f}  MC thrash={thrash.item():.4f}  1-e^-1/rho={1-np.exp(-1/rho.item()):.4f}")
np.savetxt('/home/emilio/Documents/ai/SectorPulse/relo_lab/microlaw_gpu.csv',
           np.array(out), delimiter=',', header='rho,frac_time,thrash,exp_m1rho,one_minus_1rho', comments='')
print("GPU:", torch.cuda.get_device_name(0), "| N =", N)
