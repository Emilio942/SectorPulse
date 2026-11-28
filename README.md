# SectorPulse — Re-Lo Framework Research Ledger

**Status: CLOSED / ARCHIVED — largely invalidated (2026-11-24).**
One open question was spun off into a separate project (`QUESTION.md`).

> **Read this first.** Most of this ledger does not hold. Of ~124 logged cycles plus the
> ~5000-cycle original run, only the items under *What survives* are usable. The two
> mutation runs (Cycle 6040, and the unlogged second run) produced zero admissible cycles.
> Cycles 6027–6038 are unverified and partly shown to be artifacts. The project's own
> entries also contain unbacked numbers (6009, see Cycle 6042).
>
> **Audits:** Cycles 6021–6026 (first), 6039/6040 (second), 6041 (third, external),
> 6042 (self-correction). The second audit marked parts as "verified" that the third
> audit then invalidated. Do not treat "externally audited" anywhere in this repository
> as a guarantee.

## What this was

A research ledger for the **Re-Lo framework**: non-repeating formula generators,
exclusive-sector specialists, an adaptive controller (Reload/Re-Locate), and the question
whether adaptive evaluation beats static testing. An anti-hallucination protocol
(artifact per claim, causality test, symmetric baselines) was introduced mid-project
and was then violated repeatedly, including by entries in this ledger.

## Mathematical Summary

Mathematically, SectorPulse studies **online regime-switching time-series prediction** using a bank of exclusive local polynomial specialists controlled by an adaptive stopping/resetting rule (**Re-Lo** = *Reload / Re-Locate*) and an optional **Optimal-Transport (Wasserstein) support filter**.

### 1. Generators and Delay-Coordinate Embedding
A discrete-time generator emits scalar observations $y_t \in \mathbb{R}$ from an internal state $z_t$ and a switching parameter regime $\theta_t \in \{1,\dots,K\}$ with dwell duration $D$ (mean $\tau_{\text{reg}} = \mathbb{E}[D]$):

$$z_{t+1} = F(z_t, u_t; \theta_t), \qquad y_t = H(z_t; \theta_t).$$

The *non-repeating axiom* forbids periodic orbits ($\lambda_1 > 0$, $\|z_{t_1} - z_{t_2}\| > \delta_{\min} > 0$). Scalar streams are lifted to $\mathcal{X} \subseteq \mathbb{R}^m$ via Takens delay embedding with lag $\tau \in \mathbb{N}$:

$$x_t = \begin{bmatrix} y_t, & y_{t-\tau}, & y_{t-2\tau}, & \dots, & y_{t-(m-1)\tau} \end{bmatrix}^\top \in \mathbb{R}^m.$$

Implemented generator families include switched 1D maps (`SwitchedLogistic`, `SwitchedMaps`, `SwitchedTrueContrast`), parameter-drifting maps (`DriftingLogistic`), and a 3D continuous-time RK4 Rössler flow (`SwitchedOscillator`).

### 2. Exclusive Sector Partition and Polynomial-Ridge Specialists
The state space is partitioned into $K$ disjoint sectors plus a rejection region:

$$\mathcal{X} = \left(\bigsqcup_{k=1}^K \mathcal{S}_k\right) \sqcup \mathcal{S}_\emptyset, \qquad \sum_{k=1}^K g_k(x_t) \le 1.$$

Only a single specialist $E_k$ may predict at any step (no blending/averaging), or the controller rejects ($\bot$). Each specialist is a degree-$d$ ($d \in \{2,3\}$) polynomial ridge regressor with feature map $\phi(x) \in \mathbb{R}^D$ (linear, upper-triangular quadratic/cubic monomials, and unregularized bias):

$$E_k(x) = w_k^\top \phi(x), \qquad w_k = \left(X^\top X + \lambda \tilde{I} + w_{\text{prior}} \Sigma_{\text{prior},k}\right)^{-1}\left(X^\top y + w_{\text{prior}} b_{\text{prior},k}\right).$$

For $d = 2$, this has the exact quadratic form $f_k(x) = w_{\text{lin}}^\top x + x^\top Q_k x + b_k$ ($Q_k = Q_k^\top$). Normalized prediction error is measured as:

$$e_k(t) = \frac{|y_{t+1} - E_k(x_t)|}{|y_{t+1}| + \epsilon_0}, \qquad \epsilon_0 = 0.1.$$

### 3. Static Testing vs. the Adaptive Re-Lo Controller
- **Static test:** Fixed block horizon $T_{\text{static}} = N_{\text{fix}}$ (fit on first half, evaluate on second half), or continuous exponentially-weighted Ridge-RLS with forgetting factor $\lambda$.
- **Re-Lo controller:** Alternates between `COLLECT` (building local information over $n = t - t_{\text{reset}}$ steps) and `LOCK` (executing a single frozen specialist $k_{\text{locked}}$), governed by the stopping time:

$$T_{\text{Re-Lo}} = \inf\left\{ n \ge n_{\min} \;\middle|\; \mathcal{C}_{\text{conv}}(n) \lor \mathcal{C}_{\text{drift}}(n) \lor \mathcal{C}_{\text{excl}}(n) \right\}.$$

The three triggers are:
1. **Convergence Stop ($\mathcal{C}_{\text{conv}}$, `COLLECT` $\to$ `LOCK`):** Local excitation exceeds $\gamma_{\text{exc}}$ and confirmed past residual is $\le \varepsilon_{\text{stop}}$:
   $$\lambda_{\min}(I_n) \ge \gamma_{\text{exc}} \;\land\; e_k^{\text{past}} \le \varepsilon_{\text{stop}}, \qquad I_n = \sum_{i=0}^{n-1} \tilde{x}_{t-i}\tilde{x}_{t-i}^\top$$
   (with $\tilde{x}$ standardized; `core_v8.py` also adds noise-debiased $\lambda_{\min}(I_n - n\hat\sigma_{\text{std}}^2 I_m)$ and disjoint-lag IV $\sigma_{\min}(\sum \tilde{x}_i \tilde{x}_{i-m\tau}^\top)$ variants).
2. **Drift / Regime Abort ($\mathcal{C}_{\text{drift}}$, `LOCK` $\to$ `COLLECT`, *Reload*):** Realized locked residual exceeds $\eta_{\text{drift}}$ (or per-specialist $\eta_{\text{drift},k}$) or $n \ge n_{\max}$, flushing $I_n$ and resetting $t_{\text{reset}} \leftarrow t+1$.
3. **Exclusion Abort ($\mathcal{C}_{\text{excl}}$):** No specialist passes the gate ($e_k^{\text{past}} \le \eta_{\text{gate}}$) for $m_{\text{out}}$ consecutive steps, forcing a reload.

### 4. Resonance Number $\rho$, Objectives ($\mathcal{J}$, $J^*$, $\Delta$), and Renewal Laws
Let $\tau_{\text{exc}}$ be the identification time to lock-in and $\tau_{\text{reg}} = \mathbb{E}[D]$ the mean regime dwell time. Their ratio is the **Sampling Resonance Number**:

$$\rho = \frac{\tau_{\text{reg}}}{\tau_{\text{exc}}}.$$

- **Original closed-form Sweet-Spot Objective** (`RESEARCH START`):
  $$\mathcal{J}(\rho, \bar{e}_{\text{active}}) = \max\!\left(0,\, 1 - \frac{1}{\rho}\right)\cdot \exp(-\alpha \bar{e}_{\text{active}})\cdot \left(1 - \exp\bigl(-\beta(\rho - 1)_+\bigr)\right).$$
- **Empirical & full-stream objectives** (`core_v7.py`/`core_v8.py`, $\alpha = 4$):
  $$J_{\text{emp}} = \mathrm{coverage} \cdot e^{-\alpha \bar{e}_{\text{active}}}, \qquad J_{\text{full}} = e^{-\alpha \bar{e}_{\text{full}}}, \qquad \Delta(\rho, h, \kappa) = J_{\text{Re-Lo}} - J_{\text{static}}.$$
- **Universal dwell-exploitation identity** (Cycle 6016): For any dwell distribution $D$ and fixed $\tau_{\text{exc}}$,
  $$\eta = \frac{\mathbb{E}[(D - \tau_{\text{exc}})_+]}{\mathbb{E}[D]} = 1 - \frac{\mathbb{E}[\min(D, \tau_{\text{exc}})]}{\mathbb{E}[D]},$$
  which equals $\max(0, 1 - 1/\rho)$ for deterministic $D \equiv \mu$ and $(1 - 1/(\rho\tau_{\text{exc}}))^{\tau_{\text{exc}}} \to e^{-1/\rho}$ for geometric $D \sim \mathrm{Geom}(1/\mu)$.
- **Idealized causal renewal model** (Cycle 6027, unverified on real controllers): With geometric switch hazard $p = 1/\tau_{\text{reg}}$, false-abort hazard $q_{\text{FA}}$, detection delay $d_{\text{det}}$, $S_c = (1-p)^{\tau_{\text{exc}}}$, and $p_{\text{eff}} = p + q_{\text{FA}} - pq_{\text{FA}}$,
  $$c_{\text{pure}} = \frac{S_c / p_{\text{eff}}}{\frac{1-S_c}{p} + S_c\left(\frac{1}{p_{\text{eff}}} + \frac{p}{p_{\text{eff}}}d_{\text{det}}\right)} \xrightarrow{\rho\to\infty} \frac{1}{1 + q_{\text{FA}}\tau_{\text{exc}}} < 1.$$

### 5. Two-Tier Optimal-Transport (Wasserstein) Gate (`ot_gate.py`)
To filter out-of-support states before querying specialists, `ot_gate.py` places an unsupervised Wasserstein-1 support filter (**Tier 1**) in front of the supervised residual test (**Tier 2**):
- **Kantorovich–Rubinstein expectation rule:** If $e_i(x) = |f_i(x) - g(x)|$ is $K_i$-Lipschitz under metric $c$,
  $$|\mathbb{E}_{\mu_t}[e_i] - \mathbb{E}_{\mu_{\text{ref}}}[e_i]| \le K_i W_{c,1}(\mu_t, \mu_{\text{ref}}) \implies \text{accept} \iff W_{c,1} \le \frac{\varepsilon - \bar{E}_{\text{ref}}}{\hat{K}_i}.$$
- **Tail-Transfer Lemma** (pure covariate shift, $g_{\text{new}} = g_{\text{ref}}$): For any coupling $\pi \in \Pi(\mu_t, \mu_{\text{ref}})$ and $\delta > 0$,
  $$\mathbb{P}_{\mu_t}(e_i > \varepsilon) \le \mathbb{P}_{\mu_{\text{ref}}}(e_i > \varepsilon - K_i \delta) + \pi(c(X, X') > \delta) \le \mathbb{P}_{\mu_{\text{ref}}}(e_i > \varepsilon - K_i \delta) + \left(\frac{W_{c,p}(\mu_t, \mu_{\text{ref}})}{\delta}\right)^p.$$
- **Closed-form degree-2 Poly-Ridge differential geometry:**
  - Exact Jacobian: $J_{f_i}(x) = (w_{\text{lin}} + 2 Q_i x)^\top$.
  - Exact box Lipschitz constant via Bauer's Maximum Principle over vertices $v \in \prod_{j=1}^m \{a_j, b_j\}$:
    $$L_{f_i}^{\text{box}}(M) = \max_v \|M^{-\top}(w_{\text{lin}} + 2 Q_i v)\|_2.$$
  - Exact closed-form expected Fisher/Gauss–Newton metric tensor on reference moments $(\mu_{\text{ref}}, \Sigma_{\text{ref}})$ with $\bar{g}_i = w_{\text{lin}} + 2 Q_i \mu_{\text{ref}}$:
    $$G_i = \frac{1}{\sigma_i^2}\mathbb{E}_{\mu_{\text{ref}}}[J_{f_i}(X)^\top J_{f_i}(X)] = \frac{1}{\sigma_i^2}\left(\bar{g}_i\bar{g}_i^\top + 4 Q_i \Sigma_{\text{ref}} Q_i\right), \qquad M_i = (G_i + \lambda I)^{1/2}.$$
  - 1D Output-Pullback pseudometric: $c_i^{\text{out}}(x, x') = |f_i(x) - f_i(x')| / \sigma_i$.
- **Visibility Lemma (impossibility under concept shift):** For $g_{\text{new}} \neq g_{\text{ref}}$, an unobservable term $\Delta g(x) = |g_{\text{new}}(x) - g_{\text{ref}}(x)|$ enters. For $g_+(x) = 4x(1-x)$ vs. $g_-(x) = 1 - 4x(1-x)$ at $m=1$, both share the identical invariant $\mathrm{Beta}(\tfrac{1}{2}, \tfrac{1}{2})$ distribution, so $W_c(\mu_+, \mu_-) = 0$ for every state/output metric while $\Delta\bar{E} = \mathbb{E}[|8X(1-X)-1|] = 2/\pi \approx 0.6366$.

### 6. Why the Mathematics Fails (Summary)
The framework breaks on both **structural mathematical flaws** and **experimental/code invalidations**:
1. **No interior sweet-spot in $\mathcal{J}(\rho)$:** When $\bar{e}_{\text{active}}(\rho)$ is non-increasing (which $\mathcal{C}_{\text{drift}}$ itself enforces), $\mathcal{J}$ is strictly increasing on $(1, \infty)$ (Cycle 6003), and any coverage-increasing / error-decreasing objective is maximized by a static non-switching generator (Cycle 6012a).
2. **Misaligned excitation criterion:** Under i.i.d. observation noise $\sigma^2$, $\mathbb{E}[I_n] = n(\Sigma_{\bar{x}} + \sigma^2 I_m)$, so noise artificially satisfies $\lambda_{\min}(I_n) \ge \gamma_{\text{exc}}$ faster while accuracy collapses (Cycle 6006).
3. **Asymmetric dominance proof (Cycle 6028):** The claimed $O(\rho^{-1})$ vs. $O(\rho^{-1/2})$ advantage charges static/RLS a finite-sample estimation error $b_0 / N_{\text{eff}}$ ($b_0 = 0.60$) while giving Re-Lo exact pre-trained specialists ($b_0 = 0$). Given the same priors, a trivial 1-step causal prior selector avoids `COLLECT` overhead entirely and achieves $\Theta(\rho^{-1})$ deficit with a smaller constant.
4. **Broken OT certificates:** Regime switches are *concept shifts*, where unsupervised $W_c$ is fundamentally blind (Visibility Lemma); the claimed upper bound $W_1 \le \sqrt{m}\,\mathrm{MSW}_1$ is mathematically false ($\sup_\theta \inf_\pi \le \inf_\pi \sup_\theta$ goes the wrong way; counterexample $\delta_0$ vs. $\mathrm{Unif}(S^1)$ gives $W_1 = 1 > 2\sqrt{2}/\pi \approx 0.9003$); and `_resample_to_match` truncates indices instead of interpolating quantiles.
5. **Implementation & audit breakdowns:** Earlier advantages were hindsight artifacts (`core.py` argmin over future $y_{t+1}$, silent switching in `LOCK`, periodic logistic maps $r=3.45, 3.74$, broken MAD/sorted-`pop(0)` calibration); v8's causality tests were no-ops that sliced off corrupted future tails before running; `core_v8.py` still leaks full-stream `sd_` into `online`+`debiased`; `DriftingLogistic` ignores `self.rng`; and `ot_1` used an undocumented `+0.015` slack.

## What survives

**Analytic results (no code involved):**
- **Monotonicity** (6003): if active error is non-increasing in rho, the objective J is
  strictly increasing in rho. An interior maximum needs rising error.
- **Static dominance** (6012a): any objective that is increasing in coverage and
  decreasing in error is maximized by the non-switching generator.
- **Noise-philic raw excitation** (6006): the smallest eigenvalue of the raw second-moment
  matrix grows with observation noise.
- **Universal dwell identity** (6016): active fraction = `1 - E[min(D, tau_exc)] / E[D]`.
  Deterministic dwell gives `1 - 1/rho` exactly. Geometric dwell gives
  `(1 - 1/(rho*tau_exc))^tau_exc` exactly; `exp(-1/rho)` is only its limit for large
  `tau_exc`. Verified by GPU Monte Carlo (`relo_lab/dwell_laws*.csv`, no controller).

**Closed-form checks** in `relo_lab/test_ot_gate.py`: Jacobian, Fisher metric and
Bauer-vertex Lipschitz constant against finite differences. These are direct numeric
comparisons and are not affected by the broken causality tests.

**Causal measurements with the v7 controller** (single or two families, 3–4 seeds each;
measurements, not laws): 6022, 6023, 6024, 6025, 6026. Caveat for 6023 (one-step
advantage negative): priors were not strictly symmetric (Re-Lo weight 40, static 25),
which favored Re-Lo, so the direction is supported but the size is not.

**Partial:** 6017, heterogeneous-maps arm only. 6018 (contrast sweep, oracle-vs-global).
6019 only as re-measured in 6025.

## Retracted or invalid (do not cite)

- 6002 (deadlock was a missing exploration fallback), 6004, 6008, 6009 numerical
  sentence, 6010 mechanism, 6011 as measured, 6012c, 6013 precision claim, 6014, 6015,
  6016 Pareto sentence, 6017 low-contrast arm (periodic regimes), 6020 as measured.
- 6027–6038: unverified. 6028, 6030, 6034 are artifacts of a priors asymmetry
  (static charged an estimation error, Re-Lo given perfect specialists). 6039's
  "verified" status for the OT suite is withdrawn.
- The claimed bound `W1 <= sqrt(m) * MSW1` is false (delta_0 vs Unif(S^1): W1 = 1,
  sqrt(2)*MSW1 = 0.9003).

## Known bugs (from Cycle 6041)

Independently confirmed by reading the code: causality tests in `test_core_v8.py` and
`test_ot_gate.py` are no-ops (corrupted future is sliced off before the run);
`core_v8.py` online standardization feeds a full-stream `sd_` into the debiased
excitation mode; `DriftingLogistic` never uses its rng (identical seeds);
`ot_gate.py` `_resample_to_match` truncates instead of interpolating; the "0/240
violations" flags use an undocumented +0.015 tolerance.

Reported by the external audit, **not** independently re-run here: the size of the
resample bias, the detect-delay off-by-one, the `tau > 1` rollout shift, the
`exp_v8_12` time accounting, the IV-excitation noise figures, and the
prior-selector comparison (J = 0.8813).

## Spun-off item

`QUESTION.md` specifies the open question (map `Delta(rho, h, kappa)` and its zero
set). It needs a fresh context and a fixed controller. `RESEARCH_START_V2.tex`,
`OT_GATE_FORMULAS.md` and `relo_framework_v8.tex` contain statements that are now
known to be false and should not be reused.

## Artifacts

- `relo_lab/core_v7.py`, `relo_lab/core_v8.py` — controllers, both with known leaks (see above)
- `relo_lab/ot_gate.py` — two-tier gate with known bugs (see above)
- `relo_lab/test_*.py` — formula checks are real; causality checks are no-ops
- `relo_lab/*.csv` — result sets; check the cycle's status in `SectorPulse.md` before use
- `SectorPulse.md` — the ledger, append-only, corrections are later cycles (6040–6042)

## Reproduce

```bash
python3 -m venv venv && venv/bin/pip install numpy scipy pandas matplotlib torch
venv/bin/python relo_lab/test_ot_gate.py   # formula checks only
```

A PASS from `test_core_v8.py` says nothing about causality until its test is fixed:
corrupt the stream after a cut point and pass the full arrays to both runs.

## Environment

NVIDIA RTX 3060, 16-core CPU, Python 3.14, torch 2.11.0+cu128, numpy 2.5.5.
