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
