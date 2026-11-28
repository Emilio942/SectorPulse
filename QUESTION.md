# QUESTION (minimal)

Measure the causal advantage surface:

    Delta(rho, h, kappa) = coverage_ReLo * exp(-alpha * e_active)  -  exp(-alpha * e_static)

Map the boundary surface  Gamma = {(rho, h, kappa) : Delta = 0}.
rho = tau_reg/tau_exc, h = prediction horizon (1,2,4,8,16), kappa = cross-regime mismatch.

## Rules (violating any rule = cycle invalid)

1. Every cycle ships ONE script + ONE CSV. Quote numbers as file.csv:cell=value.
2. No decision may read y_{t+1}. Causality self-test: corrupt the stream after a
   cut step T, pass the FULL arrays of both versions to two runs, and require
   identical decisions and statistics before T.
3. The static baseline gets IDENTICAL priors (same data, same weight), same data
   slice, same metric.
4. Write your prediction before running. Report ALL modes, >= 3 seeds, and check
   that the seeds actually give different streams. State every tolerance you use.

## The decision

If a region with Delta > 0 exists: give its boundary and check whether
h*(kappa) ~ ln(1/kappa)/lambda_1 orders it.
If no region exists anywhere: state it — that closes the project.
