# Stage 1 Extension: held-out direction campaign (compact results)

This folder holds the compact results of the held-out evaluation of the 54 fits described in `../training/`. The
evaluation followed the frozen protocol in `../training/generation_protocol_frozen.json`: seed 42, `last.pt`,
Euler 64, cap 5, strain limit 0.30 and noise floor 0.01 A. N0 (alpha 0, K=1) ran for all arms; N1 (alpha 0.125) and N2
(alpha 0.25), each with K=10, ran for I3, I4 and C2. In-sample generation and the historical test were excluded.
Checkpoints, raw NPZ states, initial noise and the 64-step U/E histories stay on the calculation server; their SHA256
values are in `state_inventory.csv.gz` and `run_inventory.json`.

The folder records results only. It selects no model, does no additional fitting or tuning, and does not update the
scientific README or the SI.

## Integrity (`INTEGRITY_REPORT.json`: all checks pass)

- **Generation counts:** 35,244 generations (N0 3,204; N1+N2 32,040). All are finite. The outer population is 178
  paths in 125 composition/alias groups, covered for every arm, seed and condition.
- **Common random numbers** (`draw_verification.json`):
  - All 1,780 path/candidate pairs use one standard normal across all runs and conditions.
  - The saved initial noise is regenerated exactly from each checkpoint's learned rms (maximum difference 0.0).
  - Within each run, N1 noise equals half of N2 noise.
- **C-2 seed 42 versus the final-campaign Model D:** the held-out generation is bit-identical in all 3 folds. Initial
  noise, endpoints, 64-step histories and all recorded metrics differ by 0.0 over 1,260, 1,239 and 1,239 draws. This
  adds generation reproducibility to the tensor-equal checkpoints in `../training/`.
- **Independent recompute:** float64 coordinate metrics were recomputed from the NPZ states and agree with the
  recorded values within float32 tolerance (`max_recompute_differences`).
- **Scheduler:** smoke 1612–1619, verification 1620 and 1622, array 1621[] (54 subjobs) and analysis 1623 all exited
  with status 0 (`provenance/scheduler/exit_status.json`).
- **Metric support:** no outer path has a reference RMS below 0.01 A and no prediction was stationary. The
  all-path, positive-reference and historical 0.01 A supports are therefore the same population here.

## Pooled out-of-fold results, N0 (178 paths x 3 seeds)

| Arm | RoS skill | Oracle RoS | Mean cos | Draws with cos > 0 | Magnitude ratio | Coord. RMSD (A) |
|---|---|---|---|---|---|---|
| I1 Smidt, linear, a=0 | -0.449 | 0.058 | 0.133 | 0.712 | 2.17 | 0.386 |
| I2 +Ricci, linear, a=0 | -0.258 | 0.056 | 0.139 | 0.699 | 1.65 | 0.354 |
| I3 Smidt, linear, a=0.25 | -0.105 | 0.106 | 0.223 | 0.747 | 1.33 | 0.319 |
| I4 +Ricci, linear, a=0.25 | -0.023 | 0.102 | 0.260 | 0.745 | 1.14 | 0.299 |
| C1 Smidt, archive, a=0 | -0.368 | 0.049 | 0.119 | 0.685 | 1.90 | 0.372 |
| C2 Smidt, archive, a=0.25 | -0.091 | 0.104 | 0.219 | 0.732 | 1.34 | 0.317 |

At the primary symprec of 0.01 A, no generated candidate in any arm or condition is a valid nonpolar structure, so
space-group recovery and full recovery are 0 as well. The final campaign also had 0 at this tolerance. The rates at
0.001, 0.05 and 0.1 A are in `summary.csv`; they reach at most a few percent at 0.1 A. Geometry validity is 0.96–1.00.

## Paired contrasts at N0 (`factorial_effects.csv`)

Estimates pool the 3 seeds. The interval is a 95% bootstrap over composition/alias groups, conditional on the fitted
models. A positive value means the first arm is higher.

| Contrast | Mean cos | RoS skill | Oracle RoS |
|---|---|---|---|
| I2 - I1 (Ricci, a=0) | +0.006 [-0.024, 0.039] | +0.191 [0.064, 0.376] | -0.002 [-0.019, 0.015] |
| I4 - I3 (Ricci, a=0.25) | +0.037 [0.001, 0.080] | +0.083 [0.039, 0.143] | -0.004 [-0.026, 0.019] |
| I3 - I1 (noise, Smidt) | +0.089 [0.052, 0.123] | +0.343 [0.206, 0.546] | +0.048 [0.015, 0.083] |
| I4 - I2 (noise, +Ricci) | +0.121 [0.080, 0.159] | +0.236 [0.161, 0.341] | +0.046 [0.022, 0.072] |
| (I4-I3) - (I2-I1) | +0.032 [-0.007, 0.070] | -0.108 [-0.268, 0.016] | -0.001 [-0.027, 0.023] |
| I1 - C1 (linear vs archive, a=0) | +0.014 [-0.007, 0.036] | -0.081 [-0.189, -0.007] | +0.009 [-0.007, 0.027] |
| I3 - C2 (linear vs archive, a=0.25) | +0.004 [-0.008, 0.016] | -0.015 [-0.034, 0.004] | +0.002 [-0.008, 0.011] |

Each pooled row also carries the 3 per-seed estimates (`seed_estimates`, `seed_sd`, `seed_sign_agreement`).
`factorial_effects.csv` also gives per-seed, per-fold and per-distortion-band rows, plus the other metrics: magnitude
ratio, projection, longitudinal/transverse error, RMSD, strain error, validity at all tolerances, and the
positive-support variants.

## Files

- `draw_metrics.csv.gz`: one row per generation (35,244). It holds the recorded and recomputed metrics, `*_pos`
  direction metrics, the oracle skill and the crystallographic flags at all tolerances.
- `path_metrics.csv.gz`: one row per run x path x condition (6,408). Adds bias/dispersion, best-of-K and space-group
  diversity.
- `summary.csv`: aggregates by arm x condition x seed (each / all) x fold (each / all) x band (all / low / medium /
  high), using the final-campaign `aggregate` plus the extension metrics.
- `oracle_skill.csv`: actual and oracle ratio-of-sums skill on the same support, with zero-reference, near-zero and
  stationary coverage.
- `factorial_effects.csv`: the 7 contrasts at N0.
- `paired_comparisons.csv`: I4 - I3 and I3 - C2 at N1 and N2, including best-of-K, bias/dispersion and uniqueness.
- `stochastic_exploration.csv`: I3, I4 and C2 at N0/N1/N2. It gives mean and best-of-K reconstruction and direction,
  bias and dispersion, initial-noise RMS, unique, reference-distinct and space-group-diverse valid candidates, and
  candidate and path success rates.
- `initial_noise_summary.csv`: actual initial-noise magnitude, sigma = alpha (learned rms + floor), by arm, condition
  and seed.
- `run_inventory.json`, `state_inventory.csv.gz`, `draw_verification.json`, `INTEGRITY_REPORT.json`.
- `records/`: per-run protocol, references, uniqueness and summaries, plus generation, smoke and verification logs.
- `provenance/`: PBS scripts, job chain, scheduler output, code SHA256 values, pip freeze, unit-test log and analysis
  log.

The training matrix, exposure summary, training histories, run configurations and split records are in
`../training/`.

## Definitions and limits (see `INTEGRITY_REPORT.json["definitions"]`)

- Oracle skill is max(0, cos)^2 per draw: the best skill reachable by nonnegative rescaling along the predicted
  direction. It is 0 for a stationary prediction. It is aggregated with r^2 weights over finite draws on the same
  support as the actual RoS. It is a diagnostic, not a deployable refinement.
- Validity rates use all attempted candidates as the denominator.
- Contrasts use matched (training seed, outer path) units. These units are not independent materials, three training
  seeds are not independent experiments, and the training sets of different folds overlap.
- N0 (K=1) versus N1/N2 (K=10) best-of-K differences do not isolate the effect of noise.
- Classifying a generated structure as nonpolar does not validate it as a physical parent.
- Ricci is used for training only, so this campaign has no Ricci held-out result.
- Equal optimizer updates do not imply equal exposure or convergence (see `../training/`).
