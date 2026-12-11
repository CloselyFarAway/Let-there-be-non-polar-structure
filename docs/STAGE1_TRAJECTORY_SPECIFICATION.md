# Stage 1 trajectory follow-up (2026-12-11)

Scope: target-velocity consistency and optional time sampling. No physical
trajectory, MEP, energy/polarization conditioning, new loss, scheduler,
network or data split change. The goal is candidate nonpolar references;
crystallographic and DFT validation remain separate.

## Target consistency

For fixed centered noise xi and sigma_min=0, Z(t)=(q_U(t)+(1-t)xi,q_E(t)).
The stored piecewise-affine path has constant target tangent on each
interval. Its midpoint integral is exact in exact arithmetic:
Z(0)+sum_j dt_j u(mid_j)=Z(1)=(U*,E*).
The audit checks initial/terminal states, every integrated knot, interior
secants and the endpoint in float64. It uses existing conditional_state
and deformation metric; it does not fit or integrate a neural field.
The diagnostic noise is fixed within each path and does not use target
labels or learned scales. This verifies implementation, not learned fidelity.

Run from repository root using the original generated files:

```sh
python -m unittest discover -s tests -p "test_trajectory_update.py" -v
python -m unittest discover -s tests -p "test_flow_specification.py" -v
python -m data_pipeline.trajectory_audit --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --out outputs/trajectory_audit/target_consistency.json
```

Audit output includes old split membership, exact endpoint dmax bands
(low < .1 A, medium .1 to < .3 A, high >= .3 A), RMS and per-path
residuals; it exits nonzero on a failed tolerance. No data is modified.
Default tolerance 1e-9 is a diagnostic threshold, not physical accuracy.
Derivative residuals use A per unit flow-time and strain per unit flow-time.

## Optional time sampling

Default --time-sampling uniform --time-samples 1 preserves the original
training loop's one sample and one update per path. Alternative
--time-sampling uniform --time-samples 9 and
--time-sampling stratified --time-samples 9 use the same number of local
time/noise evaluations, average gradients before one optimizer update,
and retain fixed-seed uniform-1 evaluation for comparability.
Record sampling in checkpoint provenance, not model.loss settings.

At fixed parameters and prior, equal-width strata with one independent
uniform draw per stratum estimate the same time integral as iid uniform
samples. Lower estimator variance does not guarantee improved generation.
Nonuniform weighting or deliberately biased time sampling changes the
objective unless corrected by importance weights. No such change is
implemented; reserve it for evidence from a controlled ablation.

Keep architecture, V1 objective, prior, sigma_min, solver and selection
fixed. Compare uniform-9 vs stratified-9 at matched updates and evaluation
budget; uniform-1 is historical control (different evaluation budget).
Do not use test results for selection.

## Data decision deferred

Old split: 156 train, 22 validation, 22 test, with composition/known-ID
alias groups assigned before cumulative training cutoffs. Old training
counts: 15 (<.1 A), 59 (<.3 A), 156 (all). Proposed disjoint bands would
be 15, 44, 97 on that same split and full model 156. Actual validation/test
band counts must be read from the audit output before changing any split.
Old test and Ricci are previously inspected development sets, not fresh
independent tests. No new cohort names, split or training run in this change.
