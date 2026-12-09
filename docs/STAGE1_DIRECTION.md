# Stage 1.5 — Direction-aware Flow Matching

## Objective and scope

Keep the baseline CSPNet, trajectory loss, strain and species magnitude heads.
Add endpoint supervision using a differentiable Euler rollout from the same
polar-only noise draw used by local CFM training. No symmetry loss, space
group conditioning or symmetry projection. The GAN will study residual
correction and symmetry restoration; correct direction does not guarantee
perfect reconstruction or physical switching.

For centered fractional offsets x, polar lattice L, Cartesian d = x L and
reference q = x_ref L, use:

- L_rec = mean_i ||d_i - q_i||^2 (Å^2).
- L_end_strain = ||E_pred - E_ref||_F^2.
- L_dir = 0.5 (1 - collective cosine) + 0.5 magnitude-weighted mean site
  (1 - cosine). Both use the reference-active sites (||q_i|| >= 0.01 Å).
  Predicted site norms use a 0.01 Å floor; the collective prediction norm
  uses 0.01 sqrt(n_active) Å. Near-zero references are masked; stationary
  predictions are penalized, all-inactive targets contribute zero.
- L_total = L_original + w_rec L_rec + w_end L_end_strain + w_dir L_dir.

Rollout starts at t=0 with the learned species-weighted noise, not an
intermediate reference state. Caps are detached during training to avoid
directly optimizing the magnitude head to manipulate the cap. Its existing
supervised loss remains. Train with 8 Euler steps initially (memory/time
tradeoff), evaluate at 64; check solver-step sensitivity later.
No extra network parameters; all new weights default to zero and preserve
the old objective/checkpoint format. The inference CLI keeps its legacy cap
default 1.5: pass 5 explicitly. Direction loss is dimensionless; proposed
weights are starting values, not optimized. Single-reference supervision
may reduce sample diversity, so evaluate multiple draws and diversity.

## Controlled Model B experiment (PowerShell)

Run tests first:

    python -m unittest discover -s tests -p "test_direction_flow.py" -v
    python -m unittest discover -s tests -p "test_stage1_flow.py" -v

V1: re-evaluate the original checkpoint at cap 5 to obtain new direction
diagnostics (new output directory).

    python -m models.stage1.evaluate_flow --benchmark data/generated/stage1/ricci_benchmark/benchmark.json --dmax-030 outputs/stage1/dmax_030/best.pt --out outputs/stage1/ricci_B_v1_direction_metrics --candidates 20 --cap-factor 5

V2: reconstruction + endpoint strain only, same seed, data, architecture,
epochs and optimizer as the original B.

    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030_v2 --reconstruction-weight 1 --endpoint-strain-weight 1 --rollout-steps 8 --rollout-cap-factor 5

V3: add direction (only difference from V2).

    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030_v3 --reconstruction-weight 1 --endpoint-strain-weight 1 --direction-weight 0.1 --rollout-steps 8 --rollout-cap-factor 5

Use the same evaluation as V1, replacing checkpoint and output path for
V2/V3. Train from scratch, not warm-started. New settings and loss
components are recorded. Best checkpoint uses each variant's validation
objective; total loss is not comparable across variants. Select further
settings on Smidt validation, not the Ricci development set or Smidt test.
Repeat promising settings across seeds, control optimizer updates for
cohort comparison. Run A/C after the Model B objective comparison.

## Direction diagnostics

evaluate_flow accepts one or more cohort checkpoints (same training settings
required for simultaneous multi-cohort comparison). Per candidate:
collective cosine on all centered sites, angle, magnitude ratio, positive
site rate on active reference sites, species-resolved direction, and
nonnegative least-squares scalar alpha and residual RMSD. Undefined cosines
are null with coverage counts; stationary predictions count as nonpositive.
Oracle alpha uses the true parent and is only a diagnostic, not a generator
or a deployable selection rule. Mean/best metrics are macro-averaged by
input pair; best RMSD and best direction may be different draws.
Candidate JSON preserves unwrapped fractional offsets and relative
log-strain, so GAN training can later use aligned residuals without CIF
rounding/reordering. Reference-dependent fields must never be GAN inputs at
inference. For arbitrary input CIF, predict_flow exports polar cell and
ordered input atoms along with these generated states.

## Evidence and limitations

The two cap runs have matching benchmark/checkpoint hashes, seed 42,
20 draws, 64 steps, symprec 0.01 Å and all other recorded settings.
900 candidate keys match. At cap 5: A 148/300, B 145/300, C 10/300
candidates beat identity RMSD. Relative to cap 1.5, RMSD changed
(>1e-7 Å) for A 141 (26 better/115 worse), B 13 (1/12),
C 242 (3/239). All outputs P1; one C candidate flagged atomic_overlap.
No evidence yet that all candidate directions are correct. CIF ZIP
contained 900 files, archive integrity passed; symmetry not independently
recomputed. Ricci is development-only, not an independent final test.
No changes to original training dataset or architecture. The subsequent
objective ablation is recorded below.


## 2026-12-08 — Model B objective ablation results

See README for the complete aggregate table. The V1/V2/V3 Ricci reports
share benchmark SHA256 27d0d071b13f5fe514cc5e3cd189d1bb73ba7a3d8a5e807aeeaf77f6b4bef405,
seed 42, 20 candidates, 64 steps, cap 5 and symprec 0.01 Å.
Mean cosine 0.150917 -> 0.191438 -> 0.240369; best RMSD 0.331083 ->
0.329873 -> 0.321129 Å. Mean strain error 0.100241 -> 0.094619 ->
0.108776. No nonpolar successes. V2 and V3 best-total checkpoints are
epochs 37 and 22; their minimum validation direction loss epochs are
40 and 56, respectively, from the 8-step training history. These are
different selection criteria; no inference result is available for
the unsaved alternative epochs. Directional improvement on Ricci is
preliminary empirical support, not proof of generalization or physical
validity. Fifteen inputs (some related chemistries), not 900 independent
materials; independent evaluation and multiple seeds remain necessary.

## Generation-aware checkpoint selection

Separate the training objective from the checkpoint selection metric.
For epoch e, let d_hat[m,k,e] be the centered unwrapped Cartesian endpoint
displacement from a frozen model's 64-step inference rollout, and d[m]
the aligned reference displacement. Define

    S_dir(e) = (1/(M K)) sum_m sum_k cos(d_hat[m,k,e], d[m])
    e* in argmax_{e in E_feasible} S_dir(e)

M = 22 Smidt validation paths, E = {5,10,...,100} for 100 epochs (also
include the last epoch when not divisible by the interval). Preserve
8-step differentiable rollout in V2/V3 training. Evaluation uses no
gradients, no CIF export, and no parameter update. Fix cap 5, strain limit
0.30 and solver steps 64. K = 5 is the original low-cost design; propose
K = 10 for the local-server pilot, fixed before the run. K is independent
of Euler steps, number of saved checkpoints and training epochs. Evaluate
all variants using the same K, interval, validation paths and latent
standard-normal draws (per-path/per-candidate seeds fixed across epochs and
variants; learned species noise scales can still change the actual noise).
Keep validation RNG separate from training RNG. Evaluation does not feed
reference structures into the generator.

Record mean signed cosine, direction coverage, raw mean/best RMSD, strain
error, per-path scores and candidate diversity. For reference paths with
negligible true displacement, define a fixed exclusion before evaluating
any checkpoint and report the eligible M; do not award perfect cosine to
undefined directions. For a stationary or failed generated candidate,
use a declared worst-score convention (proposed -1) in selection rather
than silently dropping it; report failure and coverage separately.
Apply predeclared reconstruction, strain and finite-generation guardrails
on Smidt validation, calibrated against the baseline before the new
selection runs (provisional 1.10 factors; see implementation below). If none pass,
report no feasible generation-selected checkpoint instead of relaxing
thresholds after observing results. Raw fixed-budget score remains the
primary criterion even if clustering is explored.

Argmax over a finite epoch grid can be set-valued. Multiple local maxima
or practically indistinguishable scores are plausible even if exact
floating-point ties are uncommon. Proposed exact tie rule: lower mean
RMSD, then lower mean strain error, then earlier epoch. Keep a near-optimal
shortlist and per-path score differences for sensitivity analysis, not
for choosing on Ricci or test. Estimate uncertainty across validation
paths (or grouped compositions), not by treating K draws as independent
materials; confirm the locked selection with fresh latent seeds and
ultimately independent data. Save best_total.pt (and legacy best.pt),
best_direction.pt (8-step loss), best_reconstruction.pt,
best_generation.pt (64-step score) and last.pt, with epoch, score and
settings. A previous best.pt alone cannot recover an unsaved epoch.
Re-run V1/V2/V3 with a common generation-selection rule to isolate the
effect of direction supervision from the effect of checkpoint selection.
For V1 the auxiliary endpoint metrics can be evaluated without adding
them to training. At K=10, 22 paths x 10 draws x 64 steps x 20 evaluations
= 281,600 additional velocity calls per variant (no backpropagation).

## Planned candidate-mode clustering and refinement

Separate candidate convergence from parameter/checkpoint convergence.
Start with 10 raw candidates per polar input. For aligned Cartesian
displacements d_i and d_j, compare signed cosine C_ij and
D_ij = ||d_i-d_j|| / sqrt(N) in Å, together with relative log-strain
distance ||E_i-E_j||_F. Use only candidates of the same input, site
correspondence and cell gauge. Near-zero displacement cosines are
undefined. Thresholds and linkage rule must be fixed using development
data before comparison; not yet selected. Prefer a cluster medoid as a
first representative (an existing candidate); test averaging or
cluster-conditioned residual GAN refinement separately. An average need
not be physically valid. Recheck geometry and preserve distinct modes,
including singletons. Cluster size/consensus does not measure parent
accuracy and must not force all candidates into one mode. No
reference-dependent clustering/selection at inference.

An optional adaptive sampler can later allocate additional draws to
uncertain or underexplored clusters and stop when a prespecified stability
criterion is met, with a fixed maximum budget. Keep this separate from
the fixed-K raw checkpoint metric to avoid biased comparisons caused by
different stopping times, merged candidates or repeated representatives.
Compare raw and refined scores, coverage, number of modes and diversity
under equal sampling budgets. Candidate clustering and adaptive sampling remain unimplemented;
no symmetry projection added. Generation-aware selection is implemented separately.


## Implementation and next controlled runs

Opt in with --generation-every 5 and --generation-baseline pointing to
the existing original B best.pt. The same baseline and validation latent
bank must be used for V1/V2/V3. Guardrails are fixed before training:
mean internal RMSD <= 1.10 x baseline validation RMSD, mean strain error
<= 1.10 x baseline validation strain error, and all attempted draws finite.
The 10% tolerance is a provisional design choice, not a physical constant;
it is configurable, reported and should not be adjusted after observing
Ricci. A reference path with true displacement RMS < 0.01 Å is excluded
from direction only (still counts for RMSD and strain). A predicted
displacement RMS < 1e-8 Å, or failed numerical draw on an eligible path,
scores -1. Full finite coverage does not mean crystallographic validity.
Runtime/infrastructure errors (e.g. out of memory) propagate rather than
being silently scored as model failures. Diversity is the mean pairwise
Cartesian displacement RMSD, diagnostic only. No clustering or symmetry.
The independent generation seed defaults to 42; RNG is per path/candidate.
Baseline construction preserves training RNG; no optimizer updates during
evaluation. The 8-step auxiliary metrics are also evaluated for V1, with
zero endpoint weights and unchanged training objective.

PowerShell examples (new output directories; pull first):

    python -m unittest discover -s tests -p "test_generation_selection.py" -v
    python -m unittest discover -s tests -p "test_direction_flow.py" -v
    python -m unittest discover -s tests -p "test_stage1_flow.py" -v

    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030_v1_gs --generation-every 5 --generation-baseline outputs/stage1/dmax_030/best.pt
    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030_v2_gs --reconstruction-weight 1 --endpoint-strain-weight 1 --generation-every 5 --generation-baseline outputs/stage1/dmax_030/best.pt
    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030_v3_gs --reconstruction-weight 1 --endpoint-strain-weight 1 --direction-weight 0.1 --generation-every 5 --generation-baseline outputs/stage1/dmax_030/best.pt

Default generation budget: K=10, 64 steps, cap 5, strain limit 0.30.
Optional --generation-every 10 --generation-steps 128 changes the
protocol; if chosen, use identically for all variants and record it.
Keep Ricci generation budget unchanged (20 candidates, 64 steps, cap 5)
for comparison with previous results; matching checkpoint rollout
resolution to deployment is preferred for the primary experiment.

Outputs: generation_baseline.json, generation_history.jsonl (raw per-path
and draw metrics), generation_selection.json (epoch summary and status),
generation_checkpoints/epoch_*.pt, best.pt = best_total.pt,
best_direction.pt, best_reconstruction.pt, best_generation_unconstrained.pt,
best_generation.pt (only if feasible), last.pt. metrics.json continues
to describe the legacy total-loss checkpoint; do not mistake these
metrics for generation-selected results. Retain all sampled epochs for
validation-only sensitivity analysis. No use of Ricci or Smidt test
for checkpoint selection. The GS runs and Ricci generation are complete (README); independent regression test execution is not established here.

If generation_selection.json reports selected, evaluate locked checkpoints
with the existing evaluate_flow command, e.g.:

    python -m models.stage1.evaluate_flow --benchmark data/generated/stage1/ricci_benchmark/benchmark.json --dmax-030 outputs/stage1/dmax_030_v3_gs/best_generation.pt --out outputs/stage1/ricci_B_v3_gs --candidates 20 --steps 64 --cap-factor 5

Repeat for V1/V2, using their corresponding directories. Report both
constrained and unconstrained diagnostics, but do not select using Ricci.

## 2026-12-09 — GS result and specification decision

V1/V2/V3 selected epochs 70/65/100, Ricci mean cosine
0.21454/0.33346/0.32104, mean RMSD 0.34092/0.32438/0.32668 Å.
V2 epoch 40 unconstrained maximum exceeded the strain guardrail; epoch 65
was feasible selection. No nonpolar success. First-ten mutual cosine
0.82548/0.85536/0.91033; centroid beat no oracle best-of-10 candidate.
Retain all models and results; no Ricci-based checkpoint selection.
Next: standalone mathematical specification and numerical audit, not
candidate clustering/branching or GAN. See [STAGE1_SPECIFICATION.md](STAGE1_SPECIFICATION.md).
