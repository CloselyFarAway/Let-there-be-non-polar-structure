# Stage 1 mathematical audit — implementation runbook

Implementation of the pre-Stage 2 diagnostic specification. Defaults of
legacy training/sampling are preserved for finite states. No GAN, branching,
action regularizer, new directional loss or automatic checkpoint selection
from attribution. No real-data fit performed here.

## Implementation

- flow.py: exact conditional state/velocity for archive or endpoint-linear
  path, sigma_min, species or matched-power uniform prior. Shared absolute
  time step maps Euler/Heun/RK4; optional unprojected diagnostics.
- deformation_metric.py, velocity_diagnostics.py, contraction.py:
  fixed-reference metric, action/length, covariance, instantaneous error
  decomposition, observed pair contraction; per-site reference-free
  velocity total variation adapted from Yin (2026), Definition 1.
- path_attribution.py: nonlinear suffix restarts, initial mismatch and
  signed vector closure; optional central-difference directional transport
  on window secant defects, NOT instantaneous velocity components.
  Source probes split into centered species masks and strain, measure
  response at each destination species; gauge compensation affects other
  sites and interactions make tangent results approximate.
- audit_flow.py: fixed-checkpoint Smidt validation only, same draws as GS
  (draw_seed); archive/conditional vs clean and optional refined numerical
  reference; per-draw and per-path macro data. Optional matched-NFE solver
  sweep. Separate projected algorithm discrepancy from unprojected solve.
- tests/test_flow_specification.py: analytical and synthetic checks,
  including legacy Euler arithmetic, nonlinear closure, covariance,
  observed symmetries and audit smoke. Full cell-basis network covariance
  is not guaranteed; metric basis transform tested, full model basis
  audit still needed.

## Local execution (PowerShell)

Run tests before data fitting:

    git pull origin main
    python -m unittest discover -s tests -p "test_flow_specification.py" -v
    python -m unittest discover -s tests -p "test_stage1_flow.py" -v
    python -m unittest discover -s tests -p "test_direction_flow.py" -v
    python -m unittest discover -s tests -p "test_generation_selection.py" -v

Smoke (2 candidates on first validation path; not a research result):

    python -m models.stage1.audit_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --checkpoint outputs/stage1/dmax_030_v2_gs/best_generation.pt --out outputs/stage1/audit_v2gs_smoke --limit-paths 1 --candidates 2 --steps 16 --windows 4 --numerical-refinement 2 --tangent-eps 0.05

Main structural audit, six fixed checkpoints, 22 x 10 draws, Euler64,
8 windows, cap5, strain .30. Do not select models using Ricci.

    foreach ($v in 1..3) { python -m models.stage1.audit_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --checkpoint "outputs/stage1/dmax_030_v${v}_gs/best_total.pt" --out "outputs/stage1/audit_v${v}_total"; if ($LASTEXITCODE -ne 0) { break }; python -m models.stage1.audit_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --checkpoint "outputs/stage1/dmax_030_v${v}_gs/best_generation.pt" --out "outputs/stage1/audit_v${v}_gs"; if ($LASTEXITCODE -ne 0) { break } }

Optional numerical audit: append --numerical-refinement 2 --solver-sweep
to a NEW output directory. Heun128 vs Heun256 for 64 base steps; only
attribute to numerical reference if both endpoint tolerances pass
(default .001 Å and .001 strain). Endpoint agreement is a necessary
practical criterion, not proof of continuous exactness. Compare
--unprojected separately (both caps disabled; no claim of same projected
initial condition). To test directional transport add --tangent-eps 0.05;
repeat with 0.025 and 0.1 at same draws to check linear response. Add
--source-transport only if required; costs more suffix rollouts.
Reference-dependent diagnostic labels never enter inference. All flags
and defaults in protocol.json; output directories must be new.

Raw draws.jsonl includes unwrapped states and velocities, coordinate/
strain and species errors, action, local defects, propagated vectors,
signed shares, initial mismatch, numerical data (if requested).
contraction.jsonl records every observed pair/time with undefined
quotients null. summary.json macro averages finite paths and reports
coverage; failures remain in raw files. GT-free flow complexity is
velocity total variation, not a validated structural-error predictor.
No physical geometry or symmetry claim from finite coverage. Numerical
safety limit on strain norm (default 10) raises a recorded failure,
never silently projects. Full audit can be costly; smoke first.

## Controlled refits after audit

Existing default is archive, species, sigma_min=0. CLI options:
--path-kind linear, --prior-kind uniform, --sigma-min 0.05.
Uniform uses same mean squared pre-centered scales per input; the
learned scale head still evolves, so this is a joint-prior ablation,
not a frozen-scale estimator experiment. Use identical architecture,
seed, split, optimizer and GS settings. Positive terminal noise is
restricted to V1 (nonzero endpoint weights rejected). GS score and
Ricci evaluation still compare to clean target. A sigma_min change
requires retraining, not a sampling-only parameter. Example pair:

    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/spec_v1_sigma0 --generation-every 5 --generation-baseline outputs/stage1/dmax_030/best.pt
    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/spec_v1_sigma005 --sigma-min 0.05 --generation-every 5 --generation-baseline outputs/stage1/dmax_030/best.pt

Use archive-vs-linear path differences in summary before training the
linear comparator. Do not bundle prior/path/schedule changes. Metric
ell/gamma are diagnostics; legacy lattice_weight remains training knob.
Further calibration, fixed prior, regression comparator, full basis
network audit and independently controlled transport interventions
remain next work; no learned field/novelty claim.

### Optional instantaneous error transport

Use --solver euler --windows 64 --steps 64 --tangent-eps 0.05
--instantaneous-transport only on a small predeclared pilot first.
At each step, the local defect is split into h times the instantaneous
parallel/perpendicular velocity residual, reference quadrature residual,
and post-Euler projection correction. This local vector partition is
exact up to arithmetic; suffix central differences are only first-order
transport, with measured closure against the full response. Unlike the
8-window secant probe, this uses the actual conditional velocity tangent.
For a zero target direction the whole velocity residual is separate.
This option is intentionally not default (many thousands of calls/draw).
Numerical-reference attribution continues to use window secants.
summary.json also contains macro_time and macro_windows (path means,
finite-only), while raw draw coverage and per-path results remain visible.

## Validation status at implementation

Independent local float64 synthetic calculations of the same equations and
shared-step arithmetic (not execution of the repository test suite) gave:
centered covariance rank 6 for N=3 and trace 0.72; projection decomposition
closure 1.04e-17; linear oracle endpoint metric error 7.06e-18 at epsilon=0
and 1.86e-17 at epsilon=.05; observed initial mu -1 and -.95; smooth
8-step Euler/Heun/RK4 error 3.20e-2 / 1.35e-3 / 1.05e-6; nonlinear
projected restart closure 4.73e-18, signed shares sum 1.0000000000000002;
instantaneous Euler local partition max closure 2.07e-17. These validate
algebra/illustrative numerical behavior, not learned-model performance.
Direct checkout in the execution environment failed (GitHub DNS not
available), so repository unit tests and the real Smidt audit are not
reported as run. Execute local regression tests before further fitting.

Coverage: generated counts finite completed base rollouts; finite counts
completed core structural diagnostics including suffix attribution. Thus
failure of a reference restart is not mislabeled as generation failure.
Default cost per draw without optional probes: 64 baseline steps + 288
suffix steps + 64 local window steps + 128 teacher/on-policy velocity calls
= 544 field calls (excluding polar context/scale head). For 22 x 10 draws,
119,680 calls per checkpoint, 718,080 for six. Optional fine-solver sweep,
source and instantaneous transport cost substantially more; use a small
predeclared pilot before full runs.

## Active experiment sequence (2026-12-09)

The single-path smoke and projected/unprojected instantaneous pilots have
been reported complete; full regression-test status and A results remain
unverified here. Follow [STAGE1_FAILURE_ANALYSIS.md](STAGE1_FAILURE_ANALYSIS.md)
for A–E before controlled refits. A and compatible saved-epoch C audits
use existing commands. B requires explicit path selection; D requires
train partition support; matched actual initial states across checkpoints
and selected independent interventions require diagnostic extensions.
Do not use --limit-paths as a chemistry selector or change the split to
run training diagnostics. The commands under controlled refits are
retained for later use, not the immediate next step.

## Server execution update

See [STAGE1_SERVER_CAMPAIGN.md](STAGE1_SERVER_CAMPAIGN.md). The CLI now
supports --partition train or validation and repeatable --path-id within
that fixed cohort partition; protocol records the exact selected IDs.
No test partition. --limit-paths is incompatible with explicit IDs.
Previous notes that these selectors are pending are superseded.
