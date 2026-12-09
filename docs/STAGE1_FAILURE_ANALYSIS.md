# Stage 1 / 1.5 — velocity-field failure analysis roadmap

**2026-12-09 | active empirical research protocol | no refitting yet**

## 1. Scientific question and invariants

Why does the learned conditional velocity field depart from the specified
polar-to-nonpolar deformation flow? Which defects are introduced by the
training formulation, which arise from representation, optimization or
generalization, and which survive error transport to the endpoint?

The purpose is not to maximize an isolated score by post-hoc tuning.
Keep the original goal of accurate, chemically informed, potentially
one-to-many nonpolar reference generation. Smidt aligned paths are static
interpolations, not physical time trajectories or minimum-energy paths.
The archived endpoint is a known reference, not the unique possible
nonpolar parent of every polar input.

Freeze the existing V1/V2/V3 and GS checkpoints, dataset and split hashes,
site mapping, fixed-reference metric, solver defaults and prior settings.
Do not discard difficult structures, alter cohort membership, or add a
new loss based on a single case. Keep all negative results and failed
runs. The mathematical baseline is STAGE1_SPECIFICATION.md; implementation
and command contract are STAGE1_AUDIT.md. This roadmap specifies additional
experiments, not a replacement architecture.

## 2. Evidence so far (development only)

- Ricci 15-pair GS pilots: V1/V2/V3 mean direction cosine
  0.21454/0.33346/0.32104; first-ten mutual cosine 0.82548/0.85536/0.91033.
  No nonpolar successes. Reproducible candidate agreement is not evidence
  of correctness or of coverage of distinct parent modes. These patterns
  motivate investigation of systematic bias versus stochastic dispersion.
- H2O mp-557082 (36 atoms) was the first validation path, not chemically
  selected. V2-GS epoch 65, two candidates, seed 42. The prior reported
  smoke and 64-step instantaneous audits completed with vector telescoping
  closure of order 1e-8. The 16-step smoke numerical discrepancy was about
  0.00114 Å versus structural RMSD 0.43706 Å; it is not a general solver
  conclusion. At Euler64, teacher-forced joint speed ratio about 0.1125
  and cosine 0.07885; time-aligned on-policy cosine -0.08859. Pair distance
  grew about 26.2%, with positive observed coordinate quotients.
- In the projected/unprojected Euler64 pilot, reported endpoint RMSD
  remained 0.43713 Å. Reference restart states crossed predicted caps even
  though base generation had no cap hits. Unpropagated residual relative
  error changed from about 318% to 7.81%; tangent-transported relative
  error from 1.93% to 0.45%. This measures reconstruction of a known
  residual, not improved generation. No independent intervention or
  tangent scale-convergence study yet.
- In the unprojected case the last eighth contributed approximately
  12.09% of signed endpoint projection; no special terminal dominance
  was seen in that case. Earlier failures may be important.
- All above are prior development reports, not new runs in this commit.
  Full A results and full unit-test status have not been supplied.

## 3. What is prescribed versus what is learned

The representation, path law, prior parameterization, metric, objective,
architecture and integration/projection policy are design decisions.
The learned parameters determine the actual field v_theta, its velocity
magnitudes and directions, and its state sensitivity J_theta=D_X v_theta.
We do not choose the learned Jacobian in advance. The prior scale head
also learns input-dependent scales; shared standard-normal seeds do not
imply identical initial Cartesian displacements between checkpoints.

For a fixed single-target coordinate conditional path, the oracle is
v*=qdot+(dot_sigma/sigma)(U-q). Its coordinate Jacobian is
(dot_sigma/sigma) I. With sigma=1-t it contracts coordinate differences
by (1-t)/(1-s). This is a comparison oracle, not the full learned
coordinate-strain Jacobian or a multi-parent marginal field.
At fixed reference metric, decompose local velocity defect into signed
longitudinal and transverse components; ordinary MSE already contains
both. Low transverse energy may simply mean low predicted speed.
Analyze all of: norm ratio, signed projection, cosine, negative
projection, squared errors, coverage, and coordinate/strain components.
State sensitivity is a distinct diagnostic: the field value can be
correct on reference states and still respond incorrectly off path.

Observed pairwise contraction, velocity perturbation responses and
finite differences probe state sensitivity; none alone proves a global
one-sided Lipschitz bound. Component-only quotients can be affected by
cross-component coupling and tiny denominators. Use absolute differences
and defined coverage. Do not force contraction globally: collapse of
all draws to one observed reference is not the one-to-many goal.

## 4. Common protocol and evidence contract

Population unit: aligned path, with composition/prototype grouping
where possible; repeated draws and integration frames are correlated.
Use existing B train 59, validation 22, historically inspected test 22.
Validation is development data; Ricci 15 remains a reused development
benchmark. No new independent test acquisition needed for A–E.
Freeze the final method before opening a new independent set.

A uses Euler64, 8 windows, K=10, seed 42, cap factor 5, strain limit
0.30, ell=1 Å and gamma=1 (diagnostic values only). Preserve the original
paths and split hashes and checkpoint provenance. Record generated and
audit coverage separately. Keep identical standard normal draws for each
path across checkpoints; report actual initial noise norms and scales.
For stronger isolation of field sensitivity, repeat targeted comparisons
using exactly the same initial U,E and reference noise across fields
in addition to their native priors. This matched-state option is not yet
implemented in the current CLI. Never use target-dependent prior scales
at deployment.

For all experiments archive protocol.json, summary.json, draws.jsonl,
contraction.jsonl and console/test logs in separate output directories.
Use path-macro means, medians, ranges, per-path paired differences, and
where sample size permits composition-group bootstrap intervals.
Report missing/undefined quantities explicitly, not as zero.
Separate initial clipping, base rollout clipping and restart clipping.
Preserve clean-target versus noisy-conditional errors. Finite coverage
is not geometry or nonpolar validity.

Use a second independent latent bank (proposed seed 43) to check stability
after initial common-bank comparisons. Report observed direction and
magnitude at both teacher-forced and generated states; time-aligned
on-policy reference velocity is a diagnostic, not an oracle label at
arbitrary generated states. For oracle off-path defect compute the
coordinate oracle at the generated coordinate for t<1, separately.

## 5. Experiments A–E

### A — population audit (current)

All 22 validation paths, 10 draws, six checkpoints:
V1/V2/V3 best total epochs 47/37/22, GS epochs 70/65/100.
Total 1320 draws, nominal 718080 field calls with default audit.
Existing audit_flow.py and six-model loop in STAGE1_AUDIT.md suffice.

Check identity baseline and original generation summaries on matched
validation draws where available. Report per-path velocity fidelity,
candidate bias/dispersion, action/length, contraction curves and signed
endpoint attribution for eight equal windows. Inspect low/high distortion
and strain, composition and atom count. For a fixed reference, squared
endpoint error equals squared error of the candidate mean plus candidate
dispersion (using one common chart and metric). This separates systematic
reference-relative bias from spread, not coverage of all valid parents.
Record zero/near-zero reference speed coverage, not only cosine means.

Output: complete paired population matrix and a list of observed
failure regimes, including exceptions. Do not choose a winner from
Ricci or an isolated structure.

### B — chemical and structural diversity (after A)

Select a small case panel from A using declared rules and retain the
whole population in A. Proposed 6–8 unique paths including H2O as the
existing anchor, low/median/high reference-relative endpoint error,
strong contraction/expansion when present, a multi-element example,
and a high-strain example. Fix the ranking definitions in advance of
fine probes (e.g. V2-GS anchor; endpoint error relative to identity,
end/start coordinate distance, reference strain). Resolve overlapping
categories by next ranked distinct path and path-ID tie break. Report
when a regime does not exist. Freeze and save the actual IDs before
running B. This purposive panel is for mechanism, not population
prevalence or independent validation.

Use Euler64 with 64 windows, fixed draw IDs (proposed first two for
fine probes, all ten for coarse context), identical checkpoint(s) and
both cap policies. Start with V2-GS for continuity, then compare
V1/V3 GS on the same panel. Probe source/destination species and strain,
parallel/transverse response, reference quadrature and projections.
Centered species masks include gauge compensation; they do not prove
element-specific causality. Contrast response norms with signed endpoint
projections and exact nonlinear vector contributions. Preserve all
failed probes. Compare finite-difference scale convergence under E.

Explicit repeatable --path-id selection and selected IDs in protocol.json
are now implemented (see STAGE1_SERVER_CAMPAIGN.md). --limit-paths just
selects a prefix and must not be used as a chemical selection mechanism.
No need to edit the dataset or split.

### C — checkpoint evolution (after A; can run alongside B)

Use saved generation_checkpoints/epoch_0005.pt, epoch_0020.pt,
epoch_0040.pt, epoch_0060.pt, epoch_0080.pt, epoch_0100.pt for each
of V1/V2/V3, plus existing total/GS snapshots from A. Check actual
snapshot availability and hashes; reuse identical results rather than
repeating exact duplicate checkpoints. No retraining or reconstructing
missing weights. The current CLI accepts any compatible saved checkpoint.

First use the A budget and all validation paths at these epochs.
An epoch x flow-time matrix is distinct from the within-generation
trajectory. Compare velocity magnitude/direction and state sensitivity
over both axes, alongside training component losses, optimizer updates
and native prior scales. Same seeds alone do not isolate changing prior;
run matched initial states on a selected subset after support is added.
Use the independent latent bank on prespecified checkpoints to check
whether improvements survive seed change. No new checkpoint-selection
rule until the evidence is reviewed.

Output: evolution curves, plateau/regression regimes, whether lower
training loss corresponds to better on-policy generation, and how
V1/V2/V3 auxiliary supervision changes the pattern.

### D — fitting versus generalization (after A)

Add an explicit train/validation partition option with checkpoint/data
provenance checks; validation remains the default and do not enable
test-based model selection. Report all 59 B training paths and 22
validation paths separately for the same six checkpoints and budget.
The B training cohort is distortion-limited, while validation spans
the full range; compare matched distortion/strain/size and chemistry
strata within common support. Keep unmatched strata visible; a raw
train-validation gap is not a clean generalization estimate.

If teacher-forced errors remain high on training paths, investigate
label/path consistency, representation, capacity, objective balance
and optimization. Low training error with higher matched validation
error supports a generalization hypothesis, not proof of its cause.
Low teacher-forced error with poor on-policy behavior motivates
off-path perturbation and state-sensitivity controls.
A small-set overfit / known-field synthetic fit and gradient diagnostics
are later controlled tests if the frozen audit warrants them; they
are not part of this no-refit stage.

Train partition and explicit path-ID selection are implemented.
Matched-state comparisons still require diagnostic support.
Record path membership and never leak validation targets into training.

### E — numerical, projection and terminal-window controls

The H2O projected/unprojected pilots are a starting point, not a
population-level conclusion. Use the B panel and extend to all paths
with base audit where evidence warrants. Compare:
- Euler/Heun/RK4 at matched NFE and same actual initial state. Same-field
  refined reference must satisfy both declared convergence tolerances;
  refine further or record failure. Distinguish a projected algorithm
  discrepancy from the unprojected ODE's integration discrepancy.
- Cap policies with native initial states, plus matched actual initial
  states to isolate later projection. Log reference cap violations and
  restart corrections, separate from base generation cap hits.
- Central differences at eta=0.025,0.05,0.1 on matched draws. Test
  linear-response error against exact restart vectors, including
  unpropagated signed sums, and normalized magnitude/cosine, not merely
  additive closure. A useful attribution must predict independent
  matched-norm perturbations/interventions, not just reproduce an
  endpoint with access to the known path.
- Time bins: report every eighth, final eighth, final 1/16 and final
  1/32 where resolved by the 64-step grid; compare equally wide earlier
  bins and raw signed vector norms, not just percentages. Zero endpoint
  denominator makes signed shares undefined. Check oracle-on-policy
  defect and pair distances, sensitivity to resolution and projection.
  Terminal dominance is a hypothesis, not an assumed outcome.

Existing CLI supports --numerical-refinement, --solver-sweep,
--unprojected, --tangent-eps, --source-transport and
--instantaneous-transport. Explicit shared initial states, independent
intervention tests, reference feasibility logging, and direct oracle
off-path defect reporting require small diagnostic extensions or
postprocessing. No field architecture modification is authorized here.

## 6. Open mathematical feedback (review after A–E)

Retain the conditional theorem in section 7.1: for the single-target
coordinate oracle and uniformly bounded on-policy defect, the forcing
bound B(1-t)log(1/(1-t)) tends to zero. Boundedness through the terminal
limit is not established for the network and must not be assumed.
For each fixed truncated interval [0,1-eta], use the bound only with
a justified finite defect estimate. A time-uniform finite Lipschitz
constant L_theta on a region cannot match the singular coordinate
oracle's state derivative there once 1/(1-t)>L_theta. This is a
field-approximation restriction, not a proof of terminal dominance
or of unbounded defect along every learned trajectory: the region may
shrink and individual paths may approach the reference sufficiently
fast. If the coordinate discrepancy to q has nonzero terminal limit
and learned velocity and qdot remain bounded, the oracle mismatch
diverges along that path. Verify these assumptions; do not substitute
oracle mu for learned mu in the teacher-forced bound.
Report terminal windows under E and compare earlier intervals.
This feedback is logged for review; no change to the baseline equations
or adoption of positive terminal noise solely from this hypothesis.

## 7. Integrated evidence and refit decision gate

| Candidate root cause | Evidence required before intervention |
| --- | --- |
| Data alignment/path/target formulation | Label finite differences, fixed mapping, archive-vs-linear differences, small-set/oracle tests; physical interpretation limitations |
| Exploration prior or scale head | Actual noise budgets and scale calibration, bias/spread across draws, matched-state field comparison; uniform/frozen-scale/zero-noise controls later |
| Objective or loss weighting | Training component/gradient and epoch evidence; magnitude/direction/strain trade-offs; fixed-data ablation |
| Representation/capacity | Permutation/PBC/rotation/basis tests; known-field fit and small-set overfit with optimized controls |
| Statistical generalization | Train-validation comparisons within common support, group-aware uncertainty, data-size/coverage analysis |
| State sensitivity and off-path feedback | Teacher-forced vs generated gap, observed contraction, local response and independent intervention evidence |
| Numerical/projection artifact | Same-field solver convergence, cap feasibility and matched-state projected/unprojected comparisons |
| Terminal schedule mismatch | Time-resolved evidence and validated assumptions from E; then a controlled positive-noise V1 refit if justified |

These explanations may coexist. Magnitude and direction are symptoms,
not complete causal mechanisms. Consistent failure is useful because it
can be falsified and investigated, not because consistency alone implies
proximity to the correct solution.

After A–E, write one integrated report with observations, alternative
explanations, counterevidence, limitations and prioritized interventions.
Only then review the mathematical specification and decide the next
code/fit. Retain the existing CFM architecture as the baseline; change
a single factor at a time, including path/prior/metric calibration,
direct regression, fixed-scale comparisons, sigma_min or loss changes
when warranted. Distinguish a successful diagnosis from a successful
generator. Use the existing Gate C requirements and repeat seeds.
No arbitrary universal cosine/RMSD target or post-hoc exclusion.

Stage 2 remains conditional on evidence that reference-free flow-history
features improve residual correction beyond an endpoint-only supervised
baseline. No reference-dependent label at inference. Branching and GAN
are not presumed solutions to Stage 1 errors. Final nonpolar screening,
independent evaluation and DFT validation remain required.

## 8. Execution order and current implementation boundary

A now; prepare B/D selectors and matched-state diagnostic support
only after reviewing A's outputs and fixing the panel protocol. C can
use saved snapshots without new training; E expands the existing pilot.
The proposed counts, epoch grid, secondary seed, selection rules and
intervention controls are planning choices, not measured optima.
No repository code or model weights changed by this documentation update.
No new test or audit run was performed. Preserve the frozen experimental
artifacts on the local server.

## Server capacity update

Four concurrent 24-core jobs and queued submissions are available.
[STAGE1_SERVER_CAMPAIGN.md](STAGE1_SERVER_CAMPAIGN.md) expands C to
all saved 5-epoch snapshots, keeps full D and an independent latent
bank, and plans population-level E controls before fine attribution.
The original A–E evidence gates and no-refit rule remain in force.
The new partition/path selection CLI is diagnostic only. No scheduler
assumption, no new training, no change to the model or split.
