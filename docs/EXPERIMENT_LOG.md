# Experiment and decision log

Append new experiments instead of rewriting past observations. Record date,
commit, source hashes, dependency versions, exact commands, splits, numerical
settings, results, failures, interpretation and next action. Distinguish
implemented code, synthetic tests, real-data experiments and hypotheses.

## 2026-12-06 — source acquisition and endpoint preparation

### Historical preparation audit (before multi-parent support)

| Metric | Initial run | After strain-cap adjustment |
| --- | ---: | ---: |
| Unique polar IDs | 177 | 177 |
| Ready polar IDs | 123 | 143 |
| Held polar IDs | 54 | 34 |
| ambiguous_parent | 19 | 19 |
| alignment_failed | 6 | 6 |
| target_strain_exceeds_cap | 20 | 0 |
| atom_limit | 2 | 2 |
| endpoint_symmetry | 4 | 4 |
| incompatible_cell_sizes | 3 | 3 |

These are user-provided local audit results from the previous **polar-ID-based** implementation; exact adjusted strain cap was not recorded here. They are historical, not current results. Removing an exception by relaxing a cap does not validate a label. The new implementation uses pair-level counts and separate polar-ID coverage; compare like with like.

Ambiguous parents were previously rejected by design; they are now evaluated individually. Remaining holds may arise from reference selection, MP database changes, alignment, representation, true symmetry differences or numerical tolerances. No evidence yet that CrystalFlow caused these data failures: its backbone is adapted locally, and preparation directly loads MP structures.

Concrete diagnostic: seed `smidt_0176_mp-27181` (KAuCl4) reports Pc (#7) -> P2_1/c (#14) and links current parent mp-568986. The previous audit saw `7/m -> 7/m`: both endpoints classified as SG #7, point group m, at the chosen tolerance. The historical IDs recorded for this row equal the current IDs, so the discrepancy cannot simply be attributed to an ID replacement. Investigate the downloaded archive structures and tolerance dependence before declaring the reference wrong.

BCS acquisition and reconstruction history: [docs/BCS.md](BCS.md). Previous
endpoint results describe the old preparation pipeline, not the trajectory
flow architecture. Do not interpret them as model failures.

## 2026-12-06 — multiple reference parents and shared evaluator

[b0c97cf](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/commit/b0c97cfa4d6c86045d9dcabbb994ff240a76c445):
pair-based preparation, multi-head reconstruction baseline, Hungarian matching,
provisional symmetry/geometry evaluation. Real-data revised fit not verified.

## 2026-12-06 — source audit

[7d4c551](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/commit/7d4c551bc95e35e8a9335e0c9cb6c44ba4679631):
read-only current MP/archive symmetry sweep and geometry screen; unknown
archive roles explicitly unresolved. No verified full-run result recorded.

## 2026-12-07 — primary model changed from endpoint baseline to flow

[cc7bfbb](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/commit/cc7bfbb3e4e695cf58dea8adf3250c1defa70eef):
added PolarFlow, learned species RMS/max displacement, weighted Cartesian
noise, path-time-conditioned vector fields, lattice strain flow, Euler
sampling, provisional magnitude projection. No endpoint reconstruction loss
in this primary flow training objective. Keep old endpoint model for comparison.
Synthetic tests exist; real-data training and full runtime integration are
not established by the commit alone.

## 2026-12-07 — research direction and original-path source

The researcher clarified that reconstruction is a diagnostic after Stage 1,
not a fixed Stage 2 objective. One-to-many generation must be preserved.
After Stage 1, compare evaluator-driven adversarial learning with optional
set/best-of-K reconstruction; do not preselect its weight. Formal mathematical
analysis of the integrated architecture is planned after GAN implementation,
not represented as a completed proof.

Repository inspection found that Smidt seed mp-27181, workflow
wfid_1562345066.70855532, has five MPContribs archive candidates, while the
authors' original website record has ten distortion frames and completed
static/polarization task labels. The authors' notebook can synthesize
visualization frames for incomplete workflows, so use the original
workflow_data.json.gz static structures, not visualization JSON as training
ground truth. Source revision pinned in [SMIDT_TRAJECTORIES.md](SMIDT_TRAJECTORIES.md).
Adapter implementation added; actual archive ingestion counts and fitting
results are pending. No change to the neural model in this step.

## Template for next run

- Date / Git commit:
- Source file SHA256 / upstream revision:
- Command / environment:
- Rows / unique polar IDs / distinct source workflows / frames:
- Held reasons / symmetry sensitivity / mapping diagnostics:
- Training split / checkpoint:
- Flow loss / generated structure RMSD / unique valid parent coverage:
- Interpretation (observed, hypothesis, unresolved):
- Next action:

## 2026-12-07 — distortion cohorts and cross-source overlap gate

Decision: keep the curated workbook as property-oriented provenance; use
full Smidt source metadata and original verified smooth paths for the
three Stage 1 cohorts (internal maximum displacement <0.1 Å, <0.3 Å,
all smooth). Compare the same polarization-stratified Ricci endpoint
benchmark after leakage screening. Reconstruction is an evaluation metric,
not a new flow objective. Before examining overlap counts, implement a
reproducible full-source metadata audit with known aliases, reduced
composition and normalized polar space group. No real audit result is
claimed in this entry. Structural/prototype review, cohort ingestion,
fixed-split training and endpoint evaluation remain pending.

## 2026-12-07 — implement complete Stage 1 pilot workflow before real runs

Implemented full original Smidt source joins (workflow ID, distortion CID,
historical endpoints, smooth/completed category), distortion metrics,
fixed composition/known-alias split and three training cohort options.
Added Ricci inventory and explicit reviewed polar/relaxed-parent role
mapping, common-cell alignment and fixed polarization-stratified benchmark.
Added three-checkpoint evaluation with fixed sampling budget, centered
internal RMSD, identity baseline, strain error, symmetry/geometry
validation and distinct candidate counts. Architecture and training
objective unchanged. Full end-to-end commands in [STAGE1_PILOT.md](STAGE1_PILOT.md).
Actual data checks and fitting pending; role evidence must be supplied,
and the provisional mapping/symmetry criterion reviewed. Synthetic tests
added; passing real-data integration is not claimed. Equal epochs imply
different update counts, and dataset size is confounded with distortion
range in this first comparison.

## 2026-12-07 — Ricci role inventory and alignment correction

Researcher reports 179 eligible records, 534/537 structures inspected,
178 complete triples and one missing cached triple. External diagnostic
reports a matcher handedness mismatch for 91 provisional role pairs;
reported 171 ready after correction, not independently reproduced here.
Added Ricci-only metric orientation correction, determinant flags, symmetry
recheck and source name retrieval/cache with explicit exact-name dictionary.
No inferred ObjectId order is promoted to verified source evidence. Original
polarization bands and default five per band unchanged. Synthetic regression
tests added; real role labels and revised benchmark run remain unverified.

## 2026-12-07 — exact Ricci source labels verified

User's source_name_audit.json reports 537 named components, 179 each of
polar structure, nonpolar structure and unrelaxed nonpolar structure,
zero missing names and zero query errors. Adopt these exact names as the
Ricci default role dictionary, keep explicit overrides and unknown-label
holds. Record mapping in provenance; expose resolved roles and held reasons
in the console. Real alignment and benchmark completion remain pending.

## 2026-12-08 — Stage 1 pilot and cap 5 ablation

See README and docs/STAGE1_DIRECTION.md for exact aggregate metrics and paired cap ablation. User runs completed all three fits and 900 candidates per cap setting; cap-only relaxation did not improve mean best RMSD. Introduced optional differentiable reconstruction, endpoint strain and masked directional loss; no symmetry constraint by design. Model B V1/V2/V3 controlled comparison is next; no new fit results yet.


## 2026-12-08 — Direction-aware objective results and checkpoint design

V1/V2/V3 Model B Ricci pilot complete: 15 inputs x 20 draws per variant,
mean collective cosine 0.150917/0.191438/0.240369, mean RMSD
0.344102/0.342615/0.336612 Å, no nonpolar successes. V3 strain error
worsens relative to V2. V3 best-total epoch 22 differs from the lowest
8-step validation direction-loss epoch 56; the latter is unsaved and
generation performance is unknown. Preserve this preliminary result.
Adopt generation-aware checkpoint selection as the next design: every
5 epochs, fixed 64-step validation rollouts, raw mean signed cosine,
prespecified reconstruction/strain/coverage guardrails, common seeds
and candidate budget across variants. Original K=5 is the low-cost
option; K=10 proposed for local-server validation. Record multiple
checkpoints and deterministic ties. Candidate-mode clustering and
refinement are separate planned experiments, not a replacement for
fixed-budget validation. See README and STAGE1_DIRECTION.md.
Documentation only; no code changes or new experiments performed.

## 2026-12-08 — Generation-aware checkpoint implementation

Opt-in validation-only rollout selection, K=10, 64 Euler steps, cap 5, every 5 epochs. Same-cohort baseline calibration sets provisional RMSD and strain limits at 1.10 times baseline, requires full finite coverage. Save all evaluated epoch snapshots, total/auxiliary criteria, constrained and unconstrained direction maxima and final checkpoint. No feasible checkpoint is explicitly reported. Training objective, architecture and split unchanged; no symmetry loss or clustering. New regression tests added; local real-data runs pending. See STAGE1_DIRECTION.md.

## 2026-12-09 — GS pilot complete; pre-Stage 2 mathematical specification

GS selections V1/V2/V3 epochs 70/65/100; Ricci direction means
0.21454/0.33346/0.32104, mean internal RMSD 0.34092/0.32438/0.32668 Å.
No nonpolar successes. Four V3-GS candidates reported Cm, rest P1.
Mutual consistency exceeds target accuracy; averaging does not beat the
best raw candidate. These are development findings, not branching tests.
Research decision: supersede deferral of mathematics until after GAN.
Adopt fixed-reference deformation metric/action, species-dependent prior
covariance distinct from metric, exact longitudinal/transverse velocity
error decomposition as a required diagnostic. Deeper velocity error
attribution remains open. First numerical and representation audits
with existing checkpoints; then controlled refits; branching/clustering
and GAN deferred. Ricci 15 is reused development data; independent set
can be built later. See STAGE1_SPECIFICATION.md for proposed implementation,
assumptions and gates. Documentation-only; no tests or fitting performed.

## 2026-12-09 — Literature review and error-transport specification

Classical variational/Gröbner–Alekseev and Lady Windermere fan precedents
identified; Yin (2026) generative ODE integration-error preprint is closely
related but uses same-field numerical reference. Adopt one-sided
Lipschitz/log norm, linear baseline, positive terminal-noise controlled
V1 proposal, reference restart telescoping (including initial mismatch),
and signed temporal attribution with nonlinear/causal limits. Add
contraction and path attribution tests to Gates A/B; reference-dependent
labels cannot be inference inputs. No novelty claim for generic identity.
README and specification updated; no model code or fitting changed.

## 2026-12-09 — Core mathematical diagnostic implementation

Shared absolute-time Euler/Heun/RK4 map, deformation metric/action,
velocity projection, observed contraction, reference restart and optional
window secant/source finite difference transport, validation audit CLI,
controlled sigma_min/path/prior options. Legacy defaults retained; no GAN
or new objective regularizer. Synthetic tests added, actual Smidt audit
and new fitting pending. See STAGE1_AUDIT.md.

Independent float64 algebra/solver checks passed (details in STAGE1_AUDIT.md); repository test suite not run because direct checkout unavailable. Separate base generation and diagnostic coverage. No new Smidt or Ricci fit.

## 2026-12-09 — Freeze baselines; velocity-field root-cause roadmap

Reported H2O smoke and projected/unprojected fine audits completed. H2O
was the first validation path, not a representative chemistry selection.
Velocity magnitude/direction mismatch and positive pairwise coordinate
quotients persist with caps removed; tangent reconstruction improves in
that case, not the actual endpoint. Do not infer model-wide causation.
Adopt A population, B chemical/structural case panel, C saved-epoch
trajectory evolution, D train/validation common-support analysis, and
E solver/projection/terminal controls before refitting. Learned state
sensitivity is not prescribed; distinguish oracle from network.
Record terminal bounded-defect feedback as open, not a proof of terminal
dominance. Existing CFM baseline, split, checkpoints, objectives and
mathematical specification unchanged. See STAGE1_FAILURE_ANALYSIS.md.
Documentation only; no new tests, fitting or audit performed.

## 2026-12-09 — Local server campaign

Researcher reports four concurrent 24-core jobs with further queued jobs.
Expand C to saved five-epoch snapshots and plan full D, second latent
bank and projected/unprojected E population controls. Add explicit
train/validation and repeatable path-ID audit selectors, protocol path
membership and prior scale/cap records; no model or data changes.
Server manifest is scheduler-independent; no jobs submitted here.
Tests added, not yet executed on the server. See STAGE1_SERVER_CAMPAIGN.md.
