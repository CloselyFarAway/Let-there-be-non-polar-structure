# Let there be non-polar structure

**Research project | current status: 2026-12-09 — Stage 1/1.5 velocity-field failure analysis before Stage 2**

Discover plausible nonpolar reference structures from known polar crystals
using scientifically informed stochastic generation and low-cost
crystallographic evaluation, then screen the Materials Project polar
population and validate promising candidates with first-principles
polarization and switching-barrier calculations.

## 1. Scientific direction (paper)

The central problem is accurate and diverse nonpolar parent discovery,
not unrestricted crystal generation or nonlinear switching-path prediction.
Species-dependent displacement magnitude provides a physical prior for
noise-based exploration; crystallographic rules provide an inexpensive
external evaluator. The hypothesis is that combining these insights can
improve data efficiency and candidate precision. Stage 1 learns trajectory
flow; Stage 2 will study evaluator-informed adversarial refinement. The
model does not yet establish physical validity or discovery performance.

**Do not fix Stage 2 reconstruction loss in advance.** Measure Stage 1
reconstruction and nonpolar validity independently, then decide whether
the GAN uses no, weak, or stronger set/best-of-K reconstruction. Retain
one-to-many generation. Mathematical specification and verification of the standalone CFM now
precede Stage 2 design. The integrated model will receive a separate
specification. Retain the CrystalFlow/DiffCSP-inspired architecture as a
starting point, not as a proof of the adapted flow's properties.

[Scientific motivation, hypotheses, paper outline and references](docs/RESEARCH.md)

## 2. Current step — Stage 1 / 1.5 velocity-field failure analysis (pre-Stage 2)

**Current priority:** identify why the learned velocity field departs from
the specified conditional crystal deformation flow, and determine which
errors survive to the generated endpoint. Freeze the existing architecture,
data, objectives and checkpoints during diagnosis. Do not redesign the
model in response to an isolated failed material or promising diagnostic.

The original objective remains accurate and diverse nonpolar parent
discovery. The CFM mathematics is the reference for investigation, not
a guarantee that the network learns the desired field. Repeatable behavior
under stochastic exploration is useful evidence of a systematic pattern,
not yet evidence of physically correct deformation or distinct parent modes.

[Active research roadmap: experiments A–E, root-cause hypotheses and decision gates](docs/STAGE1_FAILURE_ANALYSIS.md)

[Current mathematical specification and next experiment gates](docs/STAGE1_SPECIFICATION.md)

| Work | Status |
| --- | --- |
| Seed paths, cohorts, development benchmark | Pilot complete |
| Stage 1 trajectory CFM / cap study | Pilot complete |
| Stage 1.5 direction loss / generation-aware selection | Pilot complete |
| Deformation-space mathematical specification | Adopted baseline; further feedback logged, not yet adopted |
| Mathematical audit smoke and projected/unprojected instantaneous pilot | Completed on one H2O validation path, two draws; not representative |
| A — six-checkpoint validation audit | Current; full results pending |
| B — chemical/structural diversity; C — checkpoint evolution | Planned |
| D — train vs validation; E — numerical/projection/terminal controls | Planned; partition/path selectors implemented; matched-state controls pending |
| Integrated root-cause analysis and specification review | Before controlled refitting |
| Controlled prior/path/metric refits | After audits |
| Candidate convergence / optional branching | Deferred |
| Stage 2 residual refinement / GAN | Design open |
| Independent final evaluation, MP screening, DFT | Later |

### Adopted mathematical foundation

For X=(U,E), centered unwrapped fractional displacement and symmetric
relative log-strain in the polar reference cell, adopt

~~~math
\|\delta X\|_g^2=\frac{\|\delta U L_p\|_F^2}{N\ell^2}+\gamma\|\delta E\|_F^2,
\qquad \mathcal A_g[X]=\int_0^1\|\dot X_t\|_g^2dt.
~~~

Keep species-dependent noise covariance separate from the metric cost.
Adopt instantaneous velocity decomposition for nonzero u_t:

~~~math
n_t=u_t/\|u_t\|_g,\quad a_t=\langle v_\theta,n_t\rangle_g,\quad
b_t=v_\theta-a_tn_t,\quad
\|v_\theta-u_t\|_g^2=(a_t-\|u_t\|_g)^2+\|b_t\|_g^2.
~~~

Measure longitudinal error (including sign reversal), transverse error,
signed cosine, speed and coverage over flow time, separately for
teacher-forced and generated trajectories. This is an exact diagnostic,
not a new loss. The metric/action definitions are adopted; ell and gamma
are not calibrated, and no action regularizer is adopted yet. The deeper
velocity error taxonomy and quantitative attribution remain open.
See the specification for prior covariance, exact CFM risk decomposition,
lattice gauge, path error propagation, and verification protocol.

### Error transport and attribution — literature-grounded extension

Adopt the one-sided Lipschitz/logarithmic norm bound rather than relying
only on a nonnegative Lipschitz constant. Single-target coordinate
oracle: mu=dot_sigma/sigma, pair distance scales by sigma(t)/sigma(s).
This explains ideal zero-terminal-noise collapse, not learned-field or
multi-parent contraction. Linear remains baseline; positive terminal
noise is a proposed controlled V1 refit, with explicit accuracy/spread
trade-off. Do not change existing checkpoints.

Use classical variational sensitivity / Alekseev–Gröbner and Lady
Windermere's fan as mathematical foundations. For deterministic step
maps F_j, suffix H_j and noisy archive reference q_j,

~~~math
C_j=H_j(q_j)-H_{j+1}(q_{j+1}),\quad
\widehat X_S-q_S=A_{\rm init}+\sum_j C_j.
~~~

A_init accounts for any mismatch at the actual starting state. Exact
vector telescoping, not additive squared error or a unique causal
partition. Analyze 8 windows first, fixed checkpoints/noise/grid,
record contraction, projection corrections and signed contributions.
Known reference states are for diagnostic evaluation only, never
deployment inputs. Compare same-field numerical reference with
archived material path to distinguish different error sources.

Literature: [Hairer et al. (1993)](https://doi.org/10.1007/978-3-540-78862-1),
[EPFL numerical analysis notes](https://www.epfl.ch/labs/anchp/wp-content/uploads/2018/05/AdvancedNA2015.pdf)
(Fig. 2.1, logarithmic norm), [Yin (2026) preprint](https://arxiv.org/abs/2607.16361)
on signed spatial integration-error transport in generative ODEs.
The generic mathematical identities have precedents; our proposed
application is aligned crystal deformation and error-informed
refinement, not a claim of a novel general theorem. See
[specification sections 5–7 and literature notes](docs/STAGE1_SPECIFICATION.md).
Exact identities still need code tests; learned-field behavior,
scientific added value and GAN benefit remain empirical questions.

### Historical Stage 1 and Stage 1.5 pilot results

Stage 1 pilot executed: 200 verified Smidt smooth static paths (2,000 frames),
fixed training cohorts A/B/C = 15/59/156 paths, shared validation/test = 22/22.
Ricci: 179 source roles resolved, 172 aligned pairs ready, 15 selected
(5 per polarization band). Seven held pairs remain excluded.

| Metric (Ricci development, 15 x 20 per model) | A | B | C |
| --- | ---: | ---: | ---: |
| Smidt validation loss | 0.364099 | 0.324800 | 0.164703 |
| Smidt test loss | 0.513121 | 0.467996 | 0.530501 |
| Best RMSD, cap 1.5 (Å) | 0.345461 | 0.331083 | 0.384872 |
| Best RMSD, cap 5 (Å) | 0.346060 | 0.331083 | 0.415969 |
| Mean RMSD, cap 5 (Å) | 0.352404 | 0.344102 | 0.520702 |
| Cap-hit candidates, 1.5 -> 5 | 141 -> 0 | 13 -> 0 | 242 -> 40 |

Identity RMSD = 0.353834 Å. All 900 candidates in each run reported P1
at symprec 0.01 Å; no nonpolar successes. Cap 5 did not improve average
best RMSD. Model B is the current reconstruction baseline, not a validated
nonpolar generator. Direction was not recorded in the original runs.

### Model B objective ablation (completed)

V1: original CFM; V2: endpoint reconstruction and strain (weights 1, 1);
V3: V2 plus masked direction loss (weight 0.1). Same 59/22/22 paths,
architecture, seed 42, 100 epochs, and optimizer; V2/V3 train with 8-step
differentiable rollouts. Ricci generation uses 64 steps, cap 5,
20 candidates per input and the same benchmark/seed.

| Metric (15 inputs, 300 candidates per variant) | V1 | V2 | V3 |
| --- | ---: | ---: | ---: |
| Best-total checkpoint epoch | 47 | 37 | 22 |
| Mean collective direction cosine | 0.150917 | 0.191438 | 0.240369 |
| Mean direction angle (deg) | 80.1109 | 77.3603 | 74.4437 |
| Positive site rate | 61.96% | 64.92% | 70.81% |
| Mean magnitude ratio | 0.212536 | 0.213617 | 0.332296 |
| Best-of-20 RMSD (Å) | 0.331083 | 0.329873 | 0.321129 |
| Mean RMSD (Å) | 0.344102 | 0.342615 | 0.336612 |
| Best oracle-scaled RMSD (Å) | 0.319001 | 0.315855 | 0.314275 |
| Mean strain error | 0.100241 | 0.094619 | 0.108776 |
| Beats identity RMSD | 48.33% | 51.33% | 62.00% |
| Nonpolar geometry successes | 0/300 | 0/300 | 0/300 |

V3 improves mean direction and internal reconstruction in this single-seed
development pilot, but strain error worsens and absolute cosine remains low.
All candidates were reported P1; no cap hits. V3's minimum 8-step validation
direction loss occurred at epoch 56, unlike its total-loss checkpoint at
epoch 22. This is a selection mismatch hypothesis, not evidence that the
epoch-56 checkpoint generates better structures (it was not saved).

### Generation-aware checkpoint selection (completed pilot)

Keep the loss, architecture, split, optimizer and cap fixed. Every 5 epochs
(and at the last epoch), evaluate a frozen model on the 22 Smidt validation
paths with 64-step no-gradient rollouts and a fixed set of standard-normal
latent draws. The earlier K=5 proposal is retained as a low-cost option;
K=10 is the proposed local-server pilot, fixed across epochs and variants.
Select the epoch maximizing mean signed collective direction cosine over
all raw draws, subject to prespecified reconstruction/strain and generation
coverage guardrails. The opt-in implementation calibrates both limits on an
existing same-cohort baseline using the same validation budget (provisional
1.10 factors, full finite coverage). Save total-loss, direction-loss,
reconstruction-loss, constrained and unconstrained generation-selected,
every evaluated epoch, and final checkpoints separately. No feasible result
means no best_generation.pt; do not silently relax guardrails. Do not select on
Ricci or Smidt test. Exact ties need deterministic handling; near-optimal
epochs can be retained as diagnostics, not retrospectively chosen by test
performance.

Candidate clustering/refinement is a separate planned experiment: group
similar aligned displacement and strain states within one input, retain
distinct modes, and compare representatives against raw candidates.
Agreement among generated candidates is not evidence of correctness.
No symmetry loss or projection in Stage 1; Stage 2 GAN will study residual
correction and symmetry restoration. See [Stage 1.5 runbook](docs/STAGE1_DIRECTION.md)
for the selection formula, tie handling, limitations and planned validation.
### Generation-aware selection — results and interpretation

Same training objectives, fixed 22-path Smidt validation, K=10, 64 Euler
steps, every 5 epochs. Ricci generation K=20, 64 steps, cap 5.
Original best-total epochs 47/37/22 reproduced in training histories;
tensor-level identity not checked.

| Metric | V1-GS | V2-GS | V3-GS |
| --- | ---: | ---: | ---: |
| Selected epoch | 70 | 65 | 100 |
| Smidt validation direction score | 0.29458 | 0.30279 | 0.32638 |
| Ricci mean direction cosine | 0.21454 | 0.33346 | 0.32104 |
| Ricci mean RMSD (Å) | 0.34092 | 0.32438 | 0.32668 |
| Ricci best-of-20 RMSD (Å) | 0.33020 | 0.31409 | 0.31732 |
| Ricci positive site rate | 69.02% | 72.80% | 73.94% |
| Nonpolar successes | 0/300 | 0/300 | 0/300 |
| First 10 draws: mutual cosine | 0.82548 | 0.85536 | 0.91033 |
| First 10 draws: pairwise RMSD (Å) | 0.04178 | 0.03965 | 0.03407 |

V2-GS leads collective cosine and RMSD; V3-GS leads site direction and
mutual consistency. Four V3-GS SrGaSiH candidates reported Cm (polar),
the other 896 P1; no independent symmetry recalculation. First-ten
centroid analysis reduced mean RMSD slightly but beat no best-of-10
candidate on 15 inputs. No evidence yet of valid nonpolar generation,
physical pathways or efficacy of branching. Checkpoint snapshots are
not trajectory branch points. All results are single-seed development
experiments. Keep V1/V2/V3 and GS checkpoints unchanged.

### Active roadmap — find the cause of velocity-field deviation

| Experiment | Design | Question | Status |
| --- | --- | --- | --- |
| A. Population audit | 22 validation paths x 10 draws x 6 frozen checkpoints; Euler64, 8 windows | Are the observed errors systematic across materials and objectives? | In progress; existing CLI |
| B. Chemical/structural diversity | 6–8 representative paths, common checkpoints and draws; 64-step instantaneous transport | Which chemistry, distortion, and strain regimes exhibit different failure modes? | Planned; explicit path-ID selection implemented |
| C. Checkpoint evolution | V1/V2/V3 at epochs 5, 20, 40, 60, 80, 100 plus selected checkpoints | When does velocity fidelity and state sensitivity improve or deteriorate during training? | Planned; saved snapshots, existing CLI |
| D. Train vs validation | Same checkpoint, comparable distortion/chemistry strata, full partition statistics | Is the error already present in fitting, or mainly generalization/off-path drift? | Planned; train partition option implemented |
| E. Controls | Matched-state solvers, projected/unprojected, finite-difference scales, terminal windows | How much of the measured error is due to numerical maps, constraints or field sensitivity? | Single-path pilot done; broader study pending |
| Integrated analysis | Evidence ledger, competing hypotheses, negative results, review assumptions | Which component should actually change? | After A–E |
| Controlled refits | Direct regression baseline, path/prior/schedule/metric/weight or architecture changes one at a time | Does a justified intervention improve held-out development behavior? | Deferred |

Three diagnostic dimensions: velocity magnitude, signed direction, and
state sensitivity. The network learns its state sensitivity
(D_X v_theta); the prescribed path defines an oracle sensitivity on its
support. We do not set the learned Jacobian or assume contraction is
desirable for every multi-parent distribution. Observed pair quotients
are directional measurements, not global Lipschitz bounds.

H2O (mp-557082, 36 atoms) was selected only because the smoke command
used the first validation path. The projected/unprojected pilot reported
about 0.43713 Å endpoint RMSD and 26.2% candidate-pair distance growth
for two draws from V2-GS epoch 65. Removing the caps changed residual
attribution substantially but not the base reconstruction. The
unprojected transported relative reconstruction error was about 0.45%
versus 7.81% without transport. These are previous pilot observations,
not proof of improved generated structures, model-wide behavior, or
causal source attribution. The terminal-window hypothesis remains open;
the last eighth was not exceptional in this particular unprojected case.

Use the [failure-analysis roadmap](docs/STAGE1_FAILURE_ANALYSIS.md) as
the active protocol and [audit runbook](docs/STAGE1_AUDIT.md) for existing
commands. The mathematical specification remains the baseline for all
comparisons. No new loss, prior, architecture or Stage 2 design is adopted
by this roadmap. Do not select on Ricci or the previously inspected test
set. A new independent set is required for final evaluation but need not
delay development diagnostics.

## 3. Seed database

| Source | Curated rows | Role |
| --- | ---: | --- |
| Smidt (2020) | 203 | Curated property/ID index; full source metadata and verified smooth paths define learning cohorts |
| Ricci (2024) | 447 | Curated index; full source metadata for polarization-stratified development benchmark, expansion later |
| Zhang & Zhu (2025) | 164 | Independent external evaluation, not fitting/tolerance tuning |
| Total | 814 | Curated workbook rows, not independent training samples |

Use `ferroelectric_814_scatter_O.xlsx` as the curated index; preserve original
identities and exact calculation provenance. Formula and space group alone
do not validate historical ID replacements. Keep all source rows and distinct
source workflows. Split by formula before training, and review prototype
and source overlap. See [data policy and provenance](docs/DATA_POLICY.md).

## 4. Experiment history (append-only)

[Experiment and decision log](docs/EXPERIMENT_LOG.md) records prior
prepare runs (123/177 then 143/177 ready), held reasons, architecture
decisions, source investigations and the next run template. These are
historical endpoint preparation results, not trajectory-flow performance.
[BCS baseline](docs/BCS.md) tracks pseudosymmetry acquisition/reconstruction.

## 5. Technical documentation

| Document | Purpose |
| --- | --- |
| [RESEARCH.md](docs/RESEARCH.md) | Scientific rationale, paper plan, literature and open hypotheses |
| [EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) | Chronological experiment and decision ledger |
| [DATA_POLICY.md](docs/DATA_POLICY.md) | Data roles, provenance, symmetry and evaluation gates |
| [SOURCE_OVERLAP.md](docs/SOURCE_OVERLAP.md) | Cross-source leakage audit and three-cohort pilot protocol |
| [SMIDT_TRAJECTORIES.md](docs/SMIDT_TRAJECTORIES.md) | Current original-path source, adapter, execution and review |
| [STAGE1_FLOW.md](docs/STAGE1_FLOW.md) | Primary model, provisional equations, tensor contract, commands |
| [STAGE1_PILOT.md](docs/STAGE1_PILOT.md) | Full-source ingestion, fixed cohorts, reviewed benchmark and comparison commands |
| [STAGE1_SPECIFICATION.md](docs/STAGE1_SPECIFICATION.md) | Mathematical baseline, derivations and verification gates |
| [STAGE1_FAILURE_ANALYSIS.md](docs/STAGE1_FAILURE_ANALYSIS.md) | **Active root-cause research roadmap, A–E experiments and decisions** |
| [STAGE1_AUDIT.md](docs/STAGE1_AUDIT.md) | Mathematical audit execution and output contract |
| [STAGE1_SERVER_CAMPAIGN.md](docs/STAGE1_SERVER_CAMPAIGN.md) | Four-job server campaign, command manifest, full epoch sweep and controls |
| [STAGE1_DIRECTION.md](docs/STAGE1_DIRECTION.md) | Direction-aware objective, ablation results and generation-aware selection |
| [STAGE1_TRAINING.md](docs/STAGE1_TRAINING.md) | Legacy endpoint baseline |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Endpoint architecture and shared backbone |
| [PROVENANCE.md](docs/PROVENANCE.md) | Literature/code attribution |
| [DATASET.md](docs/DATASET.md) | Existing raw MP/MPContribs acquisition |

Raw inputs: `data/raw/`; local source archive cache: `data/source_archives/`;
derived paths and audits: `data/generated/`; checkpoints and metrics:
`outputs/`. Never commit keys or large downloaded archives. Keep the pinned
source revision and hash. A nonpolar point group is a screening criterion,
not proof of ferroelectric switching, a valid parent embedding, or stability.

## Mathematical audit execution

See [STAGE1_AUDIT.md](docs/STAGE1_AUDIT.md) for test commands, smoke run,
fixed-checkpoint six-model audit, optional numerical and directional
transport diagnostics, and controlled sigma_min/path/prior refits.
No Stage 2 code yet. Existing checkpoint format/defaults are retained.
Independent synthetic mathematical checks and the reported single-path
real-data smoke/instantaneous pilots are complete. Full regression-test
status and six-checkpoint population results are not established here.
The A–E roadmap precedes any new fitting.

Server execution: [STAGE1_SERVER_CAMPAIGN.md](docs/STAGE1_SERVER_CAMPAIGN.md)
uses up to four 24-core allocations and expands the saved-epoch audit.
Explicit development partition and path-ID selectors are implemented;
no new fitting or architecture change. Benchmark CPU threads before
queueing; actual scheduler submission is external.
