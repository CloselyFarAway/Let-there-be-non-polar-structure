# Let there be non-polar structure

**Research project | current status: 2026-12-08**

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
one-to-many generation. Mathematical formulation and proofs of the
integrated model are a dedicated task after the GAN architecture is fixed.

[Scientific motivation, hypotheses, paper outline and references](docs/RESEARCH.md)

## 2. Current step — Stage 1.5: Direction-aware Flow Matching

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

### Next — generation-aware checkpoint selection (implemented, runs pending)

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
CFM mathematical verification, independent evaluation, MP-wide screening and
DFT remain future work.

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
| [STAGE1_DIRECTION.md](docs/STAGE1_DIRECTION.md) | Direction-aware objective, ablation results and planned generation-aware selection |
| [STAGE1_TRAINING.md](docs/STAGE1_TRAINING.md) | Legacy endpoint baseline |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Endpoint architecture and shared backbone |
| [PROVENANCE.md](docs/PROVENANCE.md) | Literature/code attribution |
| [DATASET.md](docs/DATASET.md) | Existing raw MP/MPContribs acquisition |

Raw inputs: `data/raw/`; local source archive cache: `data/source_archives/`;
derived paths and audits: `data/generated/`; checkpoints and metrics:
`outputs/`. Never commit keys or large downloaded archives. Keep the pinned
source revision and hash. A nonpolar point group is a screening criterion,
not proof of ferroelectric switching, a valid parent embedding, or stability.
