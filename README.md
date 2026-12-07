# Let there be non-polar structure

**Research project | current status: 2026-12-07**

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

## 2. Current step — Stage 1: three-cohort pilot

| Work | State |
| --- | --- |
| Original endpoint baseline | Retained for comparison |
| CSPNet trajectory flow / species-weighted noise / magnitude-aware sampling | Prototype implemented |
| Full Smidt original source adapter | Implemented; real execution pending |
| Cross-source metadata overlap | Implemented; actual audit pending |
| Distortion database and fixed split | Implemented; actual audit pending |
| 0.1 Å / 0.3 Å / all-smooth cohort training | Implemented; fitting pending |
| Ricci candidate inventory and reviewed endpoint mapping | Implemented; actual source role review pending |
| Common three-model generation/reconstruction evaluation | Implemented; real integration test pending |
| Stage 2 GAN / evaluator feedback | Objective to be determined from Stage 1 |
| Integrated mathematical analysis | After Stage 2 implementation |
| MP-wide screening, DFT, paper | Planned |

**Next:** follow [STAGE1_PILOT.md](docs/STAGE1_PILOT.md) from synthetic tests
through data audits, fixed splits, verified Ricci roles, three independent
fits and common generation. Do not interpret an implemented CLI as a
completed scientific experiment. Preserve the same training objective and
sampling budget, record all held data and failures. The provisional
symmetry criterion and source alignment still require review.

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
| [STAGE1_TRAINING.md](docs/STAGE1_TRAINING.md) | Legacy endpoint baseline |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Endpoint architecture and shared backbone |
| [PROVENANCE.md](docs/PROVENANCE.md) | Literature/code attribution |
| [DATASET.md](docs/DATASET.md) | Existing raw MP/MPContribs acquisition |

Raw inputs: `data/raw/`; local source archive cache: `data/source_archives/`;
derived paths and audits: `data/generated/`; checkpoints and metrics:
`outputs/`. Never commit keys or large downloaded archives. Keep the pinned
source revision and hash. A nonpolar point group is a screening criterion,
not proof of ferroelectric switching, a valid parent embedding, or stability.
