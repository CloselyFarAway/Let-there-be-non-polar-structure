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

## 2. Current step — Stage 1: overlap audit and original Smidt path ingestion

| Work | State |
| --- | --- |
| Original endpoint baseline | Implemented; retained for comparison |
| CSPNet trajectory flow / weighted noise / magnitude-aware sampling | Prototype implemented |
| Source path adapter | Implemented against original published workflow schema; real run pending |
| Original Smidt source ingestion | **Next run**: one workflow smoke test, then all curated seeds |
| Reference symmetry and current MP equivalence | Review pending; official symprec not set |
| Smidt–Ricci metadata overlap screen | Implemented; run on full exports before selecting Ricci benchmark |
| Stage 1 fitting and generated-endpoint metrics | Pending: <0.1 Å, <0.3 Å and all verified smooth paths |
| Ricci pilot benchmark | Same verified endpoint pairs across all three models, stratified by polarization; expansion later |
| Stage 2 GAN / evaluator feedback | Pending; objective to be determined from Stage 1 |
| Integrated mathematical analysis | After Stage 2 design and implementation |
| MP-wide screening, selected DFT, paper | Planned |

**Next command**: screen the full Smidt/Ricci metadata exports and historical aliases before choosing evaluation pairs. See [SOURCE_OVERLAP.md](docs/SOURCE_OVERLAP.md).

```bash
python -m pip install -r requirements-data.txt
python -m unittest discover -s tests -p test_audit_source_overlap.py -v
python -m data_pipeline.audit_source_overlap
```

The original trajectory ingestion command below still uses the curated seed index;
full-export cohort preparation is the next implementation task.

**Existing trajectory commands** (from the repository root; no MP API key):

```bash
python -m pip install -r requirements.txt -r requirements-data.txt
python -m unittest discover -s tests -p test_stage1_flow.py -v
python -m unittest discover -s tests -p test_prepare_trajectories.py -v
python -m data_pipeline.prepare_trajectories --mpid mp-27181 --out data/generated/stage1/smidt_smoke
python -m data_pipeline.prepare_trajectories --out data/generated/stage1/smidt
```

Inspect `trajectory_audit.json` and `trajectories.json`. Do not begin
the full fit until the path identities, task order and holds are reviewed.
The original static structures are used, not modern MP substitutions or
visualization-generated interpolations.

After the data gate, run the flow overfit smoke test:

```bash
python -m models.stage1.train_flow --paths data/generated/stage1/smidt/trajectories.json --overfit 1 --epochs 200 --out outputs/stage1/flow_overfit
```

See [original trajectory ingestion protocol](docs/SMIDT_TRAJECTORIES.md)
and [flow method and training contract](docs/STAGE1_FLOW.md) for exact details.
Full real-data ingestion and fitting are not yet verified.

## 3. Seed database

| Source | Curated rows | Role |
| --- | ---: | --- |
| Smidt (2020) | 203 | Initial development: 177 unique current polar IDs, 199 unique current endpoint pairs; original workflow count to be measured |
| Ricci (2024) | 447 | Expansion after verified nonpolar references and PSEUDO comparison |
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
| [STAGE1_TRAINING.md](docs/STAGE1_TRAINING.md) | Legacy endpoint baseline |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Endpoint architecture and shared backbone |
| [PROVENANCE.md](docs/PROVENANCE.md) | Literature/code attribution |
| [DATASET.md](docs/DATASET.md) | Existing raw MP/MPContribs acquisition |

Raw inputs: `data/raw/`; local source archive cache: `data/source_archives/`;
derived paths and audits: `data/generated/`; checkpoints and metrics:
`outputs/`. Never commit keys or large downloaded archives. Keep the pinned
source revision and hash. A nonpolar point group is a screening criterion,
not proof of ferroelectric switching, a valid parent embedding, or stability.
