# Data policy and provenance

## Seed data

The master index is the curated workbook `ferroelectric_814_scatter_O.xlsx` (2026-12-06 revision, 814 rows). Its Notes sheet records historical MP ID aliases and exclusions. The workbook itself and original metadata exports were not found in the Git tree at this review; preserve them separately or add them when redistribution terms allow. The derived `data/raw/manifest.json` and seed JSONs are tracked.

| Source | Curated rows | Role | Current use |
| --- | ---: | --- | --- |
| Smidt et al. (2020) | 203 | Primary development seeds | 177 unique current polar MP IDs, 199 unique current polar–parent pairs before validation. Start here. |
| Ricci et al. (2024) | 447 | Development expansion | Polar MP IDs selected for polarization/energy-related screening; identify and verify corresponding nonpolar references before fitting. |
| Zhang and Zhu (2025) | 164 | Independent external evaluation | Keep out of training, hyperparameter selection and symmetry tolerance selection. Raw Zhang seed files were not present in the Git tree at review. |
| BCS PSEUDO | Derived candidates, not extra independent seeds | Baseline / verification | Compare possible parent symmetries and geometries; never treat unverified candidates as ground truth. |

The counts above are workbook/seed counts, not validated training examples, and must not be added as though every row were independent. Four Smidt rows duplicate current endpoint pairs but retain distinct archive provenance. Preserve all 203 source rows. Keep all valid distinct parent pairs; do not overweight duplicate rows. Split by composition and ultimately structure family/prototype; keep every parent and frame from a polar input together. Exclude cross-source duplicates from independent testing (Zhang IDs mp-863754 and mp-863755 were removed in the workbook because they also occur in Ricci).

### Smidt — primary reference dataset

Use the archived contribution's documented endpoint roles, original aligned structures and available trajectory frames as the preferred physical reference **once those roles and correspondence are verified**. Current MP structures are the intended practical inference inputs, but the original and current structures must be matched independently. The legacy endpoint CLI uses current MP endpoint JSONs. The primary flow adapter uses original static workflow structures; see [SMIDT_TRAJECTORIES.md](SMIDT_TRAJECTORIES.md).

Some obsolete IDs were replaced with active MP IDs using formula and space group. This is a candidate correspondence, not proof of structural identity. Even unchanged IDs can point to a different database version or relaxed geometry. Do not transfer polarization, energy differences or barrier labels to replacement structures without demonstrating equivalence and preserving the exact calculation/path provenance.

### Ricci — second development dataset

Retrieve and inspect the linked `ferroelectrics_ext` MPContribs records; use archive roles and geometry to identify the intended nonpolar parent. Verify polarity, composition, atom correspondence and embedded group–subgroup relationships. Use PSEUDO as an independent geometric cross-check and additional candidate source. Do not equate a PSEUDO result with the original DFT reference, or train on every generated candidate.

BCS status recorded in [docs/BCS.md](docs/BCS.md): 447 input reports, 385 completed and 62 incomplete; 2,346 candidate results. Offline reconstruction recovered 590 composition-matched geometries from 641 available candidate text files, of which 415 were reported as nonpolar candidates across 248 inputs. Independent symmetry verification and physical/reference matching remain pending. These counts describe geometry recovery, not successful ferroelectric parent generation.

### Zhang — held-out test

Use the Zhang and Zhu method as a distinct external geometric/switching comparison where applicable. Preserve its original assumptions and reported structures. It is not an augmentation source; do not tune on its outcomes. Check overlap with both Smidt and Ricci at structure/prototype level before reporting external generalization.

## Provenance requirements

Raw sources are immutable inputs. Never overwrite archived structures with a normalized cell, or replace historical identifiers with active ones in the provenance ledger. JSON structure files retain source atom ordering; CIFs are convenient exports, not evidence of site correspondence.

For each source row, preserve source, seed ID, historical/current endpoint IDs, contribution ID, archive structure IDs, original reported SG numbers, roles, input paths/hashes, code revision and dependency versions. Record transformation matrices, origin shifts, atom permutations, periodic images and strain when producing aligned structures. Keep archived PSEUDO, relaxed endpoints and intermediate frames distinct; structure ID order does not establish role.

### Next audit and acceptance gate

1. Inventory every Smidt seed, archive contribution, missing download, historical alias and reported endpoint symmetry.
2. Evaluate current endpoints and every archived candidate on a common symprec grid (suggested 0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1 Å; angle tolerance 5 degrees for the first sweep). Record SG number, symbol, point group, polarity and exceptions. Unknown roles remain unknown.
3. Identify original endpoint and trajectory roles from source metadata, not candidate order or nearest geometry alone.
4. Compare verified original/current structures: composition, primitive cell multiplicity, Wyckoff/site correspondence, periodic atom mapping, Cartesian RMSD/max displacement, volume/atom, lattice strain, embedded subgroup relation. Separate exact representation equivalence from genuine structural changes.
5. Assign explicit review states (missing, unresolved role, equivalent, geometry changed, symmetry sensitive, alignment failure, ready for reviewed fitting). Keep rejected/held rows with reasons and source data.
6. Develop a shared geometry-preserving standardization pipeline. Apply the polar reference's transformation consistently to targets and trajectory frames. Test axis permutations, origin shifts, equivalent primitive/conventional/supercell representations, rotations and atom permutations. Do not symmetrize away the polar distortion.
7. Choose and freeze the official symmetry criterion based on stable agreement with independently verified endpoints and physical distortion preservation, not maximum pass count or model generation success. Check on development data only. Record library versions and numerical tolerances.

Shared provisional generation validation (`models/stage1/validation.py`):

| Check | Requirement |
| --- | --- |
| Input symmetry | Polar crystallographic point group |
| Output symmetry | Nonpolar crystallographic point group (not necessarily inversion-symmetric) |
| Composition / atom count | Unchanged for the present cell-preserving model |
| Geometry | Finite coordinates and positive finite volume |
| Near overlap | No periodic separation < 0.5 Å (gross screen, not chemical bond validation) |
| Symmetry analysis | Successful, recognized point group |

Current defaults: symprec=0.01 Å, angle_tolerance=5 degrees. These are **provisional**, not a research-wide final criterion. Endpoint baseline checkpoints store the preparation tolerance; the current flow prediction CLI accepts an explicit tolerance. The physical calibration of strain and atom-count caps is also pending.

Report candidate success and fraction of inputs with >=1 successful candidate separately. A multi-head output is not proof of diversity. Planned evaluation: unique symmetry/structure-matched candidates, one-to-one reference coverage, target SG agreement, identity and BCS baselines, composition/prototype-disjoint performance, and embedded group–subgroup consistency. Physical verification (DFT relaxation, insulating path, Berry-phase polarization, energy profile/barrier or appropriate NEB) is a separate gate. Endpoint energy difference is not automatically an activation barrier.

See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for previous results, [DATASET.md](DATASET.md)
for downloader details and [SMIDT_TRAJECTORIES.md](SMIDT_TRAJECTORIES.md) for the
current ingestion protocol.

## Updated Stage 1 cohort and leakage policy (2026-12-07)

The workbook remains the property-oriented curated index and historical ID
ledger, not the limit of the learning population. The full original Smidt
metadata and verified static paths will define the distortion cohorts.
Before selecting Ricci pilot evaluation pairs, run the full-source metadata
screen described in [SOURCE_OVERLAP.md](SOURCE_OVERLAP.md). Hold exact IDs,
known alias matches, and same-composition candidates separately; same
composition plus space group is a stronger review signal, not structural
identity. The provisional pilot uses composition-disjoint evaluation.
Remaining structure and prototype leakage requires independent review.
