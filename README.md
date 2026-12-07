# Let there be non-polar structure

**Research roadmap and reproducibility ledger** | Last reviewed: 2026-12-06

Phonon-free reconstruction of plausible nonpolar parent crystals from polar crystal structures. The long-term aim is to generate **multiple physically and crystallographically meaningful parent candidates** from a single polar input, then validate their relationship to the polar phase and, eventually, their polarization and energy pathways.

This is a research prototype, not a validated ferroelectric discovery model. Nonpolar symmetry is not sufficient to establish ferroelectric switching, thermodynamic stability, a transition state, or an energy barrier.

## Where we are now

**Active phase: Stage 1, trajectory-flow architecture and Smidt data contract.** Build the intended learning backbone before interpreting training or preparation failures. Keep the endpoint model as a comparison baseline; verify Smidt paths against the new contract before real-data fitting or Ricci expansion.

- Raw MP/MPContribs data acquisition, a BCS PSEUDO baseline, and an offline BCS candidate reconstruction pipeline exist.
- Stage 1 has a CrystalFlow/DiffCSP-inspired CSPNet encoder, separate atomic displacement and bounded lattice strain heads, and optional element-weighted Cartesian noise augmentation. It is endpoint-supervised, not flow matching.
- Multi-parent preparation, multi-head training with Hungarian assignment, multi-candidate inference, and shared generation validation were added in [b0c97cf](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/commit/b0c97cfa4d6c86045d9dcabbb994ff240a76c445).
- The previous local preparation runs exposed important data problems (see below). The revised pair-based pipeline has not yet been run on all real seeds or fitted and evaluated after this change.
- The read-only symmetry/provenance audit CLI is implemented; the immediate next task is to run it on **all Smidt seeds**, not just previously held cases. Compare current MP endpoints against the corresponding archived contribution structures and investigate old-to-new ID replacements. The official symmetry tolerance is not yet chosen.

### Stage 1 architecture update

The primary research model is now a separate trajectory-conditioned flow
prototype (see [STAGE1_FLOW.md](docs/STAGE1_FLOW.md)), with periodic CSPNet,
polar-only learned species displacement scales, independent weighted Cartesian
noise, time-conditioned vector field supervision, no lattice noise, repeated
ODE sampling and provisional magnitude/strain projection. The existing
endpoint model and multi-head baseline are retained. Trajectory roles and
mapping are not inferred by the model. The next data task is producing verified
archive path records compatible with the documented tensor contract. The
flow implementation is not a trained model or proof of validity; no physical
time, NEB or exact symmetry claim. GAN-based collective motion remains Stage 2.

## 1. Scientific scope and workflow

```text
Literature seed index + original MPContribs records
    |
    +-- Smidt: verify archived and current endpoint identities
    |       |-- symmetry sensitivity / atom mapping / cell standardization
    |       |-- retain every distinct valid parent and source path
    |       +-- Stage 1 trajectory flow + endpoint comparison baseline
    |
    +-- Ricci: identify archived parents; BCS PSEUDO as independent check
    |       +-- expand Stage 1 only with independently validated pairs
    |
    +-- Zhang: external test only (no fitting or tolerance tuning)

Stage 1 candidate generation -> geometry + symmetry evaluation
    -> candidate deduplication / reference coverage / embedded subgroup checks
    -> Stage 2 symmetry refinement and physical validation (planned)
    -> conditional generative model / GAN and nonlinear paths (future)
```

The primary output is a parent structure, not a binary ferroelectric classifier. A nonpolar parent need not be centrosymmetric. Multiple legitimate parents are allowed. Model candidates may be wrong, duplicated, or physically inaccessible; the evaluation must expose these outcomes.

## 2. Seed data: what is used and why

The master index is the curated workbook `ferroelectric_814_scatter_O.xlsx` (2026-12-06 revision, 814 rows). Its Notes sheet records historical MP ID aliases and exclusions. The workbook itself and original metadata exports were not found in the Git tree at this review; preserve them separately or add them when redistribution terms allow. The derived `data/raw/manifest.json` and seed JSONs are tracked.

| Source | Curated rows | Role | Current use |
| --- | ---: | --- | --- |
| Smidt et al. (2020) | 203 | Primary development seeds | 177 unique current polar MP IDs, 199 unique current polar–parent pairs before validation. Start here. |
| Ricci et al. (2024) | 447 | Development expansion | Polar MP IDs selected for polarization/energy-related screening; identify and verify corresponding nonpolar references before fitting. |
| Zhang and Zhu (2025) | 164 | Independent external evaluation | Keep out of training, hyperparameter selection and symmetry tolerance selection. Raw Zhang seed files were not present in the Git tree at review. |
| BCS PSEUDO | Derived candidates, not extra independent seeds | Baseline / verification | Compare possible parent symmetries and geometries; never treat unverified candidates as ground truth. |

The counts above are workbook/seed counts, not validated training examples, and must not be added as though every row were independent. Four Smidt rows duplicate current endpoint pairs but retain distinct archive provenance. Preserve all 203 source rows. Keep all valid distinct parent pairs; do not overweight duplicate rows. Split by composition and ultimately structure family/prototype; keep every parent and frame from a polar input together. Exclude cross-source duplicates from independent testing (Zhang IDs mp-863754 and mp-863755 were removed in the workbook because they also occur in Ricci).

### Smidt — primary reference dataset

Use the archived contribution's documented endpoint roles, original aligned structures and available trajectory frames as the preferred physical reference **once those roles and correspondence are verified**. Current MP structures are the intended practical inference inputs, but the original and current structures must be matched independently. The current preparation CLI still uses current MP endpoint JSONs, not archived trajectories.

Some obsolete IDs were replaced with active MP IDs using formula and space group. This is a candidate correspondence, not proof of structural identity. Even unchanged IDs can point to a different database version or relaxed geometry. Do not transfer polarization, energy differences or barrier labels to replacement structures without demonstrating equivalence and preserving the exact calculation/path provenance.

### Ricci — second development dataset

Retrieve and inspect the linked `ferroelectrics_ext` MPContribs records; use archive roles and geometry to identify the intended nonpolar parent. Verify polarity, composition, atom correspondence and embedded group–subgroup relationships. Use PSEUDO as an independent geometric cross-check and additional candidate source. Do not equate a PSEUDO result with the original DFT reference, or train on every generated candidate.

BCS status recorded in [docs/BCS.md](docs/BCS.md): 447 input reports, 385 completed and 62 incomplete; 2,346 candidate results. Offline reconstruction recovered 590 composition-matched geometries from 641 available candidate text files, of which 415 were reported as nonpolar candidates across 248 inputs. Independent symmetry verification and physical/reference matching remain pending. These counts describe geometry recovery, not successful ferroelectric parent generation.

### Zhang — held-out test

Use the Zhang and Zhu method as a distinct external geometric/switching comparison where applicable. Preserve its original assumptions and reported structures. It is not an augmentation source; do not tune on its outcomes. Check overlap with both Smidt and Ricci at structure/prototype level before reporting external generalization.

## 3. Data provenance and failure investigation

Raw sources are immutable inputs. Never overwrite archived structures with a normalized cell, or replace historical identifiers with active ones in the provenance ledger. JSON structure files retain source atom ordering; CIFs are convenient exports, not evidence of site correspondence.

For each source row, preserve source, seed ID, historical/current endpoint IDs, contribution ID, archive structure IDs, original reported SG numbers, roles, input paths/hashes, code revision and dependency versions. Record transformation matrices, origin shifts, atom permutations, periodic images and strain when producing aligned structures. Keep archived PSEUDO, relaxed endpoints and intermediate frames distinct; structure ID order does not establish role.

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

### Next audit and acceptance gate

1. Inventory every Smidt seed, archive contribution, missing download, historical alias and reported endpoint symmetry.
2. Evaluate current endpoints and every archived candidate on a common symprec grid (suggested 0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1 Å; angle tolerance 5 degrees for the first sweep). Record SG number, symbol, point group, polarity and exceptions. Unknown roles remain unknown.
3. Identify original endpoint and trajectory roles from source metadata, not candidate order or nearest geometry alone.
4. Compare verified original/current structures: composition, primitive cell multiplicity, Wyckoff/site correspondence, periodic atom mapping, Cartesian RMSD/max displacement, volume/atom, lattice strain, embedded subgroup relation. Separate exact representation equivalence from genuine structural changes.
5. Assign explicit review states (missing, unresolved role, equivalent, geometry changed, symmetry sensitive, alignment failure, ready for reviewed fitting). Keep rejected/held rows with reasons and source data.
6. Develop a shared geometry-preserving standardization pipeline. Apply the polar reference's transformation consistently to targets and trajectory frames. Test axis permutations, origin shifts, equivalent primitive/conventional/supercell representations, rotations and atom permutations. Do not symmetrize away the polar distortion.
7. Choose and freeze the official symmetry criterion based on stable agreement with independently verified endpoints and physical distortion preservation, not maximum pass count or model generation success. Check on development data only. Record library versions and numerical tolerances.

## 4. Stage 1 endpoint baseline and common success definition

Stage 1 shares a CSPNet encoder across independent displacement and strain heads. For M aligned reference parents and K >= M candidate heads, Hungarian assignment chooses distinct heads minimizing the endpoint reconstruction cost. Coordinates use centered fractional displacement; loss uses the reference Cartesian metric and relative log-strain error. The default training CLI selects K = max(4, largest parent group). The legacy single-head API and old checkpoints remain readable; multi-head fitting requires new training.

Optional augmentation uses geometric interpolation plus independent element-weighted Gaussian noise decreasing toward the parent. It is not an ISODISTORT mode path or a minimum-energy path; no lattice noise is added. The archived trajectory training interface is planned, not wired into the present CLI.

Shared provisional generation validation (`models/stage1/validation.py`):

| Check | Requirement |
| --- | --- |
| Input symmetry | Polar crystallographic point group |
| Output symmetry | Nonpolar crystallographic point group (not necessarily inversion-symmetric) |
| Composition / atom count | Unchanged for the present cell-preserving model |
| Geometry | Finite coordinates and positive finite volume |
| Near overlap | No periodic separation < 0.5 Å (gross screen, not chemical bond validation) |
| Symmetry analysis | Successful, recognized point group |

Current defaults: symprec=0.01 Å, angle_tolerance=5 degrees. These are **provisional**, not a research-wide final criterion. Checkpoints store the preparation tolerance; prediction uses it unless explicitly overridden. The physical calibration of strain and atom-count caps is also pending.

Report candidate success and fraction of inputs with >=1 successful candidate separately. A multi-head output is not proof of diversity. Planned evaluation: unique symmetry/structure-matched candidates, one-to-one reference coverage, target SG agreement, identity and BCS baselines, composition/prototype-disjoint performance, and embedded group–subgroup consistency. Physical verification (DFT relaxation, insulating path, Berry-phase polarization, energy profile/barrier or appropriate NEB) is a separate gate. Endpoint energy difference is not automatically an activation barrier.

## 5. Roadmap and stop/go gates

| Phase | Status | Exit criterion |
| --- | --- | --- |
| A. Seed index and raw acquisition | Implemented; review ongoing | Complete source manifests and traceable archive/current identities |
| B. Smidt data audit | **Current priority** | All 203 records reviewed; known endpoint/trajectory roles; held reasons and equivalence checks recorded |
| C. Shared symmetry & cell policy | Provisional symmetry code; standardization pending | Frozen development-only tolerance and representation-invariance regression tests |
| D. Smidt Stage 1 | Multi-head baseline and trajectory flow prototype implemented; verified path adapter and fitting pending | Reproducible split, synthetic tests, overfit sanity check, held-out performance and unique valid parent coverage |
| E. Ricci expansion | Raw candidates and BCS baseline available | Verified reference pairs and labels; compare Smidt-only vs expanded fitting without leakage |
| F. Stage 2 refinement | Planned | Crystallographic refinement improves exact symmetry and parent validity without destroying geometry |
| G. Conditional GAN / generative extension | Planned, model choice open | Demonstrated diversity and validity beyond the Stage 1 baseline; independent test |
| H. Nonlinear trajectory / physical validation | Future | Path-specific energy and polarization validation; Zhang external comparison |

Do not skip the current gate simply because loss decreases or more seeds pass after adjusting tolerances. Retain a documented baseline and change one experimental factor at a time.

## 6. Reproducible local commands

From the repository root, use an environment with both model and data dependencies:

```bash
python -m pip install -r requirements.txt -r requirements-data.txt
python -m unittest discover -s tests -v
```

Run the Smidt symmetry inventory first (no network and no raw data writes):

```bash
python -m data_pipeline.audit_smidt --mpid mp-27181 --out data/generated/audit/smidt_27181
python -m data_pipeline.audit_smidt --out data/generated/audit/smidt
```

The output contains a complete JSON record per seed and a CSV of current-endpoint
symmetry at each tolerance. Archived candidates are compared geometrically to
both current endpoints using a fixed StructureMatcher screen (primitive-cell
comparison, no volume rescaling). A match is only a geometric screening result;
archived roles remain unresolved and reported normalized RMSD is not in Å.
This audit is implemented but has not yet been executed on real data.

Read [data setup](docs/DATASET.md) for the raw downloader and [BCS baseline](docs/BCS.md) for external service details. Existing raw Smidt data can be prepared offline:

```bash
python -m data_pipeline.prepare_stage1 --symprec 0.01 --strain-limit 0.10 --max-atoms 100 --out data/generated/stage1/smidt_trial
```

This is the original conservative pilot configuration, not a final fit recommendation. For direct comparison with the second historical run, explicitly use its actual adjusted strain cap. Use a new output directory for each trial. Inspect `prepare_audit.json` before fitting. After the data gate, run:

```bash
python -m models.stage1.train --pairs data/generated/stage1/smidt_trial/pairs.json --overfit 1 --epochs 200 --out outputs/stage1/smidt_overfit_multi
python -m models.stage1.train --pairs data/generated/stage1/smidt_trial/pairs.json --epochs 100 --out outputs/stage1/smidt_multi
python -m models.stage1.predict --checkpoint outputs/stage1/smidt_multi/best.pt --cif polar.cif --out generated.cif
```

Prediction writes numbered CIFs and a metrics JSON report. The input cell is still used as given; arbitrary CIF representation invariance is not implemented. No trained weights are tracked. Tests were added but the latest real-data fit and full runtime test suite have not been verified here.

## 7. Repository map and experiment records

| Location | Purpose |
| --- | --- |
| `data/raw/manifest.json` | Row-level curated manifest |
| `data/raw/development/{smidt,ricci}/` | Current MP structures, archived candidates, seed metadata; Ricci BCS responses |
| `data/bcs_reconstructed/` | Derived BCS geometries and reconstruction audit, not training labels |
| `data_pipeline/` | Index, download, BCS, offline reconstruction, Stage 1 pair preparation |
| `models/stage1/` | Backbone, strain, augmentation, multi-head model, train/predict, validation |
| `tests/` | Unit/synthetic tests |
| `data/generated/`, `outputs/` | Local generated data, audits, checkpoints, predictions |
| [docs/DATASET.md](docs/DATASET.md) | Detailed source data and acquisition |
| [docs/STAGE1_TRAINING.md](docs/STAGE1_TRAINING.md) | Pilot protocol |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Tensor contract and model details |
| [docs/PROVENANCE.md](docs/PROVENANCE.md) | Literature and method attribution |
| [docs/BCS.md](docs/BCS.md) | BCS request protocol and reconstruction history |

At each research milestone record the date, commit SHA, workbook version/hash, source structure hashes, dependency versions, exact commands, split/group IDs, tolerance and cap configuration, audit counts (rows/pairs/polar IDs), failure categories, evaluation metrics, decisions and next gate. Preserve meaningful summaries in Git; keep large reproducible derived artifacts locally. Never commit API keys. Review data-use terms before any public release.

## 8. Literature and methodological provenance

### Seed data / external comparison
- Smidt et al. (2020), ferroelectric structure-pair and polarization workflow: https://doi.org/10.1038/s41597-020-0407-9 — first seed dataset, archived structural paths.
- Ricci et al. (2024), ferroelectrics extension: https://doi.org/10.1038/s41524-023-01193-3 — second seed dataset after parent validation.
- Zhang and Zhu (2025): https://doi.org/10.1039/D5TA01199J — independent external comparison, not training.

### Model architecture
- Jiao et al. (2023), DiffCSP, *Crystal Structure Prediction by Joint Equivariant Diffusion*: https://arxiv.org/abs/2309.04475 — periodic/equivariant crystal representation.
- Luo et al. (2025), CrystalFlow: https://doi.org/10.1038/s41467-025-64364-4 — CSPNet backbone inspiration; [pinned upstream code](https://github.com/ixsluo/CrystalFlow/tree/9c25ff0245d787efd87c9d1d797a8968443608cc). No pretrained weights or upstream flow-matching objective are used. [MIT notices](licenses/CrystalFlow-DiffCSP-MIT.txt).
- Graphite-inspired refinement and conditional GAN are future ideas, not implemented or validated. Pin exact method papers and code revisions when the architecture is selected.

### Crystallography and data infrastructure
- Capillas et al. (2011), BCS PSEUDO: https://doi.org/10.1524/zkri.2011.1321 — pseudosymmetry baseline; [BCS citation guide](https://cryst.ehu.es/html/doc/bcs_cite.html).
- [ISODISTORT](https://iso.byu.edu/iso/isodistort.php) — planned symmetry-mode decomposition and symmetry-adapted augmentation; not a physical trajectory solver.
- [Materials Project API](https://docs.materialsproject.org/downloading-data/using-the-api/getting-started), [MPContribs](https://docs.materialsproject.org/services/mpcontribs), [pymatgen](https://pymatgen.org/), [spglib](https://spglib.readthedocs.io/), [Gemmi](https://gemmi.readthedocs.io/) — structure acquisition and analysis. Record exact versions for research results.

The citations distinguish seed sources, inherited architecture, external crystallographic tools and proposed project methods. They do not imply that the full published methods have been reproduced. See [method provenance](docs/PROVENANCE.md) for implementation-specific attribution.
