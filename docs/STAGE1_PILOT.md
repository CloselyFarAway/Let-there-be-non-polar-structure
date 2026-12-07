# Stage 1 pilot: three distortion cohorts, common Ricci benchmark

## Research protocol

The primary model is unchanged: original trajectory flow with species-weighted
noise and magnitude prediction. No explicit endpoint reconstruction loss is
added. Compare independent initializations of the same architecture trained
on three cumulative subsets of verified smooth Smidt paths: internal maximum
endpoint displacement <0.1 Å, <0.3 Å and all. Cutoffs apply only to training,
not to the shared validation/test split. Each epoch sees every training path,
so number of optimizer updates differs across cohorts; report that limitation
and later compare equal-size/equal-update controls if needed. No physical
energy or polarization conditioning is added.

Use Ricci as a **development/model-selection** benchmark, stratified by
polarization (<10, 10–<50, >=50 µC/cm²). Do not reuse these results as an
independent final test. Preserve the existing curated workbook for properties
and tentative ID history. Do not treat formula/SG as proof of identity.

## Local immutable source inputs

Place the four files supplied by the researcher in the ignored
`data/source_archives/` cache:

- smidt_mpcontribs_full.json
- ricci_mpcontribs_full.json
- workflow_data.json.gz
- distortions.json.gz

The original gzip files are checked against pinned Git blob hashes.
Metadata files are recorded by SHA256. No current MP structure is substituted
for an archived endpoint. The full-source join requires matching workflow,
distortion connection, historical endpoint IDs and workflow status.
All source rows are audited; only smooth/completed rows enter the first
cohorts, then frame correspondence and endpoint symmetry checks apply.
The legacy curated adapter remains available via --curated-only.

## 1. Install and run synthetic tests

```bash
python -m pip install -r requirements.txt -r requirements-data.txt
python -m unittest discover -s tests -p "test_stage1_pilot.py" -v
python -m unittest discover -s tests -p "test_stage1_flow.py" -v
python -m unittest discover -s tests -p "test_prepare_trajectories.py" -v
python -m unittest discover -s tests -p "test_audit_source_overlap.py" -v
```

## 2. Source audit and original path preparation

```bash
python -m data_pipeline.audit_source_overlap
python -m data_pipeline.prepare_trajectories --out data/generated/stage1/smidt_full
python -m data_pipeline.distortion_database --paths data/generated/stage1/smidt_full/trajectories.json --out data/generated/stage1/cohorts
```

Review overlap_audit.json and trajectory_audit.json before proceeding.
The distortion database records endpoint/path maximum and endpoint RMS,
element-resolved RMS/max, the same relative log-strain metric as the flow,
and source property metadata. The fixed split joins composition groups
and known historical/current ID alias components before any cutoff. The
group minimum distortion determines split strata; groups with <3 members
in a stratum stay in training. If any overall partition or training
cohort is empty the command stops. Prototype overlap still requires review.
The full split and cohort training IDs are hashed against the trajectory file.

## 3. Ricci endpoint role inventory and review

```bash
python -m data_pipeline.prepare_ricci_benchmark --overlap data/generated/audit/source_overlap/overlap_audit.json --out data/generated/stage1/ricci_inventory
```

Existing cached archive JSONs can be reused. If needed append
--download-missing; downloads use MPContribs API credentials and persist
under data/source_archives/ricci_structures (or --cache). No API key is saved.
The inventory only includes metadata-screen-clear Candidate FE records with
finite nonnegative polarization. Review all unparsed source metadata first.

Copy roles_template.json to a separate reviewed roles.json. For each
candidate to be considered, fill polar_structure_id,
relaxed_nonpolar_structure_id, and role_evidence from the original
MPContribs structure labels/notebook or other documented calculation source.
A list position, polarity or geometric proximity alone cannot identify
a relaxed parent versus its initial PSEUDO structure. Existing archive
JSONs may not retain their source names. The role map is deliberately an
explicit review input, not automatic inference. Leave unknown rows blank.

```bash
python -m data_pipeline.prepare_ricci_benchmark --overlap data/generated/audit/source_overlap/overlap_audit.json --roles data/generated/stage1/roles.json --out data/generated/stage1/ricci_benchmark
```

The code checks role IDs, composition/cell size, reported endpoint SG and
polarity at provisional symprec=.01 Å (override only on development data),
then aligns the reference with a common-cell StructureMatcher mapping
(scale=False, ltol=.3, stol=1, angle_tol=15). A smaller/larger cell or
unresolved correspondence is held, not resampled silently. This mapping
is provisional; physical embedded group-subgroup validity is not proven.
The benchmark is emitted only if all three polarization groups contain
the requested number of distinct compositions (default 5 each). If too
few survive, review roles/metadata or explicitly revise per-bin before
fitting; do not relax criteria merely to reach a target count. A Ricci
trajectory is not needed for endpoint evaluation. It would be needed for
future path-based training.

## 4. Three independent training runs

After reviewing data and fixing the split, execute the same configuration
for all three. The default seed, model size, epochs and settings agree.
Optional device arguments must be consistent.

```bash
python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_010 --out outputs/stage1/dmax_010
python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030
python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort smooth_all --out outputs/stage1/smooth_all
```

Training checkpoints contain cohort, input/split hashes and settings.
Early checkpoint selection uses the identical full-range validation set.
The original overfit smoke command remains available, separately from
the comparison. No reference-specific sampling cap or ground-truth
displacement is supplied to inference.

## 5. Common generation and evaluation

```bash
python -m models.stage1.evaluate_flow --benchmark data/generated/stage1/ricci_benchmark/benchmark.json --dmax-010 outputs/stage1/dmax_010/best.pt --dmax-030 outputs/stage1/dmax_030/best.pt --smooth-all outputs/stage1/smooth_all/best.pt --out outputs/stage1/ricci_comparison --candidates 20
```

Each pair uses the same seed and sampling budget across cohorts.
Checkpoint settings, split/data hashes and cohort identities must agree.
Output CIFs are checked again for polarity/geometry. The reconstruction
metric is fixed-site, translation-centered, unwrapped internal RMSD in
the original polar lattice, not an unconstrained crystallographic fit
and not total Cartesian error including homogeneous strain. The lattice
log-strain error is reported separately. The identity baseline uses
zero displacement. Relative error is undefined when identity RMSD is
near zero. Report best-of-K for all finite outputs, best valid output,
mean RMSD, reference SG/structure match, symmetry/geometry success and
deduplicated valid count (StructureMatcher scale=False, ltol=.05, stol=.1,
angle_tol=2). Failed samples remain in the attempted denominator; finite
error means are conditional on finite results and include coverage counts.
No nonpolar geometry-only candidate is asserted to be a proven parent.

Outputs: comparison.json (per-group and aggregate scores), pairs.csv,
candidates.csv and candidate CIFs. Pick the model using joint reconstruction,
coverage and validity, not RMSD alone. This is the basis for deciding
whether the GAN needs reconstruction loss. Fixed-site correspondence,
cell representation, symmetry tolerance and the preliminary matcher
thresholds require empirical verification before publication.

## Status

Code and synthetic tests are committed first. Real source ingestion,
actual overlap counts, role review, structural matching, end-to-end
training and generation remain to be run and verified. The code is not
a claim that all 200 paths or all 15 benchmark pairs are ready.

## Ricci role-name and metric-orientation update

The initial inventory alone does not create a benchmark. To query names without
redownloading cached coordinates, run with --fetch-role-names and a fresh --out:

    python -m data_pipeline.prepare_ricci_benchmark --overlap data/generated/audit/source_overlap/overlap_audit.json --fetch-role-names --out data/generated/stage1/ricci_names

Inspect source_name_audit.json (name_counts, names, errors, missing_names).
The full exported metadata contains only structure IDs. The new query uses
MPContribs component getStructureById with fields id/name; cached names can
be reused. After verifying the author naming convention, create a JSON object
mapping each exact source name to one of polar, relaxed, pseudo, and supply
--name-map PATH with a fresh --out. Unknown or repeated labels remain held;
manual --roles overrides remain available. No ObjectId ordering is assumed.
The inventory now records original source order and component names.

The matcher can return a lattice with handedness opposite to the input.
For Ricci only, re-embed that metric in the polar Cartesian orientation
before align_frames; preserve fractional coordinates, site order, Gram
matrix and volume magnitude, and recheck reference symmetry. This may be
an improper orthogonal transformation: it is not a proof of chirality or
physical correspondence. Smidt trajectory alignment policy is unchanged.
Record correction flags and determinant values in pair records. Keep the
original low/medium/high bands and default five per band until reviewed;
--per-bin 4 is an explicit alternative before fitting if necessary.

## Verified Ricci labels: automatic default

The researcher-supplied source_name_audit.json contains all 537 names for
179 eligible contributions (179 of each of three exact labels, no missing
names or API errors). The default mapping now uses `polar structure` ->
polar, `nonpolar structure` -> relaxed, and `unrelaxed nonpolar structure`
-> pseudo. No external role dictionary is required for these exact labels.
The previously fetched data/source_archives/ricci_structure_names.json
cache is reused without API calls. Run:

    python -m data_pipeline.prepare_ricci_benchmark --overlap data/generated/audit/source_overlap/overlap_audit.json --out data/generated/stage1/ricci_benchmark

Use a fresh output directory. Unknown/duplicate labels remain held.
The console distinguishes roles_resolved, ready, ready_counts, selected
counts and held_reasons. A complete name audit is not proof of successful
alignment or a complete benchmark. The original polarization bins and
five-per-bin requirement remain unchanged.
