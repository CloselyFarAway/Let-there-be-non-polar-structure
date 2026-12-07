# Smidt–Ricci overlap screen before Stage 1 comparison

## Purpose

Screen the full original metadata exports, not just the Excel selection.
Smidt's historical MP/mvc IDs may have disappeared, merged or been replaced.
The curated manifest preserves candidate historical-to-current links. Such
links are not independently verified MP merge records or structural identities.

The read-only command compares every Ricci polar record against **all**
Smidt contributions, including those not currently selected for training.
This keeps evaluation candidates separate even when the Smidt training
distortion range is expanded later.

1. Exact historical polar ID; exact Smidt parent ID (cross-role).
2. Alias connected components from explicit historical/current ID associations
   in the tracked Smidt and Ricci seed manifest, including parent aliases.
   These are conservative review signals, not proven equivalence.
3. Reduced elemental composition and polar space-group number (Gemmi resolves
   symbol/settings, underscores and numeric source labels). Formula ordering
   and integer cell multiplicity are irrelevant.
4. Same composition but different or unknown space group: hold separately
   under the composition-disjoint pilot evaluation policy.

ID matches take precedence even if composition or space-group metadata differs.
Every matching workflow and reason is retained; no MP ID is rewritten,
no source data is deleted, and no distinct polymorph is declared a duplicate
just because composition or space group agrees. Alias chains may overflag
candidates; review the recorded edges. Unknown metadata is reported rather
than silently treated as a match failure.

## Run

Place the complete original MPContribs exports in the ignored local cache:

- data/source_archives/smidt_mpcontribs_full.json
- data/source_archives/ricci_mpcontribs_full.json

From the repository root:

    python -m pip install -r requirements-data.txt
    python -m unittest discover -s tests -p test_audit_source_overlap.py -v
    python -m data_pipeline.audit_source_overlap

Optional: --smidt PATH --ricci PATH --manifest PATH --out NEW_DIRECTORY.

Outputs:

- overlap_audit.json: source hashes, nonexclusive reason counts, exclusive
  status counts, all Ricci records, matching Smidt workflows, alias evidence.
- ricci_overlap.csv: spreadsheet-friendly per-Ricci summary.
- metadata_screen_clear.json: candidate contribution IDs only; not a verified
  independent test set.

Review any metadata errors (including Smidt errors) before using the clear
list. The manifest only contains known curated aliases; additional merges
and replacements may remain unrecorded. Current MP database lookup is not
performed. The audit uses metadata, not atomic coordinates. Confirm actual
structure equivalence and prototype overlap separately with original/relaxed
structures and a fixed StructureMatcher policy. Do not treat an absence
of metadata matches as a proof of independence.

## Stage 1 pilot after this gate

Train three independently initialized PolarFlow models with the same
architecture, noise settings, fixed composition-group split and evaluation
budget: centered internal maximum endpoint displacement below 0.1 Å,
below 0.3 Å, and all verified smooth Smidt paths. The cutoffs describe
training cohorts, not an arbitrary rejection of otherwise valid data.
Assign splits before filtering; never select models on the final held-out
test. Select a fixed Ricci development benchmark across low, medium and
high polarization after overlap screening and endpoint-role validation.
Use the same polar input and known nonpolar reference for all models,
report best-of-K and mean reconstruction RMSD, identity baseline, lattice
error, nonpolar validity and unique candidate coverage. Polarization is
a stratification variable, not a model conditioning variable or loss.
Ricci endpoints suffice for this evaluation; original trajectories are
required only if later used for trajectory training. Retain separate
independent test data after model selection.

The overlap code is implemented first; actual data audit and the complete
three-cohort training/evaluation pipeline are separate work.

## Implementation update

Full-source cohort preparation and the comparison runner now exist.
See [STAGE1_PILOT.md](STAGE1_PILOT.md). Actual overlap analysis and source
role review remain pending.
