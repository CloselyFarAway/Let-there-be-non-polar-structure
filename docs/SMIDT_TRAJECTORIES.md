# Smidt original trajectory ingestion

## Source choice

Smidt et al. (2020), Methods and Table 2, reports ten static-calculation
structures per complete workflow (two relaxed endpoints and eight
interpolations). These are DFT-evaluated structural interpolations, not NEB.

Original public data: [authors' repository](https://github.com/blondegeek/ferroelectric_search_site/tree/82a2b939922bfd7d5f7e40ed3616dab9f0065a83)
and [Figshare dataset](https://doi.org/10.6084/m9.figshare.6025634).
Use `data_files/workflow_data.json.gz` at the pinned revision; Git blob SHA
`0eb0136b30d43c077329ff1dce40743e6fba2c8c`. The authors' notebook
`ipynb_create_web/create_candidate_json.ipynb` uses workflow_entry.structures
when complete and generates replacement interpolations for incomplete
visualization records. Do not train on the visualization fallback.

The existing MPContribs records help identify workflow IDs but are not
necessarily full paths. Original source workflow IDs and historical endpoint
IDs must match the curated seed; same formula and space group alone do not
establish identity. Current MP IDs are practical inference identifiers,
not substitutions for original calculation frames.

## Commands

From the repository root:

    python -m pip install -r requirements.txt -r requirements-data.txt
    python -m unittest discover -s tests -p test_stage1_flow.py -v
    python -m unittest discover -s tests -p test_prepare_trajectories.py -v
    python -m data_pipeline.prepare_trajectories --mpid mp-27181 --out data/generated/stage1/smidt_smoke
    python -m data_pipeline.prepare_trajectories --out data/generated/stage1/smidt

The CLI downloads the pinned archive once to `data/source_archives/` and
verifies the Git blob SHA. Use `--archive PATH` for a previously downloaded
identical gzip file. No MP API key is required. Raw seed files are unchanged.
An offline environment must obtain the pinned file manually.

Outputs: `trajectory_audit.json` (per-seed association, source workflow
results, reasons, endpoint symmetry sweep, frame mapping diagnostics and
counts) and `trajectories.json` (structurally screened original paths
compatible with train_flow). All ten explicit static task labels must exist
and each frame must preserve atom count/species order and a continuous
periodic correspondence. Original task index is reversed to t=0 polar,
t=1 nonpolar; interpolation_i is assigned t=i/9. Use periodic minimum-image
unwrapping in the common source basis; do not independently reduce cells or
reorder same-element atoms. A substantially lower alternate site assignment
is held for manual review, not silently substituted.

Provisional symmetry sweep evaluates endpoints at all listed tolerances.
A path with no common tolerance distinguishing the polar and nonpolar
endpoints is held; this is a screening decision for pilot labels, not the
research-wide symprec or proof of invalidity. Space-group disagreement is
recorded; no strain or absolute displacement cap is imposed in preparation.
The source frame order and common setting come from the documented workflow;
symmetry, site matching and continuity checks are not a proof of embedded
group–subgroup relation. Modern MP equivalence and canonical cell invariance
remain separate gates. In particular, the exported training inputs are
original relaxed polar frames, not current MP CIFs.

Inspect all held reasons and tolerances before training. This adapter is
implemented against the published schema; complete archive ingestion has
not been executed in this environment. Full original archive may expose
schema variations requiring review. Do not interpret held records as failed
ML. After a successful smoke test, run the full data preparation, review
counts, then use [STAGE1_FLOW.md](STAGE1_FLOW.md) for overfit and fitting.

No reconstruction loss added to the primary flow objective in this step.
Stage 1 generation/reference metrics and the GAN objective will be addressed
after data ingestion. A source workflow is the sample unit; duplicate source
workflows are not independently weighted, distinct workflows are retained.

## Updated full-source default

The initial seed-only adapter is now legacy (`--curated-only`). The default
requires the full Smidt MPContribs metadata and original distortions archive
in addition to workflow_data, checks immutable source joins and screens
smooth/completed workflows. Source historical polar IDs are kept as
training IDs; current ID associations are only used for overlap/split review.
See [STAGE1_PILOT.md](STAGE1_PILOT.md) for the current complete run order and
distortion-cohort preparation. The previous commands require the local
source files when run without --curated-only.
