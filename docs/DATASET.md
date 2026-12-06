# Dataset acquisition and provenance

## Inputs and boundaries

Use the curated 814-row workbook (`ferroelectric_814_scatter_O.xlsx`, updated 2026-12-06) (Ferroelectric Database and Notes sheets) as the master index. Keep the curated workbook, original MPContribs JSON exports and downloaded source structures versioned in the private repository when their data-use terms allow it. Source data live under data/seed_index and data/raw. Do not commit credentials. Keep BCS parent candidate responses under data/raw and reconstructed candidate geometries under data/bcs_reconstructed in version control. Bulk generated datasets should live under data/generated. Smidt and Ricci belong to development; Zhang is reserved external test. This is not a train/validation split: structural/prototype leakage screening and grouping of multiple parents must be completed before augmentation or fitting. The workbook records two removed Zhang IDs also present in Ricci (mp-863754 and mp-863755); do not silently reintroduce them to the external set.

Current MP IDs are for retrieving current structures. Historical aliases for polar and nonpolar IDs are for matching the original contributions, not downloading obsolete IDs. The Notes sheet records them as `Smidt 2020: old -> new (...): polar ...` or `...: nonpolar ...` (every row with the new ID) or `Smidt 2020 row N: old -> new (...)` (only sheet row N). Row-specific aliases identify the archived record only for that row; the current parent_id is always used for MP downloads. Multiple possible archived matches are retained for review. Preserve row IDs even when polar MP IDs repeat. The updated workbook has 203 Smidt rows (199 unique current endpoint pairs), 447 Ricci rows and 164 Zhang rows. All 203 Smidt rows now have current MP-format parent IDs; the Notes sheet records active-ID verification by the workbook author. Older workbooks with mvc- parent IDs still require archived reference candidates. Keep the four duplicate current pairs with distinct archived records for provenance, but do not treat them as independent examples in splitting or weighting. Ricci MP IDs alone do not identify the nonpolar endpoints. Never assume structure ID order implies polar/pseudo/relaxed roles. Download all linked candidates with --include-contribs and inspect their actual labels/symmetry and structure correspondence before selecting. More than one matching contribution is retained, not silently resolved.

## Usage (PowerShell)

    python -m pip install -r requirements-data.txt
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --metadata-dir "path/to/jsons" --dry-run
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --metadata-dir "path/to/jsons" --source smidt --limit 3 --include-contribs
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --metadata-dir "path/to/jsons" --source ricci --limit 3 --include-contribs
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --source zhang --limit 3

MP key is read from MP_API_KEY or a hidden terminal prompt. MPCONTRIBS_API_KEY optionally overrides it for the contributed data service. No keys are written to files. Do not paste credentials into GitHub or chat. Dry-run needs no key. Remove --limit after verifying a small run; cached structures within each source/material folder are reused. Exit code 2 means one or more downloads failed; per-row seed_XXXX.json gives status and exception class. JSON structure is the authoritative site ordering; POSCAR export may group species; no alignment is inferred from output order.

## Next steps (research validation pending)

1. Review contribution labels, compositions, reported vs measured space groups, reference roles, and cell transformations. Align original polar and parent coordinates, including atomic mapping and unwrapping. Validate nonpolar point group and actual subgroup embedding. Keep original PSEUDO and relaxed references separate.
2. BCS PSEUDO baseline: initial direct-minimal-supergroup client implemented; see [BCS.md](BCS.md). Live API validation and extended searches remain pending.
3. ISODISTORT Method 4: decompose validated endpoints, save irrep, order parameter, amplitude, strain and normalization; generate symmetry-adapted interpolation for augmentation, not a physical MEP. Do not expose target modes to Stage 1 inference.
4. Zhang-inspired external geometric check: identify symmetry operations of a reduced framework, apply them to the full structure to generate switched candidates; retain operations and atom mapping, compare geometric midpoints with predicted parent. Do not restrict to mirrors without source verification. No NEB equivalence or stability claim; midpoint may be polar or have no suitable parent. The published approach is not reproduced by this downloader.
5. Audit distortions and strain, group split development data before augmentation. Keep Zhang excluded from model fitting and tuning.

## References

Smidt et al. https://doi.org/10.1038/s41597-020-0407-9
Ricci et al. https://doi.org/10.1038/s41524-023-01193-3
Zhang and Zhu https://doi.org/10.1039/D5TA01199J
MP API https://docs.materialsproject.org/downloading-data/using-the-api/getting-started
MPContribs https://docs.materialsproject.org/services/mpcontribs
BCS PSEUDO https://www.cryst.ehu.es/cryst/pseudosymmetry.html

## Simplified raw layout (v2)

Use a fresh data/raw directory (or rename old raw to a backup). No migration or deletion is performed by the downloader.

    data/raw/manifest.json
    data/raw/development/smidt/mp-661/polar.cif
    data/raw/development/smidt/mp-661/polar.json
    data/raw/development/smidt/mp-661/seed_0002.json
    data/raw/development/smidt/mp-661/references/mp-13178.cif
    data/raw/development/smidt/mp-661/references/archive_<structure_id>.cif
    data/raw/development/ricci/mp-.../polar.cif
    data/raw/external_test/zhang/mp-.../polar.cif

The corresponding .json files preserve original structures. Optional --poscar adds .vasp files. No random-ID subdirectories. Each seed record identifies archived structures and contribution IDs without assigning unknown reference roles. Duplicate polar IDs within a source share a folder; separate row records retain multiple parents. Different sources remain independent. BCS results are saved under each material's bcs directory. The seed index input stays outside raw.

## Version-control policy

Keep the literature-source data (Smidt, Ricci and Zhang), original MP/MPContribs structure files, manifest and per-seed provenance in Git. Keep implementation code, documentation, test fixtures, and small reviewed experimental configurations versioned. Preserve raw BCS reports/candidates and offline reconstruction audit and CIFs in Git. Store bulk trajectories, noisy frames, model predictions, training caches and checkpoints locally under data/generated. Other new top-level data directories are ignored by default. Keep reviewed mapping and mode analysis records separately for reproducibility. Ignoring a path does not remove files already tracked; no source files are deleted by this policy. Preserve sufficient reproducibility metadata and deliberate final benchmark artifacts separately; review upstream redistribution terms before making the repository public.

## Current status and immediate gate (2026-12-06)
The Git tree contains 203 Smidt and 447 Ricci raw seed records; the 164 Zhang rows are reserved but raw Zhang seed files were not found in the tree. The workbook and original metadata exports were not found in the tree; preserve their versions separately. The Stage 1 prepare CLI now retains multiple parent IDs, with pair-level and polar-ID audit counts. It still uses current MP endpoints. Formula/SG-based ID replacements and unchanged IDs both require original-versus-current structural verification before transferring archived polarization or energy labels. Inspect the [research roadmap](../README.md) for the current data-audit gate and historical counts.
