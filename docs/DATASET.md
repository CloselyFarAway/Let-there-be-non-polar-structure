# Dataset acquisition and provenance

## Inputs and boundaries

Use the curated 815-row workbook (Ferroelectric Database and Notes sheets) as the master index. Keep it and original MPContribs JSON exports in a local directory, not committed. All generated output defaults to data/raw (gitignored). Smidt and Ricci belong to development; Zhang is reserved external test. This is not a train/validation split: structural/prototype leakage screening and grouping of multiple parents must be completed before augmentation or fitting. The workbook records two removed Zhang IDs also present in Ricci (mp-863754 and mp-863755); do not silently reintroduce them to the external set.

Current MP IDs are for retrieving current structures. Historical aliases are for matching the original contributions, not downloading obsolete IDs. Preserve row IDs even when polar MP IDs repeat. Smidt parent IDs beginning mvc- cannot be fetched as current MP IDs; use archived contribution candidates or explicit reviewed reference. Ricci MP IDs alone do not identify the nonpolar endpoints. Never assume structure ID order implies polar/pseudo/relaxed roles. Download all linked candidates with --include-contribs and inspect their actual labels/symmetry and structure correspondence before selecting. More than one matching contribution is retained, not silently resolved.

## Usage (PowerShell)

    python -m pip install -r requirements-data.txt
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --metadata-dir "path/to/jsons" --dry-run
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --metadata-dir "path/to/jsons" --source smidt --limit 3 --include-contribs
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --metadata-dir "path/to/jsons" --source ricci --limit 3 --include-contribs
    python -m data_pipeline.download --excel "path/to/workbook.xlsx" --source zhang --limit 3

MP key is read from MP_API_KEY or a hidden terminal prompt. MPCONTRIBS_API_KEY optionally overrides it for the contributed data service. No keys are written to files. Do not paste credentials into GitHub or chat. Dry-run needs no key. Remove --limit after verifying a small run; cached structures are reused. Exit code 2 means one or more downloads failed; per-row record.json gives status and exception class. JSON structure is the authoritative site ordering; POSCAR export may group species; no alignment is inferred from output order.

## Next steps (not implemented)

1. Review contribution labels, compositions, reported vs measured space groups, reference roles, and cell transformations. Align original polar and parent coordinates, including atomic mapping and unwrapping. Validate nonpolar point group and actual subgroup embedding. Keep original PSEUDO and relaxed references separate.
2. BCS PSEUDO baseline: use identical input and a declared tolerance sweep; retain failed searches. Automated GSAS-II access requires BCS API key registration: https://advancedphotonsource.github.io/GSAS-II-tutorials/RegisterBilbao/RegisterBilbao.html . No live BCS requests in this version.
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
