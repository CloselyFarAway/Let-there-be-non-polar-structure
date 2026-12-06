# BCS PSEUDO baseline: initial client

Reference implementation for API protocol: GSAS-II, [BCS_API.py](https://github.com/AdvancedPhotonSource/GSAS-II/blob/main/GSASII/Bilbao/BCS_API.py) and [SUBGROUPS.py](https://github.com/AdvancedPhotonSource/GSAS-II/blob/main/GSASII/SUBGROUPS.py). The HTTP client and parser here are project-specific; PSEUDO and CIF2STANDARD are external BCS methods, not our algorithm. Cite Capillas et al., Z. Kristallogr. 226, 186–196 (2011), https://doi.org/10.1524/zkri.2011.1321 and the BCS citation guide https://cryst.ehu.es/html/doc/bcs_cite.html.

Use the MP polar structure (same source as eventual GNN inference), not an archived parent. Input symmetry detection uses pymatgen/spglib symprec=0.01 angstrom by default. CIF export with refinement can change coordinates slightly; the exact submitted CIF and standard setting are saved. CIF2STANDARD returns a BCS structure description; minimal-supergroup search returns candidate transformations; mysuper queries each lattice/Wyckoff-compatible candidate at the same maxdelta. Both raw HTML and candidate structures are preserved. The generated CIF is reconstructed from the idealized asymmetric unit; check BCS setting, atom mapping, composition, and group-subgroup embedding before use. A matching nonpolar space group is not a sufficient parent validation.

PowerShell:
    python -m data_pipeline.bcs --source ricci --limit 1 --maxdelta 2.0 --dry-run
    python -m data_pipeline.bcs --source ricci --limit 1 --maxdelta 2.0
    python -m data_pipeline.bcs --source ricci --mpid mp-123 --maxdelta 0.5 1.0 2.0

BCS_API_KEY is optional environment variable; otherwise key is entered via hidden prompt. Never share the key. Sequential requests with at least 1 s delay, default 2 s; stop on 401/403/429. Confirm service usage conditions before a large batch. Default is one material and at most 30 candidate queries. 0 limit explicitly selects all. A completed result is cached for the input hash and settings. Incomplete searches should be reviewed; no automatic retries for individual network requests.

Important limitations: only DIRECT minimal supergroups in the standard input cell; no pseudolattice branch for low-symmetry cells, higher-index search, recursive supergroup search, or final candidate ranking. A completed query is not proof that all possible nonpolar parents were explored. No automatic training labels. The live BCS response parser must be checked against actual server output before scaling. A malformed/unclassified response is not a physical failure. The HTML table and idealized coordinate schema are based on upstream GSAS-II; fixtures test parsing, not the remote service.

## Output versioning

Per-material bcs/ directories under data/raw are ignored by Git. Keep the downloaded source structures and manifest versioned, and preserve BCS results locally or in a separate research backup. Promote only deliberately reviewed benchmark summaries with their settings, code commit and input identifiers into version control.

## PSEUDO transformation request normalization (protocol v2)

The minsup output may contain comma-separated basis vectors and symbolic free origin parameters (r, s, t). Normalize to the space-separated abc form expected by the GSAS-II API wrapper, retaining fixed rational origin shifts and setting entire free-parameter terms to zero with origin=yes. Keep the original and submitted transformation in result.json. The first observed live run for mp-1029932 returned short candidate responses, not valid idealized structures; the normalization is a source-supported fix hypothesis, not yet live-validated. Unclassified candidate responses now print and store a short text preview. No changes to the displacement tolerance or the reference data.

## Protocol v3: numeric transformation fields

The live v2 run returned "Transformation matrix not properly defined" for all ten candidate requests. Avoid the abc string parser by leaving trmat_abc empty and supplying x1..z4 as rational strings. BCS defines concise basis expressions as columns of P (https://cryst.ehu.es/cryst/trmatrix.html); serialize rows of (P,p), with free origin parameters set to zero and origin=yes retained. Log submitted_matrix_fields. This is a new request-format hypothesis, pending live verification. Unit fixtures cover non-diagonal matrices and fractional coefficients. A one-candidate smoke test (--max-candidates 1) intentionally reports incomplete if more candidates exist; inspect the individual candidate status instead.
