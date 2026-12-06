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

Per-material bcs/ directories under data/raw and the offline reconstruction under data/bcs_reconstructed are versioned. Preserve original responses and reviewed derived geometry separately. Bulk trajectory and training data remain ignored.

## PSEUDO transformation request normalization (protocol v2)

The minsup output may contain comma-separated basis vectors and symbolic free origin parameters (r, s, t). Normalize to the space-separated abc form expected by the GSAS-II API wrapper, retaining fixed rational origin shifts and setting entire free-parameter terms to zero with origin=yes. Keep the original and submitted transformation in result.json. The first observed live run for mp-1029932 returned short candidate responses, not valid idealized structures; the normalization is a source-supported fix hypothesis, not yet live-validated. Unclassified candidate responses now print and store a short text preview. No changes to the displacement tolerance or the reference data.

## Protocol v3: numeric transformation fields

The live v2 run returned "Transformation matrix not properly defined" for all ten candidate requests. Avoid the abc string parser by leaving trmat_abc empty and supplying x1..z4 as rational strings. BCS defines concise basis expressions as columns of P (https://cryst.ehu.es/cryst/trmatrix.html); serialize rows of (P,p), with free origin parameters set to zero and origin=yes retained. Log submitted_matrix_fields. This is a new request-format hypothesis, pending live verification. Unit fixtures cover non-diagonal matrices and fractional coefficients. A one-candidate smoke test (--max-candidates 1) intentionally reports incomplete if more candidates exist; inspect the individual candidate status instead.

## Offline geometry reconstruction: Ricci 447 (2026-12-06)

The uploaded run contains 447 result.json files at maxdelta=2.0, 385 completed and 62 incomplete; 2,346 candidates in total, including 1,705 over_tolerance, 288 nonpolar_candidate_unverified, 278 requires_review and 75 errors (17 ValueError, 58 SymmetryUndeterminedError). All 75 errors have candidate TXT files. BCS itself notes that cell parameters are not symmetrized and rounded coordinates can cause Wyckoff assignment issues. The reconstruction stage is independent of the live request protocol; do not re-query BCS to repair existing files.

    python -m pip install -r requirements-data.txt
    python -m data_pipeline.reconstruct_bcs

This command reads raw Ricci maxdelta=2.0/symprec=0.01 results, never calls BCS, never overwrites the original response or result.json, and writes a separate audit and expanded P1 CIFs. It uses Gemmi's reference setting (origin choice 2 where applicable), group averaging of the lattice metric G' = mean(R^T G R), and a bounded Cartesian projection onto the affine site stabilizer (0.01 Å maximum correction). Require exact orbit multiplicities, non-overlapping orbits and equal reduced composition. Record original/corrected cells, principal stretches, source TXT hash and snap magnitudes. Reject composition mismatches; do not repair stoichiometry by deleting atoms. The preliminary distance check is only a near-overlap guard, not a bond-length or stability test. The expanded P1 CIF header is an export convention, not the actual inferred space group. If pymatgen is installed, independently detect symmetry at symprec=0.01 Å. No training eligibility is assigned here.

Executed on all 641 available candidate TXT files using Gemmi/NumPy: 590 geometries reconstructed with matching reduced composition (415 reported nonpolar candidates across 248 polar inputs); 42 composition mismatches and 9 overlapping-orbit failures. Of the original 75 errors, 53 were reconstructed with matching composition, 13 had composition mismatches, and 9 had overlapping orbits. Three corrected cells have principal stretch deviations greater than 10%; flag for review, not automatically admissible. The 1,705 over-tolerance results remain unchanged. Pymatgen/spglib were unavailable in the execution sandbox; independent space-group detection is still pending. These are not verified parent matches, and do not establish reproduction of Ricci's selected reference. MAD, atom correspondence and embedded subgroup relation still need validation. Raw BCS MAD does not include the new metric correction.
