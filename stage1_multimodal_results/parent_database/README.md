# Stage 1 multimodal — polar–parent database (v1_2026-12-13)

Status: **built for researcher review. No multimodal CFM has been implemented, fitted or generated.**

Builder: `python -m data_pipeline.build_parent_database --out stage1_multimodal_results/parent_database/v1_2026-12-13`
(code commit da5ab7b9; `manifest.json` records input hashes, parameters and package versions; a rebuild
reproduced every file except `manifest.json` byte for byte). Built only from local sources: no BCS or MPContribs
requests. Zhang & Zhu (2025) records were not read.

## Definitions

* **Polar condition**: one exact polar input structure (content hash) of one material id. The Ricci polar
  structure and the Materials Project `polar.json` submitted to BCS are usually *different inputs*
  (173 role-resolved pairs: median matched displacement 0.020 Å, volume ratio 0.86–1.01). They are therefore
  separate conditions. Their parents are compared only through the cross-input family check below, and
  their geometries are never pooled.
* **Parent family**: the parent space-group operation set, written in the polar cell as right cosets of the
  cell lattice, up to conjugation by a polar operation and a shift along the polar-invariant directions.
  The space-group number alone is never used as the family key. One Smidt condition has two parents with
  the same space group in different families.
* **Geometry variant**: a distinct verified geometry within a family. Two geometries count as identical
  only if the gauge-minimized coordinate RMS is ≤ 0.01 Å and the log-strain difference is ≤ 1e-3. Families
  are never merged on the basis of distance.
* **Gauge**: polar space-group operations together with the site permutation each induces on the polar
  input. U is centered, so translation is removed.
* **Provenance categories** (kept distinct): `smidt_reference`, `ricci_relaxed_reference`,
  `ricci_unrelaxed_candidate`, `bcs_generated_candidate`.

## Verification (common verifier, primary symprec 0.01 Å, grid 0.001/0.01/0.05/0.1)

| Category | Records | Verified | Held | Rejected | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Smidt reference | 200 | 199 | 1 | 0 | held: reported/measured SG disagreement; 8 verified exceed the model strain cap (flag only) |
| Ricci relaxed | 178 | 165 | 13 | 0 | = previous 164 + 1 strain-cap record (now verified and flagged); held 6 not embedded, 6 no correspondence, 1 alternate assignment |
| Ricci unrelaxed | 178 | 171 | 7 | 0 | separate from relaxed references pending eligibility review |
| BCS candidates | 2346 | 345 | 70 | 1931 | 347 prescreen: 345 verified, 2 held. Other reconstructed: 175 rejected (parent polar), 68 held (66 SG disagreement). Over tolerance 1705, composition mismatch 42, geometry error 9 |

Ricci records without resolved roles (269) or without cached structures (70) are listed as `unresolved_source`.
Regression against the published arrays: 199 Smidt + 164 Ricci relaxed records reproduce frac/lattice/strain
exactly, with a maximum difference of 0. For Smidt the verifier uses the source correspondence (frame site
order and path-unwrapped coordinates).

Verifier changes relative to `verify_ricci_pairs`, all covered by tests:

1. Duplicate operations that differ only by a lattice translation are removed before indices are counted.
2. Parent operations that do not preserve the polar cell basis are no longer lost. This affected 5 Smidt
   cases (R3m→P-43m, Amm2→P-62m).
3. If the matcher's minimum-RMS correspondence breaks the embedding, polar-consistent re-basings of equal
   volume are tried. This added 3 BCS candidates (flagged `polar_consistent_alternative`); it changed no
   Ricci outcome.

## Population (verified only)

| | Smidt | Ricci | BCS |
| --- | ---: | ---: | ---: |
| Polar conditions with ≥1 verified parent | 180 | 174 | 242 |
| 1 family | 169 | 171 | 170 |
| 2 families | 11 | 3 | 54 |
| 3 families | – | – | 17 |
| 4 families | – | – | 1 |

* Total: 806 polar conditions (630 materials); 596 have a verified parent; **86 have ≥2 families**; 701 families.
* Ricci relaxed vs unrelaxed from the same contribution: 159 same family (geometry variants), 3 different families.
* Smidt: 20 materials have 2–3 paths; 17 of these share one polar input. 8 same-family pairs come from
  different source parent ids.
* Identical-geometry duplicates: 13 (11 BCS, 2 Smidt).
* Pairwise distances, gauge-minimized, fixed polar chart (`mode_statistics.csv`):
  * same-family pairs: coordinate RMS median 0.052 Å (max 0.60);
  * different-family pairs: median 0.73 Å (min 0.0008 Å).
  * Small separation does not imply the same family.
* There are 10 proper-subgroup relations between families of the same condition.
* Joint metric: ℓ = 1 Å with γ = 0.1, 1 and 10. Coordinate and strain distances are also stored separately.
  These weights are diagnostic defaults, not calibrated energy weights.
* Noise-normalized separation is **deferred**. No frozen, leakage-controlled polar-only magnitude estimator is
  part of this database. The noise formula (α 0.25, floor 0.01 Å, centered RMS) is recorded in the manifest.

## Cross-source overlap (material level)

Smidt shares no material with Ricci or BCS. Ricci and BCS share 105 materials. In these, each BCS candidate
was also verified against the Ricci polar input; these checks are diagnostic only and add no geometry.

* 279 checks: 151 verified, 88 parent polar, 40 held.
* In 95 of the 105 materials, some BCS candidate reproduces the family of the Ricci relaxed reference.
* 42 verified BCS candidates lie in families not observed in Ricci.

## Limits

* Labels are incomplete: only observed parents are included. A single observed reference does not establish a
  unique parent, and unobserved parents are not negative labels.
* The BCS search covered direct minimal supergroups only (maxdelta 2.0 Å, at most 30 candidates).
  BCS parents are crystallographic candidates, not DFT-validated structures.
* Paths are endpoint-linear and geometric, not minimum-energy paths. No irreps or ISODISTORT mode amplitudes
  were computed.

## Files (`v1_2026-12-13/`)

* `manifest.json`: provenance, parameters, definitions and summary.
* `polar_index.json`: per condition: counts, search scope, completeness and physical-validation status.
* `parent_index.json`: per non-rejected parent: checks, embedding, family/variant, magnitudes, flags.
* `mode_index.json`: families, variants, subgroup relations, cross-input family correspondence.
* `mode_statistics.csv`: pairwise distances, raw and gauge-minimized.
* `verification_ledger.json`: every source record with its status and reason.
* `held_candidates.json`: held records.
* `structures/`: polar inputs and parent source structures.
* `aligned_pairs/`: two-frame aligned pairs per condition, with U and E.
* `SHA256SUMS.txt`: file hashes.
