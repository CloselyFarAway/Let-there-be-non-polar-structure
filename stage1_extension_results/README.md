# Stage 1 Extension — Ricci endpoint pairs and training-expansion membership

Compact outputs of the offline Ricci verification and the per-fold membership audit used by the
Stage 1 Extension 2×2 direction-learning campaign. Bytes are kept exactly (`.gitattributes: * -text`);
check with `SHA256SUMS.txt`. Large checkpoints and run outputs stay on the calculation server.

## ricci_verify_2026-12-12/ — `data_pipeline/verify_ricci_pairs.py` (commit 028cfc4f)

| File | Content |
|---|---|
| `verification_ledger.json` | All 517 Ricci metadata records: role resolution, per-check results, exclusion reasons |
| `relaxed_reference_paths.json` | 164 verified polar → relaxed nonpolar pairs as 2-frame trajectories (times 0, 1) |
| `unrelaxed_candidate_paths.json` | 171 verified polar → unrelaxed (pseudosymmetric) nonpolar pairs; a separate candidate type, not used for training |
| `run.log` | Per-record outcome of the verification run |

Counts: 517 metadata records, 447 curated seeds, 179 records with source-resolved roles. Of the 179,
164 relaxed pairs verified, 14 held by structure checks (parent-subgroup embedding 6, common-cell
correspondence 6, alternate site assignment 1, strain cap 1) and 1 not cached (Sr2CdAs2, mp-867203).
Unrelaxed: 171 verified, 7 held (reported pseudo space group mismatch).

The trajectories are endpoint-linear geometric paths in a common aligned representation. They are
not minimum-energy or physical switching paths. No ISODISTORT mode decomposition has been applied yet.

## ricci_membership_2026-12-12/ — `data_pipeline/audit_ricci_membership.py` (commit 42693861)

| File | Content |
|---|---|
| `membership.json` | Frozen `stage1_training_expansion/v1` membership: per-fold Ricci train / excluded lists, input hashes |
| `audit_report.json` | Per-fold counts, exclusion reasons, membership hashes, fold differences, matcher settings, rules |

Result: all 164 relaxed pairs retained in every grouped fold (0 excluded; identical membership hash
`fb009a82…` in fold_1–3). No Ricci record shares a reduced composition or known alias with any Smidt
record (outer, historical test or training) or with another Ricci record. Because of that, no structure
pairs needed matching. The Ricci set is training-only. Conclusions are limited to its effect on
held-out Smidt generalization.

`audit_report.json` records the absolute input path used on the PC where the audit ran; the hashes,
not the paths, identify the inputs.
