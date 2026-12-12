# Frozen Smidt grouped 3-fold membership

This directory reconstructs the previously reported exploratory split (seed 42, 400 deterministic greedy trials) from the unchanged audited path table. The earlier per-path assignment was not persisted; the exact algorithm was rerun on the identical Git blob and reproduces all reported fold counts. There is no independently archived old membership to compare against. This commit freezes the reconstructed membership for all subsequent experiments.

| Held-out fold | Low | Medium | High | Paths | Groups | A train | B train | C train | D train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold_1 | 6 | 18 | 36 | 60 | 42 | 11 | 34 | 73 | 118 |
| fold_2 | 5 | 17 | 37 | 59 | 41 | 12 | 35 | 72 | 119 |
| fold_3 | 6 | 17 | 36 | 59 | 42 | 11 | 35 | 73 | 119 |

- `grouped_3fold_splits.json`: canonical exact path IDs for each outer fold, cohort A/B/C/D, and the 22 historical test paths. Includes source provenance, bounds and verification.
- `fold_membership.csv`: all 200 path IDs, original role, frozen fold, dmax, RMS, polar ID, composition and audited group.
- `generate_grouped_3fold.mjs`: reproducible original JavaScript algorithm and checks; no third-party dependency. Node.js is only needed if regenerating, not for training. From repository root: `node trajectory_audit_results/grouped_3fold/generate_grouped_3fold.mjs`. Optional positional input CSV and output directory. Use LF source bytes matching the Git blob SHA.

## Protocol

A: dmax < 0.1 Å; B: 0.1 ≤ dmax < 0.3 Å; C: dmax ≥ 0.3 Å; D: union. Each model evaluates the same outer fold. The existing 22 historical test paths must not be evaluated or used for model selection in this campaign. The 178 development paths include the former training and validation sets; these are development OOF results, not a pristine independent final test.

The JSON is a canonical membership manifest, **not** a drop-in legacy train_flow.py --split file. Implement the previously agreed opt-in fixed-budget mode and map the explicit memberships without re-splitting. Verify the source trajectory SHA256 and actual path/group/alias membership against the original trajectory and manifest on the server before fitting. Use last.pt at epoch 100; do not evaluate outer folds during fitting or automatically evaluate the historical test. For GAN, training generation must come only from the same fold's CFM and its actual training paths; other-fold OOF data may leak the held-out fold.

## Verification and limitations

The generator was evaluated twice against the audited CSV with identical output; all path/group/composition/polar-ID overlaps were checked, including against the historical test. Group IDs inherit the original audited composition+known-alias grouping; this is not an independent re-audit of raw structure equivalence. The Node CLI wrapper has not been executed on the server. No model fitting or training-code modification is performed here.
