# Source provenance (2026-12-11)

## Repository

- Local clone: `D:\workspace\Let-there-be-non-polar-structure`.
- Remote: `origin https://github.com/CloselyFarAway/Let-there-be-non-polar-structure.git`, branch `main`.
- HEAD is `f73fcef400f69557e8c8ad01e6a77108169b1c0b` (2026-12-09 18:03:04 +0900, "Enable fixed development panels and document full server audit campaign"). The branch was in sync with `origin/main` at the time of the check.
- Git was used read-only through GitHub Desktop's bundled git 2.56.1: `C:\Users\jinhyeon\AppData\Local\GitHubDesktop\app-3.7.2\resources\app\git\cmd\git.exe`.
- `git status`:
  - There are no tracked modifications. `git diff --stat HEAD` is empty.
  - Untracked: `CODEX_STAGE1_RESEARCH_HANDOFF.txt`, `export/`, `server_audit_campaign_2026-12-11.zip`, and this `audit_stage1_verified/`. `outputs/` and `data/generated/` are gitignored.
- `core.autocrlf = true`. Working-tree files are CRLF and blobs are LF.

## How the code reached delta (no git on delta)

The code was deployed by tarball, not by checkout. There is therefore no "commit executed on the server". Provenance rests on content hashes.

1. 2026-12-09 21:46: `D:\workspace\delta_bundle\stage1_campaign\code_update.tar.gz` (SHA-256 `2c6580c5e5b0971865f085771e5ed3d441a652308acb0e0426a14348c2b522ff`) was built from the PC working tree.
   - It contains: `models/stage1/audit_flow.py`, `tests/test_flow_specification.py`, `docs/{EXPERIMENT_LOG,STAGE1_AUDIT,STAGE1_FAILURE_ANALYSIS,STAGE1_SERVER_CAMPAIGN}.md`, `README.md`.
   - The rest of `models/` had been deployed by earlier bundles and was confirmed identical by MD5 before the campaign.
2. `setup_campaign.sh` extracted the tarball into the project on delta and printed `md5sum`.
   - `audit_flow.py` `2c0dcf30eae3aedca7305b1ad78a25e6`, the same as the PC.
   - The 4 regression test files ran: 21 tests, all OK. This is recorded in this session's transcript; no log file was kept.
3. 2026-12-11 re-verification (server_checksums/code_sha256.txt, computed on delta):
   - All 32 `models/**/*.py` and `tests/**/*.py` on delta are byte-identical to the PC working tree (INTEGRITY_REPORT.json → code: 32 match).
   - Every one of them has `git hash-object` equal to the `HEAD:` blob. They are identical to HEAD `f73fcef4` up to CRLF/LF (`code.all_equal_HEAD = true`).
   - On delta, the newest mtime of a .py is 2026-12-09 18:04 (server_checksums/code_mtime.txt). No code file was modified after deployment, but note that tar restores the PC mtimes.

Conclusion: the code that produced Step 1–3 is content-identical to HEAD `f73fcef4`.

- This is a fact about the code on delta at check time (2026-12-11). Hash identity at deployment plus the absence of later modification makes it the code that ran on 12-09 and 12-11. There is no runtime hash log inside the jobs.
- `protocol.json` records data, split and checkpoint SHA-256 but not a code hash.

## Campaign scripts (delta, SHA-256; copies in server_checksums/)

| file | SHA-256 | note |
|---|---|---|
| campaign_manifest.txt | 55d34ae6… | 90 lines; every line's options equal the run's protocol.json options (checked by script) |
| make_manifest.sh | e6b98674… | generated the manifest with threads = 6 |
| campaign.pbs | 69ff49e0… | **current** version (2026-12-11 10:16). It added `LINE=` reruns and a 60 s checkpoint wait. Array 1599 (90 subjobs) ran with the earlier version, which lacked those two additions; the version is not hashed. The 4 reruns (jobs 1600–1603) used the current one. The PBS wrapper does not alter the audit command. |
| thread_bench.pbs | 8f274e46… | Step 1 (`BENCH=smoke`, job 1596) and Step 2 (`BENCH=path`, job 1597) |

## Data and checkpoints

- `data/generated/stage1/smidt_full/trajectories.json`: `e8bb8e5d…`
- `data/generated/stage1/cohorts/splits.json`: `3e00ea5b…`

These two files are the same on delta and the PC, and the same as every `protocol.json` (99 checked, 0 mismatches).

- All 81 checkpoint files under `outputs/stage1/before_audit/dmax_030_v{1,2,3}_gs/` on delta are byte-identical to the local copies in `outputs/stage1/before audit/` (generation_history_crosscheck.json).
- Each run's `checkpoint_sha256` equals the delta file.

## Execution environment

- delta node01: Intel Xeon 6740P, 2 sockets, 96 CPUs, 4 NUMA nodes.
- Python 3.14.6, torch 2.15.0+cpu, MKL 2024.2, OpenMP backend (thread_bench/environment.txt).
- Campaign settings: 6 threads per job (`OMP_NUM_THREADS = MKL_NUM_THREADS = 6`), PBS Pro 23.06, array `qsub -J 1-90%16`.

## Code locations of the metrics

See metric_definitions.md, which gives file:line for HEAD f73fcef4.
