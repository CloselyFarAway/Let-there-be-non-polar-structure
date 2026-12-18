# Stage 1 time-sampling fits (15 runs)

Training outputs of the time-sampling experiment on the `dmax_030` cohort (Model B), run on the delta server on 2026-12-11.
Source directory on the server: `outputs/stage1/trajectory_update/`.

## Runs

| Name | `--time-sampling` | `--time-samples` | `--seed` |
|---|---|---|---|
| `dmax_030_v1_gs_u1` | uniform | 1 | 42 |
| `dmax_030_v1_gs_u9`, `dmax_030_v1_gs_u9_seed43` … `_seed48` | uniform | 9 | 42–48 |
| `dmax_030_v1_gs_s9`, `dmax_030_v1_gs_s9_seed43` … `_seed48` | stratified | 9 | 42–48 |

All other settings are identical to the original V1 GS run (`dmax_030_v1_gs`): 100 epochs, lr 1e-3, hidden 128, 4 layers,
16 frequencies, noise scale 0.25, generation selection every 5 epochs against baseline `before_audit/dmax_030/best.pt`
(sha256 `f98d988e…`, epoch 47), `--generation-seed 42`. The exact command of each run is in `logs/<name>.time`.
All 15 runs finished 100 epochs with exit status 0.

`u1` uses the default settings and should reproduce the original `dmax_030_v1_gs` run.
`u9` and `s9` with the same seed consume the random number generator identically, so they form matched pairs.

## Contents

- `<run>/`: `history.csv`, `metrics.json`, `run_config.json`, `split.json`, `generation_baseline.json`,
  `generation_history.jsonl`, `generation_selection.json`
- `logs/`: training log (`.log`) and `/usr/bin/time -v` output (`.time`) of each run
- `target_consistency.json`: target consistency check run before training
- `SHA256SUMS.txt`: hashes of every file above, computed on the server
- `checkpoints.sha256`: hashes of all 405 checkpoint files (`*.pt`, including `generation_checkpoints/`), computed on the server

## Not included

The checkpoints themselves (about 790 MB) are not in the repository; they stay on the server.
`checkpoints.sha256` identifies them. Which checkpoint to keep is decided after analysing these results.

## Verify

```
sha256sum -c SHA256SUMS.txt            # in this folder
sha256sum -c checkpoints.sha256        # on the server, in outputs/stage1/trajectory_update/
```
