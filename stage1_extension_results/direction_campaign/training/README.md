# Stage 1 Extension: training campaign records (54 fits)

Read-only analysis of the completed fitting campaign. **No generation or held-out evaluation has been run**, so this
folder makes no claim about direction learning or generation accuracy. The generation protocol was frozen before
any generation (`generation_protocol_frozen.json`). No checkpoint was selected, replaced or refitted.

## Matrix

| Arm | Training data | Path | Training alpha |
|---|---|---|---|
| I1 | Smidt | linear | 0 |
| I2 | Smidt + Ricci | linear | 0 |
| I3 | Smidt | linear | 0.25 |
| I4 | Smidt + Ricci | linear | 0.25 |
| C1 | Smidt | archive | 0 |
| C2 | Smidt | archive | 0.25 |

3 grouped folds x seeds 42/43/44. Exact optimizer updates 11800 / 11900 / 11900. V1 objective, Uniform-1 time
sampling, AdamW lr 1e-3, grad clip 1.0, hidden 128 / 4 layers / 16 frequencies, noise floor 0.01 A, `last.pt` only.

## Integrity (`INTEGRITY_REPORT.json`: all 19 checks pass)

- Smidt training 118/119/119; with Ricci 282/283/283 (the same 164 verified relaxed Ricci paths in every fold).
- Outer population 60+59+59 = 178 paths, 125 groups. Historical test (22) is not in any training set. No Ricci
  composition is shared with any Smidt path.
- Training splits, outer membership and Ricci membership match the frozen manifests. Data, manifest and input
  SHA256 values match on the server.
- The server code tarball equals `git archive` of 42693861. PBS array 1611: 54/54 subjobs finished with exit 0, and
  no errors appear in the logs.
- Initial parameters are identical across the 6 arms for each fold/seed. They differ between seeds and are the same
  across folds within a seed.
- C-2 seed 42 matches the final-campaign Model D in all 3 folds: the model tensors are equal and the training
  history is identical. The checkpoint files are not byte-identical because they hold extra provenance keys.
  Generation reproducibility is not tested yet (see `c2_seed42_vs_final_model_D.json`).

## Files

- `training_matrix.csv`: one row per fit. It holds counts, exposure by source, epochs, objective components (first,
  last, last complete and mean of the last 10 complete epochs), wall time, initial-parameter and checkpoint hash
  prefixes.
- `training_objective_summary.csv`: tail-10 objective by arm x fold (SD over 3 seeds) and over all 9 runs.
- `exposure_summary.csv`, `exposure_per_path.csv.gz`: updates per source and distortion band, and per path with
  composition/alias group.
- `training_histories.csv.gz`: all 54 histories in long form.
- `run_inventory.json`: per-fit PBS status, time/RSS, checkpoint SHA256 and record hashes.
- `records/`: the original per-fit records, scheduler logs and final-campaign Model D records (exact server bytes).
- `provenance/`: commands, collection script, environments, `qstat` output, `fit.pbs`, and the server hash ledger.

## Limitations

- Equal updates are not equal exposure. In Smidt+Ricci arms about 58% of updates go to Ricci paths, so each Smidt
  path is seen about 42 times instead of 100. Equal updates also do not imply equal convergence.
- The training loss of Smidt+Ricci arms mixes the two sources. Linear and archive arms have different targets, and
  alpha=0.25 arms include training noise. The objective values are therefore not comparable across these factors
  and say nothing about generation accuracy.
- Ricci is used for training only, so this campaign has no Ricci held-out result.
- Checkpoints, raw trajectories and generation outputs stay on the calculation server; only their hashes are here.
