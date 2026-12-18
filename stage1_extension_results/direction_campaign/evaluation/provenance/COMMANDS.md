# Exact commands (calculation server `delta`, 2026-12-13)

Execution code: `~/AI_TOMS/gnn_try/stage1_extension/code` = git archive of 42693861 (generation_audit unchanged since the
final campaign c662ad6c). Draw verifier: `tools/verify_generation_draws.py` (same bytes as in commit e27fa332).
Analysis code: git archive of e27fa332 in `analysis_e27fa332/code` (`analysis/analysis_code_sha256.txt`).

```
cd ~/AI_TOMS/gnn_try/stage1_extension
bash submit_chain.sh          # smoke gen (IDX 1,14,27,28,42,46,49,52; SMOKE=3) -> verify.pbs MODE=smoke
                              # -> qsub -J 1-54 gen.pbs -> verify.pbs MODE=full   (each afterok)
# setup_analysis: extract analysis_code_e27fa332.tar.gz, link data/generated, then
qsub -W depend=afterok:1622.delta analysis.pbs
```

`analysis.pbs` runs the unit tests (`analysis/unit_tests.log`) and

```
python -m models.stage1.extension_direction_analysis --gen-root runs/gen --fits-root runs/fits \
    --verify runs/verify_full --out analysis_e27fa332/results
```

Compact outputs were copied read-only to this folder; raw generation directories, NPZ states with 64-step histories and
checkpoints remain under `runs/` on the server (`server_storage_bytes.txt`).
