# Exact commands

## Fitting (calculation server `delta`, PBS Pro, 2026-12-12)

Code: `git archive` of commit 42693861642f085031c16bfa231a6dc02b459021 (tarball SHA256 60af13cb9003483b739b840cfab42e83797e74c424be80c8afc42d9cb004d52d,
reproduced byte-for-byte from the repository on 2026-12-13).

```
cd ~/AI_TOMS/gnn_try/stage1_extension
qsub -J 1-54 fit.pbs          # array job 1611[]; fit.pbs in this folder
```

Rebuild the code tarball locally:

```
git -c core.autocrlf=false archive --format=tar.gz "--add-virtual-file=COMMIT:42693861642f085031c16bfa231a6dc02b459021\n" \
    -o code.tar.gz 42693861642f085031c16bfa231a6dc02b459021
```

## Record collection (read-only on the server, 2026-12-13)

```
ssh delta bash -s < collect_server_records.sh > collect.tar.gz
```

The script writes `environment.txt`, `qstat_1611.txt`, `remote_hashes.json` (SHA256 of every record, log and checkpoint,
input file hashes, and the C-2 seed 42 versus final-campaign Model D tensor comparison) and a tarball of `runs/fits`
without `*.pt`. Checkpoints were not copied.

## Analysis (PC, from the repository root)

```
python -m models.stage1.extension_training_analysis --collected <extracted collect.tar.gz>/x \
    --code-commit 42693861642f085031c16bfa231a6dc02b459021 \
    --local-code-tar-sha256 60af13cb9003483b739b840cfab42e83797e74c424be80c8afc42d9cb004d52d \
    --out stage1_extension_results/direction_campaign/training
python -m unittest discover -s tests -p "test_*.py"     # 108 tests OK
```

`models/stage1/extension_training_analysis.py` and `tests/test_extension_training_analysis.py` are in the same commit as
this folder. Environments: `environment_delta.txt`, `environment_pc.txt`.
