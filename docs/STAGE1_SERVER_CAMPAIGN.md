# Server campaign — frozen velocity-field audit

2026-12-09. Researcher reports 4 concurrent jobs, 24 CPU cores per job,
queue permits further submissions. No scheduler type assumed. This is
a diagnostic campaign, not a new training run.

## Order and budget

1. Preserve A results already running or completed: 6 checkpoints,
   22 validation paths, K=10, seed 42. Do not overwrite outputs.
2. C: use every available planned 5-epoch snapshot, epochs 5 through
   100, for each V1/V2/V3. A's V1-GS70, V2-GS65, V3-GS100 are
   byte-identical only if hashes establish this; reuse verified
   duplicates. The six coarse epochs 5/20/40/60/80/100 are the first
   analysis milestone, not a reason to discard intermediate results.
   Up to 60 snapshot evaluations, 13,200 validation draws. A and C
   together require up to 14,520 draws before deduplication.
3. D: six A checkpoints, full 59 training paths, K=10, seed 42:
   3,540 draws. Compare with A using common-support strata; no test
   partition. A+C+D maximum 18,060 draws and 9,824,640 nominal field
   evaluations at 544 per draw before deduplication.
4. Independent latent bank seed 43: six A checkpoints on validation,
   1,320 extra draws. Compare paired path-level summaries, not draws
   as independent materials.
5. E: expanded numerical control on all 22 validation paths and all
   six A checkpoints (same K=10, seed42, --numerical-refinement 2
   --solver-sweep), projected first; unprojected full population
   as a separate run. No need to duplicate an existing exact result.
   Use separate output directories. This is substantially more costly
   than A because refined solves and suffix restarts are included.
   Check convergence before interpreting the numerical reference.
6. B and fine E: after A, fix the 6–8 path panel with explicit IDs,
   V2-GS first then V1/V3 GS; 2 common draws, 64 windows, all three
   finite-difference scales (0.025/0.05/0.1), projected/unprojected,
   and instantaneous/source transport. Extend to all 10 draws or
   additional checkpoints only after comparing scale robustness.
   Never use the fine panel to estimate population prevalence.

No automatic architecture/loss/sigma_min changes. Keep original six
checkpoints and source data. Use raw artifacts for detailed statistics.

## CPU allocation

A job can use --threads 24, but PyTorch dense small-crystal operations
may run more slowly with many threads. Measure the SAME smoke command
on the same node with 4, 6, 12 and 24 threads (separate output paths);
record wall time, max RSS, CPU model, PyTorch/BLAS version. Select a
fixed thread count for campaign; if 6 threads wins, four independent
6-thread processes inside one 24-core allocation are a possible
optimization only after checking memory and scheduler policy.
Do not start more than four scheduler allocations concurrently.
Set OMP_NUM_THREADS and MKL_NUM_THREADS consistently if applicable.
The audit processes paths serially; 24 allocated cores do not imply
24-fold speedup.

## Scheduler-independent command manifest

Run from repository root on the server, with source files, split,
checkpoints and Python environment copied. Verify data/checkpoint
hashes. Run regression tests before submitting new jobs.
Use the following shell snippet (bash) to print one complete command
per audit; it does NOT submit or launch jobs. Save it to a text file
if convenient and redirect output to a manifest. Submit each line as
a separate job through the server's actual scheduler. Do not run
the entire manifest in four copies. Existing A results are retained;
the manifest intentionally prints C, D, seed43 and E jobs only.
Check each checkpoint exists and that output directories are unused.
If the server uses PowerShell, adapt the shell syntax, not the flags.

```bash
P=data/generated/stage1/smidt_full/trajectories.json
S=data/generated/stage1/cohorts/splits.json
T=24
ROOT=outputs/stage1/server_audit
common="--paths $P --split $S --cohort dmax_030 --threads $T --candidates 10 --steps 64 --windows 8 --seed 42"
for v in 1 2 3; do
  model="outputs/stage1/dmax_030_v${v}_gs"
  for e in $(seq 5 5 100); do
    epoch=$(printf '%04d' "$e")
    printf '%s\n' "python -m models.stage1.audit_flow $common --checkpoint $model/generation_checkpoints/epoch_$epoch.pt --out $ROOT/C_v${v}_e$epoch"
  done
  for kind in total generation; do
    ck="$model/best_$kind.pt"
    tag="v${v}_$kind"
    printf '%s\n' "python -m models.stage1.audit_flow $common --partition train --checkpoint $ck --out $ROOT/D_$tag"
    printf '%s\n' "python -m models.stage1.audit_flow $common --seed 43 --checkpoint $ck --out $ROOT/seed43_$tag"
    printf '%s\n' "python -m models.stage1.audit_flow $common --checkpoint $ck --out $ROOT/E_projected_$tag --numerical-refinement 2 --solver-sweep"
    printf '%s\n' "python -m models.stage1.audit_flow $common --checkpoint $ck --out $ROOT/E_unprojected_$tag --numerical-refinement 2 --solver-sweep --unprojected"
  done
done
```

The explicit last --seed 43 overrides the common seed 42 in argparse.
The manifest emits 84 commands: C 60, D 6, independent bank 6, E 12.
Review missing files, deduplicate exact checkpoint/settings runs, and
prioritize A completion, coarse C epochs and D before other C epochs,
then E. Queue only after smoke/regression verification. Use scheduler
stdout/stderr per job, and retain incomplete directories as failed
attempts rather than overwriting them. A nonzero exit is not an
instruction to silently drop a path. Separate outputs also prevent
parallel write collisions.

## Fine panel command (after A)

Use repeatable --path-id, preserving declared panel membership and
order. Example single anchor only (not a selected panel):

```bash
python -m models.stage1.audit_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --threads 24 --checkpoint outputs/stage1/dmax_030_v2_gs/best_generation.pt --out outputs/stage1/server_audit/B_anchor --partition validation --path-id wfid_1562345062.31879317 --candidates 2 --steps 64 --windows 64 --tangent-eps 0.05 --instantaneous-transport --source-transport
```

Repeat --path-id for each panel member, separate outputs for each
epsilon, checkpoint and cap policy. --limit-paths is mutually
exclusive with explicit IDs. No test option. protocol.json records
selected IDs and partition. Raw records now include predicted RMS/
maximum scale and active caps; old outputs remain valid.
Matched actual initial state overrides, independent perturbation
interventions and direct off-path oracle residual still require
additional diagnostics/postprocessing; native-prior comparisons
are not a matched-state causal test.

## Output and transfer

Return summary.json and protocol.json from all completed jobs first,
plus failure/coverage logs, checkpoint manifest and thread benchmark.
Retain draws.jsonl and contraction.jsonl locally, compressed per
experiment, and transfer detailed raw files for A and selected C/D/E
comparisons as needed. Estimate storage from smoke file sizes before
full dispatch. Do not delete raw data to reduce transfer size.
No new real-data audit or full test execution in this implementation.
