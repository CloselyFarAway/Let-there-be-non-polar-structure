#!/usr/bin/env bash
# Print the campaign manifest (docs/STAGE1_SERVER_CAMPAIGN.md), one audit command per line,
# in priority order: A, coarse C (5/20/40/60/80/100), D, other C, seed43, E projected, E unprojected.
# Checkpoints are read from the before_audit archive. Duplicate checkpoints are NOT deduplicated
# (user decision 2026-12-09: rerun them as a reproducibility check).
#   bash make_manifest.sh 24 > campaign_manifest.txt      (argument = threads per job)
set -euo pipefail
T="${1:?threads}"
P=data/generated/stage1/smidt_full/trajectories.json
S=data/generated/stage1/cohorts/splits.json
CK=outputs/stage1/before_audit
ROOT=outputs/stage1/server_audit
common="--paths $P --split $S --cohort dmax_030 --device cpu --threads $T --candidates 10 --steps 64 --windows 8 --seed 42"
run() { printf 'python -m models.stage1.audit_flow %s\n' "$common $*"; }
best() { [ "$2" = total ] && echo "$CK/dmax_030_v$1_gs/best_total.pt" || echo "$CK/dmax_030_v$1_gs/best_generation.pt"; }
snap() { printf '%s/dmax_030_v%s_gs/generation_checkpoints/epoch_%04d.pt' "$CK" "$1" "$2"; }

for v in 1 2 3; do for k in total generation; do
    run --checkpoint "$(best $v $k)" --out "$ROOT/A_v${v}_$k"; done; done
for e in 5 20 40 60 80 100; do for v in 1 2 3; do
    run --checkpoint "$(snap $v $e)" --out "$ROOT/C_v${v}_e$(printf %04d $e)"; done; done
for v in 1 2 3; do for k in total generation; do
    run --partition train --checkpoint "$(best $v $k)" --out "$ROOT/D_v${v}_$k"; done; done
for e in $(seq 5 5 100); do case $e in 5|20|40|60|80|100) continue ;; esac; for v in 1 2 3; do
    run --checkpoint "$(snap $v $e)" --out "$ROOT/C_v${v}_e$(printf %04d $e)"; done; done
for v in 1 2 3; do for k in total generation; do
    run --seed 43 --checkpoint "$(best $v $k)" --out "$ROOT/seed43_v${v}_$k"; done; done
for v in 1 2 3; do for k in total generation; do
    run --checkpoint "$(best $v $k)" --out "$ROOT/E_projected_v${v}_$k" --numerical-refinement 2 --solver-sweep; done; done
for v in 1 2 3; do for k in total generation; do
    run --checkpoint "$(best $v $k)" --out "$ROOT/E_unprojected_v${v}_$k" --numerical-refinement 2 --solver-sweep --unprojected; done; done
