#!/bin/bash
# Stage 1 Final Validation campaign: deploy a code snapshot (git archive of one
# commit) next to the repository, without touching the repository's code,
# data, checkpoints or outputs. Data is read through a symlink.
# Usage: cd ~/AI_TOMS/gnn_try/stage1_final && bash setup_final.sh stage1_final_<commit>.tar.gz
set -euo pipefail
TAR=$(readlink -f "${1:?tar path}")
BASE=$(cd "$(dirname "$0")" && pwd)
REPO=~/AI_TOMS/gnn_try/Let-there-be-non-polar-structure
source ~/venvs/ltb/bin/activate
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
[ -e "$BASE/code" ] && { echo "refusing: $BASE/code exists"; exit 3; }
echo "tar sha256:"; sha256sum "$TAR"
mkdir -p "$BASE/code" "$BASE/runs/integrity"
tar -xzf "$TAR" -C "$BASE/code"
# the snapshot already has data/raw and data/bcs_reconstructed (tracked in git);
# only the untracked data/generated comes from the repository on this server
[ -e "$BASE/code/data/generated" ] && { echo "refusing: snapshot already has data/generated"; exit 6; }
ln -s "$REPO/data/generated" "$BASE/code/data/generated"
cd "$BASE/code"
cat COMMIT; echo
INT=$BASE/runs/integrity
# 1. environment and input hashes
python - > "$INT/environment.json" <<'EOF'
import json, platform, sys, torch, numpy, scipy, spglib
from importlib.metadata import version
print(json.dumps(dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
    numpy=numpy.__version__, scipy=scipy.__version__, pymatgen=version('pymatgen'), spglib=spglib.__version__,
    threads=torch.get_num_threads()), indent=2))
EOF
sha256sum data/generated/stage1/smidt_full/trajectories.json data/generated/stage1/cohorts/splits.json \
  data/raw/manifest.json trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json \
  trajectory_audit_results/path_table.csv > "$INT/input_sha256.txt"
sha256sum $REPO/outputs/stage1/before_audit/dmax_030_v1_gs/best.pt \
  $REPO/outputs/stage1/before_audit/dmax_030_v1_gs/best_generation.pt \
  $REPO/outputs/stage1/trajectory_update/dmax_030_v1_gs_{u9,s9}/best.pt \
  $REPO/outputs/stage1/trajectory_update/dmax_030_v1_gs_{u9,s9}/best_generation.pt > "$INT/job_a_checkpoint_sha256.txt"
find models data_pipeline tests -name '*.py' | sort | xargs sha256sum > "$INT/source_sha256.txt"
cat "$INT/input_sha256.txt" "$INT/job_a_checkpoint_sha256.txt"
# 2. unit tests (all existing + campaign)
python -m unittest discover -s tests > "$INT/unit_tests.log" 2>&1 && echo "unit tests: OK" || { tail -n 30 "$INT/unit_tests.log"; exit 4; }
tail -n 3 "$INT/unit_tests.log"
# 3. independent fold membership verification on the server copy of the data
python -m models.stage1.grouped_folds --out "$INT/fold_verification.json" > /dev/null && echo "fold verification: passed" \
  || { echo "fold verification FAILED"; exit 5; }
echo "setup complete"
