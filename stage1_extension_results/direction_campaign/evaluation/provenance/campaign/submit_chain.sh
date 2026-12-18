set -euo pipefail
BASE=~/AI_TOMS/gnn_try/stage1_extension
cd $BASE
[ -e runs/gen ] || [ -e runs/gen_smoke ] && { echo "refusing: gen output exists"; exit 3; }
ids=""
for i in 1 14 27 28 42 46 49 52; do j=$(qsub -v IDX=$i,SMOKE=3 gen.pbs); ids="$ids:$j"; done
v=$(qsub -W depend=afterok$ids -v MODE=smoke verify.pbs)
g=$(qsub -W depend=afterok:$v -J 1-54 gen.pbs)
f=$(qsub -W depend=afterok:$g -v MODE=full verify.pbs)
echo "smoke$ids"; echo "verify_smoke $v"; echo "gen $g"; echo "verify_full $f"
echo "smoke$ids verify_smoke $v gen $g verify_full $f $(date -Is)" >> $BASE/submitted_jobs.txt
