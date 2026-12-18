set -euo pipefail
B=~/AI_TOMS/gnn_try/stage1_extension
T=$(mktemp -d)
mkdir -p $T/x
cd $B
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"
  echo "uname: $(uname -srm)"
  source ~/venvs/ltb/bin/activate
  echo "python: $(python -V 2>&1)"
  python -c "import torch,numpy;print('torch',torch.__version__,'numpy',numpy.__version__)"
  echo "--- pip freeze"; pip freeze 2>/dev/null
} > $T/x/environment.txt
qstat -x -f -t '1611[]' > $T/x/qstat_1611.txt 2>&1 || true
source ~/venvs/ltb/bin/activate
python - "$T/x" <<'EOF'
import hashlib, json, sys
from pathlib import Path
import torch
out = Path(sys.argv[1]); home = Path.home()
B = home/'AI_TOMS/gnn_try/stage1_extension'; old = home/'AI_TOMS/gnn_try/stage1_final/runs/job_b/train'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()
files = {}
for p in sorted((B/'runs/fits').glob('*/*')) + sorted((B/'runs/fits/logs').glob('*')):
    files[str(p.relative_to(B))] = dict(sha256=sha(p), bytes=p.stat().st_size)
for p in [B/'fit.pbs', B/'check_campaign.py', B/'code_42693861.tar.gz', B/'code/COMMIT', *sorted((B/'inputs').glob('*')),
          B/'code/data/generated/stage1/smidt_full/trajectories.json',
          B/'code/trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json',
          B/'code/trajectory_audit_results/path_table.csv',
          home/'AI_TOMS/gnn_try/stage1_final/inputs/manifest_windows_crlf.json']:
    files[str(p.relative_to(B)) if B in p.parents else str(p.relative_to(home))] = dict(sha256=sha(p), bytes=p.stat().st_size)
cmp = {}
for f in ('fold_1', 'fold_2', 'fold_3'):
    a = torch.load(B/f'runs/fits/C2_{f}_s42/last.pt', weights_only=True)
    b = torch.load(old/f'{f}_D/last.pt', weights_only=True)
    ma, mb = a['model'], b['model']
    cmp[f] = dict(new_sha256=sha(B/f'runs/fits/C2_{f}_s42/last.pt'), modelD_sha256=sha(old/f'{f}_D/last.pt'),
                  top_level_keys_new=sorted(a), top_level_keys_modelD=sorted(b),
                  model_state_tensor_equal=ma.keys() == mb.keys() and all(torch.equal(ma[k], mb[k]) for k in mb),
                  n_tensors=len(mb))
    for k in ('optimizer',):
        if k in a and k in b:
            try:
                sa, sb = a[k]['state'], b[k]['state']
                cmp[f]['optimizer_state_equal'] = sa.keys() == sb.keys() and all(
                    all(torch.equal(sa[i][j], sb[i][j]) if torch.is_tensor(sa[i][j]) else sa[i][j] == sb[i][j] for j in sb[i]) for i in sb)
            except Exception as e:
                cmp[f]['optimizer_state_equal'] = repr(e)
    for n in ('run_config.json', 'training_summary.json', 'history.csv'):
        pa, pb = B/f'runs/fits/C2_{f}_s42'/n, old/f'{f}_D'/n
        cmp[f][n] = dict(new=sha(pa), modelD=sha(pb) if pb.exists() else None)
(out/'remote_hashes.json').write_text(json.dumps(dict(files=files, c2_s42_vs_final_model_D=cmp), indent=1))
EOF
mkdir -p $T/x/modelD
for f in fold_1 fold_2 fold_3; do
  mkdir -p $T/x/modelD/$f
  for n in run_config.json training_summary.json history.csv; do
    [ -e ~/AI_TOMS/gnn_try/stage1_final/runs/job_b/train/${f}_D/$n ] && cp ~/AI_TOMS/gnn_try/stage1_final/runs/job_b/train/${f}_D/$n $T/x/modelD/$f/
  done
done
cp fit.pbs check_campaign.py $T/x/
tar -C $B --exclude='*.pt' -czf $T/x/fits_compact.tar.gz runs/fits
tar -C $T -czf - x
rm -rf $T
