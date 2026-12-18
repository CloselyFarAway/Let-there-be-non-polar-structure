"""Cross-check audit endpoints against the training-time generation-aware selection log.

train_flow.py evaluated every 5th epoch with generation_selection.evaluate_generation
(sample(): Euler64, cap 5, strain .30, draw_seed(42, path_id, k)). audit_flow.py uses the
same draw_seed and the same flow_step map, through a different code path (integrate()).
If both are deterministic, C_v{v}_e{epoch} must reproduce the logged per-candidate RMSD
and direction cosine of that epoch, and A_v{v}_generation the selected epoch.

Also checks that the local checkpoint copies equal the delta checkpoints by SHA-256.
Run from the repository root after recompute.py:
    python audit_stage1_verified/scripts/crosscheck_generation_history.py
Writes audit_stage1_verified/generation_history_crosscheck.json
"""
import csv, hashlib, json, math, pathlib

REPO = pathlib.Path.cwd()
OUT = REPO / 'audit_stage1_verified'
LOCAL = REPO / 'outputs/stage1/before audit'

draws = {}
with open(OUT / 'draw_level_metrics.csv', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        draws[(r['run'], r['path_id'], int(r['candidate']))] = r

def fl(x):
    return None if x in ('', None) else float(x)

result = {}
for v in (1, 2, 3):
    hist = [json.loads(l) for l in open(LOCAL / f'dmax_030_v{v}_gs/dmax_030_v{v}_generation_history.jsonl', encoding='utf-8')]
    sel = json.loads((LOCAL / f'dmax_030_v{v}_gs/dmax_030_v{v}_generation_selection.json').read_text())
    per_epoch = {}
    for rec in hist:
        e = rec['epoch']
        run = f'C_v{v}_e{e:04d}'
        rm, cs, n, missing = 0., 0., 0, 0
        for p in rec['paths']:
            for d in p['draws']:
                a = draws.get((run, p['path_id'], d['candidate']))
                if a is None:
                    missing += 1; continue
                n += 1
                if d['rmsd'] is not None:
                    rm = max(rm, abs(d['rmsd'] - fl(a['clean_rmsd_recomputed'])))
                gc = fl(a['generated_direction_cosine'])
                if d['cosine'] is None or gc is None:
                    if (d['cosine'] is None) != (gc is None):
                        cs = math.inf
                else:
                    cs = max(cs, abs(d['cosine'] - gc))
        per_epoch[e] = dict(draws_compared=n, draws_missing=missing, max_abs_rmsd_diff=rm,
                            max_abs_direction_cosine_diff=cs, logged_direction_score=rec['summary']['direction_score'],
                            logged_mean_rmsd=rec['summary']['mean_rmsd'], feasible=rec['feasible'])
    result[f'v{v}'] = dict(selected_epoch=sel['selected_epoch'], unconstrained_epoch=sel['unconstrained_epoch'],
                           status=sel['status'], baseline=sel['baseline'], epochs=per_epoch)

# local vs delta checkpoint bytes
server = {}
for line in (OUT / 'server_checksums/ckpt_sha256.txt').read_text().splitlines():
    h, p = line.split(None, 1); server[p.strip()] = h
ck = dict(match=0, mismatch=[], missing_local=[])
for p, h in server.items():
    local = LOCAL / pathlib.Path(p).relative_to('outputs/stage1/before_audit')
    if not local.exists():
        ck['missing_local'].append(p); continue
    if hashlib.sha256(local.read_bytes()).hexdigest() == h:
        ck['match'] += 1
    else:
        ck['mismatch'].append(p)
result['local_checkpoints_vs_delta'] = ck
(OUT / 'generation_history_crosscheck.json').write_text(json.dumps(result, indent=1))
for v in (1, 2, 3):
    r = result[f'v{v}']
    print(f'v{v} selected', r['selected_epoch'], 'max rmsd diff', max(x['max_abs_rmsd_diff'] for x in r['epochs'].values()),
          'max cos diff', max(x['max_abs_direction_cosine_diff'] for x in r['epochs'].values()),
          'missing', sum(x['draws_missing'] for x in r['epochs'].values()))
print('checkpoints', ck['match'], 'match;', len(ck['mismatch']), 'mismatch;', len(ck['missing_local']), 'missing')
