"""Read-only split/distortion summary for the fixed Smidt split.

Counts, per partition and endpoint-dmax band, the paths, unique polar IDs,
unique compositions and split groups. Groups are rebuilt with the same rule as
data_pipeline.distortion_database.fixed_split (composition + known alias IDs),
and the split itself is regenerated to confirm it equals splits.json.
No data, split or checkpoint is modified; no model is loaded or fitted.

Usage (repository root):
  python trajectory_audit_results/scripts/split_distortion_summary.py \
    --paths data/generated/stage1/smidt_full/trajectories.json \
    --split data/generated/stage1/cohorts/splits.json \
    --manifest data/raw/manifest.json \
    --audit trajectory_audit_results/target_consistency.json \
    --out trajectory_audit_results
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_pipeline.audit_source_overlap import alias_index, aliases, canonical_formula  # noqa: E402
from data_pipeline.distortion_database import fixed_split, metrics  # noqa: E402
from data_pipeline.trajectory_audit import distortion_band  # noqa: E402

ROLES = ('train', 'validation', 'test')
BANDS = ('low', 'medium', 'high')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def groups_like_fixed_split(rows, manifest):
    """Same union-find as fixed_split; returns group index per row."""
    lookup, _ = alias_index(manifest)
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, r in enumerate(rows):
        keys = [('formula', canonical_formula(r['formula']))]
        keys += [('id', v) for v in aliases(r['mpid'], lookup)]
        for key in keys:
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i
    roots = sorted({root(i) for i in range(len(rows))})
    index = {r: k for k, r in enumerate(roots)}
    return [index[root(i)] for i in range(len(rows))]


def quantiles(values):
    v = np.asarray(values, dtype=float)
    if not len(v):
        return None
    q = np.quantile(v, [0, .25, .5, .75, 1])
    return dict(n=len(v), min=q[0], q25=q[1], median=q[2], q75=q[3], max=q[4], mean=float(v.mean()))


def count_block(items):
    return dict(paths=len(items),
                polar_ids=len({r['mpid'] for r in items}),
                compositions=len({r['composition'] for r in items}),
                split_groups=len({r['group'] for r in items}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('paths', 'split', 'manifest', 'audit', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()

    split = json.loads(a.split.read_text(encoding='utf-8'))
    prov = split['provenance']
    hashes = dict(paths=sha(a.paths), split=sha(a.split), manifest=sha(a.manifest))
    checks = dict(paths_sha256_matches_split=hashes['paths'] == prov['paths_sha256'],
                  manifest_sha256_matches_split=hashes['manifest'] == prov['manifest_sha256'])

    data = json.loads(a.paths.read_text(encoding='utf-8'))
    raw = data['trajectories']
    manifest = json.loads(a.manifest.read_text(encoding='utf-8'))
    rows = [metrics(r) for r in raw]

    # 1. fixed_split regenerates splits.json exactly
    regen = fixed_split(rows, manifest, prov['seed'])
    checks['fixed_split_regenerates_split'] = all(regen[k] == split[k] for k in ROLES)

    role = {pid: k for k in ROLES for pid in split[k]}
    model_b_train = set(split['cohorts']['dmax_030']['train'])
    group = groups_like_fixed_split(rows, manifest)

    # 2. endpoint dmax agrees with trajectory_audit output (independent code paths)
    audit = {r['path_id']: r for r in json.loads(a.audit.read_text(encoding='utf-8'))['paths']}
    dmax_diff = max(abs(audit[r['path_id']]['endpoint_dmax'] - r['endpoint_dmax']) for r in rows)
    checks['endpoint_dmax_max_abs_diff_vs_audit'] = dmax_diff
    checks['audit_partition_matches_split'] = all(audit[r['path_id']]['partition'] == role[r['path_id']] for r in rows)
    checks['mpid_equals_source_polar_id'] = all(r['mpid'] == r.get('source_polar_id') for r in raw)

    table = []
    for r, g in zip(rows, group):
        table.append(dict(path_id=r['path_id'], partition=role[r['path_id']],
                          model_b_train=r['path_id'] in model_b_train,
                          band=distortion_band(r['endpoint_dmax']), endpoint_dmax=r['endpoint_dmax'],
                          endpoint_rms=r['endpoint_rms'], mpid=r['mpid'], formula=r['formula'],
                          composition='|'.join(f'{e}:{x:g}' for e, x in canonical_formula(r['formula'])),
                          group=g))

    # 3. no split group crosses partitions
    roles_per_group = defaultdict(set)
    for t in table:
        roles_per_group[t['group']].add(t['partition'])
    checks['groups_crossing_partitions'] = sum(len(v) > 1 for v in roles_per_group.values())

    # group stratum used by fixed_split = band of the group's minimum endpoint dmax
    gmin = defaultdict(lambda: float('inf'))
    for t in table:
        gmin[t['group']] = min(gmin[t['group']], t['endpoint_dmax'])
    for t in table:
        t['group_min_band'] = distortion_band(gmin[t['group']])

    sets = {k: [t for t in table if t['partition'] == k] for k in ROLES}
    sets['model_b_train(dmax_030)'] = [t for t in table if t['model_b_train']]
    summary = {}
    for name, items in sets.items():
        summary[name] = dict(total=count_block(items),
                             by_band={b: count_block([t for t in items if t['band'] == b]) for b in BANDS},
                             endpoint_dmax=quantiles([t['endpoint_dmax'] for t in items]),
                             endpoint_dmax_by_band={b: quantiles([t['endpoint_dmax'] for t in items if t['band'] == b]) for b in BANDS})
    strata = {k: {b: dict(paths=sum(t['group_min_band'] == b for t in sets[k]),
                          groups=len({t['group'] for t in sets[k] if t['group_min_band'] == b}))
                  for b in BANDS} for k in ROLES}
    multi = defaultdict(list)
    for t in table:
        multi[t['mpid']].append(t['path_id'])
    group_sizes = defaultdict(int)
    for t in table:
        group_sizes[t['group']] += 1

    out = dict(inputs=dict(hashes, split_seed=prov['seed'], split_policy=prov['split_policy'],
                           band_definition='endpoint dmax (centered internal, polar-cell Cartesian): low <0.1, medium 0.1-<0.3, high >=0.3 A'),
               checks=checks, counts=summary, fixed_split_strata_by_group_min_dmax=strata,
               polar_ids_with_multiple_paths={k: v for k, v in sorted(multi.items()) if len(v) > 1},
               split_group_size_histogram=dict(sorted({s: sum(1 for v in group_sizes.values() if v == s)
                                                      for s in set(group_sizes.values())}.items())),
               n_paths=len(table), n_split_groups=len(group_sizes))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'split_distortion_summary.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    fields = list(table[0])
    with (a.out / 'path_table.csv').open('w', newline='\n', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(table, key=lambda t: (t['partition'], t['endpoint_dmax'])))
    print(json.dumps(dict(checks=checks, n_split_groups=len(group_sizes)), indent=2))
    for name, s in summary.items():
        print(name, 'total', s['total'])
        for b in BANDS:
            print('   ', b, s['by_band'][b])
    print('fixed_split strata (group min dmax):', json.dumps(strata))


if __name__ == '__main__':
    main()
