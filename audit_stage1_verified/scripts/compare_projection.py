"""E_projected vs E_unprojected: per-draw endpoint differences and Heun-reference cap activity.

Run from the repository root:
    python audit_stage1_verified/scripts/compare_projection.py
Writes audit_stage1_verified/projection_comparison.json
"""
import csv, json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SA = pathlib.Path('outputs/stage1/server_audit')
OUT = pathlib.Path('audit_stage1_verified')


def pair(args):
    sys.path.insert(0, 'audit_stage1_verified/scripts')
    import recompute as R
    P = R.load_paths()
    a, b = args
    res = dict(projected=a, unprojected=b, draws=0, max_endpoint_rmsd_diff=0., max_endpoint_strain_diff=0.,
               projected_draws_with_reference_cap_hits=0, unprojected_draws_with_reference_cap_hits=0,
               projected_numerical_rmsd_max=0., unprojected_numerical_rmsd_max=0.)
    with open(SA / a / 'draws.jsonl') as f, open(SA / b / 'draws.jsonl') as g:
        for la, lb in zip(f, g):
            x, y = json.loads(la), json.loads(lb)
            assert (x['path_id'], x['candidate']) == (y['path_id'], y['candidate'])
            L = P[x['path_id']]['L']
            res['draws'] += 1
            du = (np.array(x['endpoint']['offset_frac']) - np.array(y['endpoint']['offset_frac'])) @ L
            res['max_endpoint_rmsd_diff'] = max(res['max_endpoint_rmsd_diff'], float(np.sqrt((du ** 2).sum(-1).mean())))
            res['max_endpoint_strain_diff'] = max(res['max_endpoint_strain_diff'], float(np.linalg.norm(
                np.array(x['endpoint']['log_strain']) - np.array(y['endpoint']['log_strain']))))
            res['projected_draws_with_reference_cap_hits'] += int(x['numerical'].get('reference_cap_hits', 0) > 0)
            res['unprojected_draws_with_reference_cap_hits'] += int(y['numerical'].get('reference_cap_hits', 0) > 0)
            res['projected_numerical_rmsd_max'] = max(res['projected_numerical_rmsd_max'], x['numerical']['coarse_discrepancy']['internal_rms_angstrom'])
            res['unprojected_numerical_rmsd_max'] = max(res['unprojected_numerical_rmsd_max'], y['numerical']['coarse_discrepancy']['internal_rms_angstrom'])
    return res


if __name__ == '__main__':
    pairs = [(f'E_projected_v{v}_{k}', f'E_unprojected_v{v}_{k}') for v in (1, 2, 3) for k in ('total', 'generation')]
    rows = {r['run']: r for r in csv.DictReader(open(OUT / 'campaign_macro_verified.csv'))}
    with ProcessPoolExecutor(6) as ex:
        results = list(ex.map(pair, pairs))
    for r in results:
        p, u = rows[r['projected']], rows[r['unprojected']]
        r['unpropagated_relative_error_macro'] = dict(projected=float(p['unpropagated_relative_error_recomputed']),
                                                      unprojected=float(u['unpropagated_relative_error_recomputed']))
        r['attribution_closure_macro'] = dict(projected=float(p['attribution_closure_recomputed']),
                                              unprojected=float(u['attribution_closure_recomputed']))
        print(json.dumps(r))
    (OUT / 'projection_comparison.json').write_text(json.dumps(results, indent=1))
