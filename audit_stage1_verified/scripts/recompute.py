"""Independent recomputation of the Stage 1 server-campaign metrics from raw draws.

Read-only on all inputs. Does not import the repository's model/metric code: the
reference geometry (centered endpoint offsets, polar lattice, target log-strain) is
rebuilt with numpy from trajectories.json, and every per-draw metric is recomputed
from the raw states/velocities stored in draws.jsonl.

Levels kept separate in the outputs:
  stored      value written by audit_flow.py (draw record or summary.json)
  recomputed  value computed here from raw arrays (states, velocities, trajectories)
Aggregation is re-done here: draw -> path mean over finite draws -> macro mean over paths.

Usage (repository root):
    python audit_stage1_verified/scripts/recompute.py [--workers 8]
Outputs in audit_stage1_verified/:
    draw_level_metrics.csv, material_level_metrics.csv, campaign_macro_verified.csv,
    recompute_checks.json
"""
import argparse, csv, json, math, pathlib, sys
from multiprocessing import Pool
import numpy as np

REPO = pathlib.Path.cwd()
SA = REPO / 'outputs/stage1/server_audit'
OUT = REPO / 'audit_stage1_verified'
TRAJ = REPO / 'data/generated/stage1/smidt_full/trajectories.json'
FLOOR = 1e-8          # velocity_diagnostics.vector_metrics floor
REF_FLOOR = .01       # generation_selection.eligible_direction reference floor

_paths = None


def load_paths():
    """Rebuild flow.Trajectory quantities with numpy (float32 inputs as in load_paths)."""
    data = json.loads(TRAJ.read_text(encoding='utf-8'))
    out = {}
    for r in data['trajectories']:
        frac = np.asarray(r['frac'], dtype=np.float32)
        lat = np.asarray(r['lattice'], dtype=np.float32)
        off = frac - frac[0]
        off = off - off.mean(axis=1, keepdims=True)
        L0 = lat[0].astype(np.float64)
        c = np.linalg.cholesky(L0 @ L0.T)
        x = np.linalg.solve(c, lat[-1].astype(np.float64))
        w, V = np.linalg.eigh(x @ x.T)
        strain_end = (V * (0.5 * np.log(w))) @ V.T
        out[r['path_id']] = dict(L=L0, off_end=off[-1].astype(np.float64), strain_end=strain_end,
                                 n=len(r['z']), formula=r['formula'], mpid=r['mpid'])
    return out


def init():
    global _paths
    _paths = load_paths()


def raw(du, de, L):
    d = np.asarray(du, dtype=np.float64) @ L
    return math.sqrt((d ** 2).sum(-1).mean()), float(np.linalg.norm(np.asarray(de, dtype=np.float64)))


def joint(state, L):
    u = np.asarray(state['offset_frac'], dtype=np.float64)
    e = np.asarray(state['log_strain'], dtype=np.float64)
    return np.concatenate([(u @ L).ravel() / math.sqrt(len(u)), e.ravel()])


def vec(v, u):
    qn = float(np.linalg.norm(u)); pn = float(np.linalg.norm(v))
    if qn < FLOOR:
        return None
    n = u / qn; a = float(v @ n)
    return dict(cos=max(-1., min(1., a / pn)) if pn >= FLOOR else None,
                lon2=(a - qn) ** 2, tra2=float(((v - a * n) ** 2).sum()), proj=a / qn, speed=pn / qn)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def maxdiff(a, b):
    if a is None or b is None:
        return None if a is None and b is None else math.inf
    return abs(a - b)


def process(run_dir):
    run_dir = pathlib.Path(run_dir)
    prot = json.loads((run_dir / 'protocol.json').read_text())
    summ = json.loads((run_dir / 'summary.json').read_text())
    opt = prot['options']
    name = str(run_dir.relative_to(SA)).replace('\\', '/')
    draws, checks = [], dict(max_abs_diff={})
    def note(key, d):
        if d is not None:
            checks['max_abs_diff'][key] = max(checks['max_abs_diff'].get(key, 0.), d)
    errors = []
    with open(run_dir / 'draws.jsonl', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            P = _paths[r['path_id']]; L = P['L']
            row = dict(run=name, path_id=r['path_id'], mpid=r['mpid'], formula=r['formula'],
                       candidate=r['candidate'], seed=r['seed'], generated=r['generated'], finite=r['finite'],
                       error=r.get('error'))
            if r.get('error'):
                errors.append(r['error'])
            if r['generated']:
                end = r['endpoint']
                eu = np.asarray(end['offset_frac'], dtype=np.float64)
                cr, cs = raw(eu - P['off_end'], np.asarray(end['log_strain']) - P['strain_end'], L)
                p = eu @ L; q = P['off_end'] @ L
                qn, pn = float(np.linalg.norm(q)), float(np.linalg.norm(p))
                eligible = math.sqrt((q ** 2).sum(-1).mean()) >= REF_FLOOR
                gcos = (max(-1., min(1., float((p * q).sum()) / (pn * qn)))
                        if eligible and pn / math.sqrt(P['n']) >= 1e-8 else None)
                row.update(clean_rmsd_recomputed=cr, clean_strain_recomputed=cs,
                           pred_disp_rms=pn / math.sqrt(P['n']), ref_disp_rms=qn / math.sqrt(P['n']),
                           amplitude_ratio=pn / qn if qn > 0 else None,
                           signed_projection_ratio=float((p * q).sum()) / qn ** 2 if qn > 0 else None,
                           direction_eligible=eligible, generated_direction_cosine=gcos,
                           cap_hits=r.get('cap_hits'), strain_cap_hits=r.get('strain_cap_hits'),
                           initial_cap_hit=r.get('initial_cap_hit'))
            if r['finite']:
                st = r['clean_error']['endpoint']
                row.update(clean_rmsd_stored=st['internal_rms_angstrom'], clean_strain_stored=st['strain_frobenius'])
                note('clean_rmsd draw', abs(row['clean_rmsd_recomputed'] - row['clean_rmsd_stored']))
                note('clean_strain draw', abs(row['clean_strain_recomputed'] - row['clean_strain_stored']))
                S, R = r['states'], r['reference_states']
                ce, _ = raw(np.asarray(S[-1]['offset_frac']) - np.asarray(R[-1]['offset_frac']),
                            np.zeros(1), L)
                row['conditional_rmsd_recomputed'] = ce
                row['conditional_rmsd_stored'] = r['conditional_error']['endpoint']['internal_rms_angstrom']
                note('conditional_rmsd draw', abs(ce - row['conditional_rmsd_stored']))
                # path_mse: trapezoid of squared internal RMS error, states vs reference states
                e2 = [raw(np.asarray(a['offset_frac']) - np.asarray(b['offset_frac']), np.zeros(1), L)[0] ** 2
                      for a, b in zip(S, R)]
                pm = sum((a + b) / 2 for a, b in zip(e2, e2[1:])) / (len(e2) - 1)
                row['path_mse_recomputed'] = pm; row['path_mse_stored'] = r['conditional_error']['internal_mse_integral']
                note('path_mse draw', abs(pm - row['path_mse_stored']))
                # teacher-forced joint velocity metrics at every grid time
                tm = [vec(joint(v, L), joint(u, L)) for v, u in zip(r['teacher_velocities'], r['target_velocities'])]
                om = [vec(joint(v, L), joint(u, L)) for v, u in zip(r['on_policy_velocities'], r['target_velocities'])]
                for j, (x, td) in enumerate(zip(tm, r['time_diagnostics'])):
                    sj = td['teacher']['joint']
                    if x is None:
                        if sj['cosine'] is not None:
                            note('teacher cosine undefined mismatch', math.inf)
                        continue
                    note('teacher cosine step', maxdiff(x['cos'], sj['cosine']))
                    note('teacher longitudinal2 step', maxdiff(x['lon2'], sj['longitudinal2']))
                    note('teacher transverse2 step', maxdiff(x['tra2'], sj['transverse2']))
                row['conditional_cosine_recomputed'] = mean([x['cos'] for x in tm if x])
                row['longitudinal2_recomputed'] = mean([x['lon2'] for x in tm if x])
                row['transverse2_recomputed'] = mean([x['tra2'] for x in tm if x])
                row['teacher_projection_ratio_t0'] = tm[0]['proj'] if tm[0] else None
                row['teacher_speed_ratio_mean'] = mean([x['speed'] for x in tm if x])
                row['on_policy_cosine_recomputed'] = mean([x['cos'] for x in om if x])
                row['teacher_undefined_steps'] = sum(x is None for x in tm)
                row['conditional_cosine_stored'] = mean([t['teacher']['joint']['cosine'] for t in r['time_diagnostics']])
                note('conditional_cosine draw', maxdiff(row['conditional_cosine_recomputed'], row['conditional_cosine_stored']))
                a = r['structural_attribution']
                row['attribution_closure_stored'] = a['closure']
                row['unpropagated_relative_error_stored'] = a['unpropagated_comparison']['relative_error']
                num = r.get('numerical')
                if num is not None:
                    row['numerical_converged'] = num.get('converged')
                    if 'reference_endpoint' in num:
                        ref = num['reference_endpoint']
                        nr, ns = raw(np.asarray(end['offset_frac']) - np.asarray(ref['offset_frac']),
                                     np.asarray(end['log_strain']) - np.asarray(ref['log_strain']), L)
                        row.update(numerical_rmsd_recomputed=nr, numerical_strain_recomputed=ns,
                                   numerical_rmsd_stored=num['coarse_discrepancy']['internal_rms_angstrom'],
                                   refinement_gap_rmsd=num['refinement_gap']['internal_rms_angstrom'],
                                   refinement_gap_strain=num['refinement_gap']['strain_frobenius'],
                                   reference_cap_hits=num.get('reference_cap_hits'))
                        note('numerical_rmsd draw', abs(nr - row['numerical_rmsd_stored']))
                    else:
                        row['numerical_error'] = num.get('error')
                sw = r.get('solver_sweep')
                if sw:
                    for s in sw:
                        if s['finite']:
                            row[f"sweep_{s['solver']}{s['steps']}_clean_rmsd"] = s['clean_error']['internal_rms_angstrom']
                            if 'reference_difference' in s:
                                row[f"sweep_{s['solver']}{s['steps']}_ref_rmsd"] = s['reference_difference']['internal_rms_angstrom']
                        else:
                            row[f"sweep_{s['solver']}{s['steps']}_error"] = s.get('error')
            draws.append(row)
    # aggregation: path mean over finite draws, macro mean over paths (audit_flow convention)
    keys = [('clean_rmsd', 'clean_rmsd_recomputed'), ('clean_strain', 'clean_strain_recomputed'),
            ('conditional_rmsd', 'conditional_rmsd_recomputed'), ('path_mse', 'path_mse_recomputed'),
            ('conditional_cosine', 'conditional_cosine_recomputed'), ('longitudinal2', 'longitudinal2_recomputed'),
            ('transverse2', 'transverse2_recomputed'), ('numerical_rmsd', 'numerical_rmsd_recomputed'),
            ('attribution_closure', 'attribution_closure_stored'),
            ('unpropagated_relative_error', 'unpropagated_relative_error_stored')]
    by_path = {}
    for d in draws:
        by_path.setdefault(d['path_id'], []).append(d)
    paths = []
    for pid, rows in by_path.items():
        ok = [d for d in rows if d['finite']]
        P = _paths[pid]
        elig = rows[0].get('direction_eligible')
        sel = [(-1. if (not d['generated'] or d.get('generated_direction_cosine') is None) else d['generated_direction_cosine'])
               for d in rows] if elig else None
        prow = dict(run=name, path_id=pid, mpid=P['mpid'], formula=P['formula'], atoms=P['n'],
                    attempts=len(rows), generated=sum(d['generated'] for d in rows), finite=len(ok),
                    ref_disp_rms=rows[0].get('ref_disp_rms'), direction_eligible=elig,
                    direction_score=sum(sel) / len(sel) if sel else None,
                    mean_amplitude_ratio=mean([d.get('amplitude_ratio') for d in ok]),
                    mean_signed_projection_ratio=mean([d.get('signed_projection_ratio') for d in ok]),
                    mean_generated_direction_cosine=mean([d.get('generated_direction_cosine') for d in ok]),
                    teacher_projection_ratio_t0=mean([d.get('teacher_projection_ratio_t0') for d in ok]),
                    teacher_speed_ratio=mean([d.get('teacher_speed_ratio_mean') for d in ok]),
                    on_policy_cosine=mean([d.get('on_policy_cosine_recomputed') for d in ok]),
                    cap_hit_draws=sum(bool(d.get('cap_hits')) for d in rows),
                    numerical_converged=sum(d.get('numerical_converged') is True for d in ok))
        for k, src in keys:
            prow[k] = mean([d.get(src) for d in ok])
        paths.append(prow)
    macro = {k: mean([p[k] for p in paths]) for k, _ in keys}
    macro['direction_score'] = mean([p['direction_score'] for p in paths])
    for k in ('mean_amplitude_ratio', 'mean_signed_projection_ratio', 'mean_generated_direction_cosine',
              'teacher_projection_ratio_t0', 'teacher_speed_ratio', 'on_policy_cosine'):
        macro[k] = mean([p[k] for p in paths])
    stored = summ['macro']
    comp = {k: dict(stored=stored.get(k), recomputed=macro[k], abs_diff=maxdiff(macro[k], stored.get(k)))
            for k, _ in keys if k in stored or macro[k] is not None}
    # summary path-level means vs recomputed
    sp = {p['path_id']: p for p in summ['paths']}
    for p in paths:
        for k, _ in keys:
            if k in sp[p['path_id']]['mean']:
                note(f'{k} path mean', maxdiff(p[k], sp[p['path_id']]['mean'][k]))
    # contraction macro from summary (joint mean pair distance first/last grid time)
    cont = [p['contraction'] for p in summ['paths']]
    first = mean([c[0]['joint']['mean_distance'] for c in cont]); last = mean([c[-1]['joint']['mean_distance'] for c in cont])
    increase = sum(c[-1]['joint']['mean_distance'] > c[0]['joint']['mean_distance'] for c in cont)
    mt = summ['macro_time']
    lon, tra = macro['longitudinal2'], macro['transverse2']
    run = dict(run=name, checkpoint=opt['checkpoint'], epoch=prot['epoch'], partition=prot['partition'],
               seed=opt['seed'], unprojected=opt['unprojected'], numerical_refinement=opt['numerical_refinement'],
               solver_sweep=opt['solver_sweep'], threads=opt['threads'], candidates=opt['candidates'],
               steps=opt['steps'], windows=opt['windows'], paths=len(paths),
               attempts=summ['attempts'], generated=summ['generated'], finite=summ['finite'],
               recount_attempts=len(draws), recount_generated=sum(d['generated'] for d in draws),
               recount_finite=sum(d['finite'] for d in draws), draw_errors=len(errors),
               numerical_attempts=summ['numerical_attempts'], numerical_converged=summ['numerical_converged'],
               pair_distance_t0=first, pair_distance_tend=last, paths_pair_distance_increase=increase,
               teacher_joint_projection_ratio_t0_macro_time=mt[0]['teacher']['joint']['projection_ratio'],
               longitudinal_share=lon / (lon + tra) if lon is not None and tra is not None else None,
               **{f'{k}_stored': v['stored'] for k, v in comp.items()},
               **{f'{k}_recomputed': v['recomputed'] for k, v in comp.items()},
               **{f'{k}_absdiff': v['abs_diff'] for k, v in comp.items()},
               **{f'{k}_recomputed': macro[k] for k in macro if k not in comp})
    checks['errors'] = sorted(set(errors))
    return run, paths, draws, checks


def runs():
    dirs = [d for d in sorted(SA.iterdir()) if (d / 'summary.json').exists()]
    for sub in ('thread_bench', 'thread_bench_path'):
        dirs += sorted(x for x in (SA / sub).glob('t??') if (x / 'summary.json').exists())
    return dirs


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    dirs = runs()
    print('runs', len(dirs), flush=True)
    allrun, allpath, alldraw, allcheck = [], [], [], {}
    with Pool(a.workers, initializer=init) as pool:
        for run, paths, draws, checks in pool.imap(process, [str(d) for d in dirs]):
            allrun.append(run); allpath += paths; alldraw += draws
            allcheck[run['run']] = checks
            print('done', run['run'], run['finite'], flush=True)

    write_csv(OUT / 'campaign_macro_verified.csv', allrun)
    write_csv(OUT / 'material_level_metrics.csv', allpath)
    write_csv(OUT / 'draw_level_metrics.csv', alldraw)
    (OUT / 'recompute_checks.json').write_text(json.dumps(allcheck, indent=1, default=str))
    print('written')
