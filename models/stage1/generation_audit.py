"""Generation + crystallographic audit for one frozen checkpoint and population.

Job A (`--population development`): a noise-campaign checkpoint on all 178
development paths (fixed-split train + validation, never test), N0-N4.
Job B (`--population fold`): a fixed-budget fold checkpoint on either its own
training paths (`--role in_sample`) or its outer fold (`--role held_out`).

Generation reuses noise_study.study_path exactly (same Gaussian draw per
(seed, path, candidate) across conditions, Euler, cap floor fixed at the
training floor, strain limit). N0 is generated once per path.

Outputs (one directory per run):
  protocol.json      settings, hashes, library versions, population, leakage checks
  draws.csv          one row per draw: endpoint metrics, draw skill, geometry, symmetry
  references.csv     input and reference symmetry per tolerance, per path
  uniqueness.csv     per path and condition: validity counts and unique candidates
  states/<path>.npz  generated states (and optional history); target_* = reference only
  reproduction.json  regenerated vs earlier draws (if --previous-draws)
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from . import crystal_validity as cv
from .audit_flow import digest
from .flow import PolarFlow, center
from .grouped_folds import fold_cohort
from .noise_study import (CONDITIONS, METRICS, REFERENCE_FLOOR, development_paths, read_path_table,
                          study_path, write_csv)
from .train_flow import load_paths

DRAW_KEYS = ('condition', 'noise_scale', 'noise_floor', 'candidate', 'seed', 'finite',
             'initial_centered_rms', 'initial_cap_hit', 'cap_hits', 'strain_cap_hits') + METRICS + ('error',)
COMPARE = ('rmsd', 'strain_error', 'cosine', 'projection', 'transverse', 'initial_centered_rms')


def versions():
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                pymatgen=version('pymatgen'), spglib=version('spglib'), platform=platform.platform())


def population(a, ck, paths):
    """[(role, record, Trajectory)] plus leakage report; test never included."""
    prov = ck.get('provenance', {})
    if prov.get('paths_sha256') != digest(a.paths):
        raise SystemExit('checkpoint and trajectory file do not match')
    if a.population == 'development':
        if prov.get('split_sha256') != digest(a.split) or prov.get('cohort') != a.cohort:
            raise SystemExit('checkpoint and fixed split/cohort do not match')
        rows = development_paths(paths, a.split, a.cohort, a.paths)
        hist = set(json.loads(a.split.read_text(encoding='utf-8'))['test'])
        sel = [(x['partition'], x['meta'], x['path']) for x in rows]
        leak = dict(historical_test_in_population=sum(m['path_id'] in hist for _, m, _ in sel))
        return sel, leak, None
    if (prov.get('mode') != 'fixed_budget' or prov.get('fold') != a.fold or prov.get('fold_model') != a.fold_model
            or prov.get('fold_manifest_sha256') != digest(a.fold_manifest)):
        raise SystemExit('checkpoint is not the fixed-budget model for this fold/model/manifest')
    train, outer = fold_cohort(a.fold_manifest, a.fold, a.fold_model, paths, a.paths)
    fm = json.loads(a.fold_manifest.read_text(encoding='utf-8'))
    hist = set(fm['historical_test'])
    chosen = train if a.role == 'in_sample' else outer
    train_ids = [r['path_id'] for r, _ in train]
    outer_ids = {r['path_id'] for r, _ in outer}
    sel = [(a.role, r, t) for r, t in chosen]
    leak = dict(cfm_training_paths=train_ids, outer_paths=sorted(outer_ids),
                population_equals_training=a.role == 'in_sample' and [m['path_id'] for _, m, _ in sel] == train_ids,
                population_equals_outer=a.role == 'held_out' and {m['path_id'] for _, m, _ in sel} == outer_ids,
                training_outer_overlap=len(set(train_ids) & outer_ids),
                historical_test_in_population=sum(m['path_id'] in hist for _, m, _ in sel))
    return sel, leak, fm


def path_arrays(meta, path, study, steps, keep_history):
    """Compressed per-path state arrays; NaN where a draw failed."""
    n = len(meta['z'])
    d = len(study['draws'])

    def stack(key, shape):
        out = np.full((d,)+shape, np.nan, dtype=np.float32)
        for i, s in enumerate(study['states']):
            if s is not None:
                out[i] = s[key].detach().cpu().numpy()
        return out
    raw_frac = np.asarray(meta['frac'], dtype=np.float64)
    raw_lat = np.asarray(meta['lattice'], dtype=np.float64)
    arrays = dict(path_id=np.array(meta['path_id']), z=np.asarray(meta['z'], dtype=np.int64),
                  polar_frac=raw_frac[0], polar_lattice=raw_lat[0],
                  condition=np.array([r['condition'] for r in study['draws']]),
                  candidate=np.array([r['candidate'] for r in study['draws']], dtype=np.int64),
                  seed=np.array([r['seed'] for r in study['draws']], dtype=np.int64),
                  noise_scale=np.array([r['noise_scale'] for r in study['draws']]),
                  noise_floor=np.array([r['noise_floor'] for r in study['draws']]),
                  finite=np.array([r['finite'] for r in study['draws']]),
                  initial_noise=stack('initial_noise', (n, 3)), offset=stack('offset', (n, 3)),
                  strain=stack('strain', (3, 3)), frac=stack('frac', (n, 3)), lattice=stack('lattice', (3, 3)),
                  # Reference-only fields: training target / evaluation, never a generator input.
                  target_offset=path.offsets[-1].double().numpy(), target_strain=path.strains[-1].double().numpy(),
                  target_frac=raw_frac[-1], target_lattice=raw_lat[-1])
    if keep_history:
        arrays.update(time_grid=np.arange(steps+1)/steps, history_offset=stack('history_offset', (steps+1, n, 3)),
                      history_strain=stack('history_strain', (steps+1, 3, 3)))
    return arrays


def uniqueness_rows(head, draws, recs, structures, conditions, symprecs, match):
    rows = []
    t0 = cv.tag(cv.PRIMARY_SYMPREC)
    for c in conditions:
        idx = [i for i, r in enumerate(draws) if r['condition'] == c]
        valid = [i for i in idx if recs[i][f'valid_nonpolar_{t0}']]
        distinct = [i for i in valid if recs[i][f'reference_distinct_nonpolar_{t0}']]
        row = dict(head, condition=c, deterministic=CONDITIONS[c][0] == 0, computed_draws=len(idx),
                   finite=sum(draws[i]['finite'] for i in idx),
                   geometry_valid=sum(recs[i]['geometry_valid'] for i in idx),
                   matches_reference_scaled=sum(recs[i]['matches_reference_scaled'] is True for i in idx),
                   matches_reference_unscaled=sum(recs[i]['matches_reference_unscaled'] is True for i in idx))
        for s in symprecs:
            t = cv.tag(s)
            row[f'valid_nonpolar_{t}'] = sum(recs[i][f'valid_nonpolar_{t}'] for i in idx)
            row[f'centrosymmetric_valid_{t}'] = sum(bool(recs[i][f'valid_nonpolar_{t}'] and recs[i][f'centrosymmetric_{t}'])
                                                    for i in idx)
            row[f'same_sg_as_reference_{t}'] = sum(recs[i][f'same_sg_as_reference_{t}'] is True for i in idx)
            row[f'full_recovery_{t}'] = sum(recs[i][f'full_recovery_{t}'] for i in idx)
        sg = [recs[i][f'sg_{t0}'] for i in valid]
        row.update(unique_valid_nonpolar_scaled=cv.unique_count([structures[i] for i in valid], sg, match['scaled']),
                   unique_valid_nonpolar_unscaled=cv.unique_count([structures[i] for i in valid], sg, match['unscaled']),
                   unique_reference_distinct_scaled=cv.unique_count([structures[i] for i in distinct],
                                                                    [recs[i][f'sg_{t0}'] for i in distinct], match['scaled']),
                   uniqueness_symprec=cv.PRIMARY_SYMPREC)
        rows.append(row)
    return rows


def reproduce(previous, draws_rows):
    """Max |difference| of regenerated vs earlier draw metrics (None-aware)."""
    old = {}
    with open(previous, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            old[(r['path_id'], r['condition'], r['candidate'])] = r
    diff = {k: 0. for k in COMPARE}
    missing, finite_mismatch, none_mismatch = 0, 0, 0
    for r in draws_rows:
        o = old.get((r['path_id'], r['condition'], r['candidate']))
        if o is None:
            missing += 1
            continue
        finite_mismatch += o['finite'] != r['finite']
        for k in COMPARE:
            a, b = o.get(k), r[k]
            if (a is None) != (b is None):
                none_mismatch += 1
            elif a is not None:
                diff[k] = max(diff[k], abs(a-b))
    return dict(compared=len(draws_rows)-missing, missing=missing, previous_draws=len(old),
                finite_mismatch=finite_mismatch, none_mismatch=none_mismatch, max_abs_difference=diff)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('paths', 'checkpoint', 'path_table', 'out'):
        p.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--population', choices=['development', 'fold'], required=True)
    p.add_argument('--split', type=Path, help='fixed split (development population)')
    p.add_argument('--cohort', default='dmax_030', help='checkpoint cohort (development population)')
    p.add_argument('--fold-manifest', type=Path)
    p.add_argument('--fold', choices=['fold_1', 'fold_2', 'fold_3'])
    p.add_argument('--fold-model', choices=['A', 'B', 'C', 'D'])
    p.add_argument('--role', choices=['in_sample', 'held_out'])
    p.add_argument('--conditions', default='N0,N1,N2,N3,N4')
    p.add_argument('--candidates', type=int, default=10)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cap-factor', type=float, default=5.)
    p.add_argument('--strain-limit', type=float, default=.30)
    p.add_argument('--save-history', action='store_true')
    p.add_argument('--previous-draws', type=Path, help='earlier draws.jsonl of the same checkpoint')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--limit-paths', type=int, default=0, help='positive value marks a smoke run')
    a = p.parse_args()
    if a.population == 'development' and not a.split:
        p.error('development population requires --split')
    if a.population == 'fold' and not (a.fold_manifest and a.fold and a.fold_model and a.role):
        p.error('fold population requires --fold-manifest, --fold, --fold-model and --role')
    conditions = a.conditions.split(',')
    if any(c not in CONDITIONS for c in conditions) or len(set(conditions)) != len(conditions):
        p.error('unknown or repeated condition')
    if min(a.candidates, a.steps, a.threads) < 1 or a.limit_paths < 0:
        p.error('invalid budget')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output directory is not empty')
    torch.set_num_threads(a.threads)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    settings = ck['settings']
    paths = load_paths(a.paths)
    selected, leakage, _ = population(a, ck, paths)
    if a.limit_paths:
        selected = selected[:a.limit_paths]
    table = read_path_table(a.path_table)
    with torch.random.fork_rng(devices=[]):
        model = PolarFlow(**ck['config']).eval()
    model.load_state_dict(ck['model'])
    match = cv.matchers()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'states').mkdir()
    protocol = dict(label=a.label, population=a.population, role=a.role, fold=a.fold, fold_model=a.fold_model,
                    checkpoint=str(a.checkpoint), checkpoint_sha256=digest(a.checkpoint), epoch=ck['epoch'],
                    checkpoint_provenance=ck.get('provenance'), settings=settings, model_config=ck['config'],
                    paths_sha256=digest(a.paths), split_sha256=digest(a.split) if a.split else None,
                    fold_manifest_sha256=digest(a.fold_manifest) if a.fold_manifest else None,
                    path_table_sha256=digest(a.path_table),
                    conditions={c: CONDITIONS[c] for c in conditions}, candidates=a.candidates, steps=a.steps,
                    seed=a.seed, solver='euler', cap_factor=a.cap_factor, cap_floor=settings['floor'],
                    strain_limit=a.strain_limit, save_history=a.save_history,
                    symprecs=list(cv.SYMPRECS), primary_symprec=cv.PRIMARY_SYMPREC, angle_tolerance_deg=cv.ANGLE_TOLERANCE,
                    min_distance_angstrom=cv.DEFAULT_MIN_DISTANCE, lattice_screen=cv.LATTICE_SCREEN,
                    structure_matcher=dict(cv.MATCHER, variants=dict(scaled=dict(scale=True), unscaled=dict(scale=False))),
                    uniqueness='greedy clusters at primary symprec: same space group and StructureMatcher.fit',
                    reference_floor=REFERENCE_FLOOR, smoke=bool(a.limit_paths), threads=a.threads,
                    versions=versions(), selected_path_ids=[m['path_id'] for _, m, _ in selected],
                    leakage=leakage,
                    target_fields='states/*.npz keys prefixed target_ are reference-only (training target / evaluation); '
                                  'inference inputs are z, polar_frac, polar_lattice and generated fields')
    (a.out/'protocol.json').write_text(json.dumps(protocol, indent=2, allow_nan=False), encoding='utf-8')
    draw_rows, ref_rows, uniq_rows = [], [], []
    start = time.time()
    for i, (role, meta, path) in enumerate(selected):
        pid = meta['path_id']
        info = table[pid]
        head = dict(label=a.label, fold=a.fold, fold_model=a.fold_model, role=role, path_id=pid, mpid=meta['mpid'],
                    formula=meta['formula'], band=info['band'], group=info['group'],
                    original_partition=info['partition'], model_b_train=info['model_b_train'])
        study = study_path(model, path, pid, settings, conditions, candidates=a.candidates, steps=a.steps,
                           seed=a.seed, cap_factor=a.cap_factor, strain_limit=a.strain_limit,
                           keep_states=True, keep_history=a.save_history)
        source = cv.to_structure(meta['z'], meta['frac'][0], meta['lattice'][0])
        reference = cv.to_structure(meta['z'], meta['frac'][-1], meta['lattice'][-1])
        refsym = cv.reference_symmetry(source, reference)
        refgeo = cv.geometry(reference, source)
        ref_row = dict(head, atoms=len(meta['z']), reference_geometry_valid=refgeo['geometry_valid'],
                       reference_min_pair_distance=refgeo['min_pair_distance'],
                       **cv.input_match_control(source, reference, match))
        for s in cv.SYMPRECS:
            t = cv.tag(s)
            for side in ('input', 'reference'):
                x = refsym[s][side]
                ref_row.update({f'{side}_sg_{t}': x['space_group'], f'{side}_pg_{t}': x['point_group'],
                                f'{side}_polar_{t}': x['polar'], f'{side}_centrosymmetric_{t}': x['centrosymmetric'],
                                f'{side}_symmetry_error_{t}': x['error']})
        ref_rows.append(ref_row)
        q = (center(path.offsets[-1])@path.lattice).double()
        ref_rms = float(q.square().sum(-1).mean().sqrt())
        recs, structures = [], []
        for r, s in zip(study['draws'], study['states']):
            if s is None:
                rec, st = cv.failed(), None
            else:
                st = cv.to_structure(meta['z'], s['frac'].double().numpy(), s['lattice'].double().numpy())
                rec = cv.evaluate(st, source, reference, refsym, match)
            recs.append(rec)
            structures.append(st)
            skill = (1-r['rmsd']**2/ref_rms**2 if r.get('rmsd') is not None and ref_rms >= REFERENCE_FLOOR else None)
            draw_rows.append(dict(head, **{k: r.get(k) for k in DRAW_KEYS}, reference_rms=ref_rms,
                                  draw_skill=skill, **rec))
        uniq_rows.extend(uniqueness_rows(head, study['draws'], recs, structures, conditions, cv.SYMPRECS, match))
        np.savez_compressed(a.out/'states'/f'{pid}.npz',
                            **path_arrays(meta, path, study, a.steps, a.save_history))
        print(f'{i+1}/{len(selected)} {pid} {role} {time.time()-start:.0f}s', flush=True)
    write_csv(a.out/'draws.csv', draw_rows)
    write_csv(a.out/'references.csv', ref_rows)
    write_csv(a.out/'uniqueness.csv', uniq_rows)
    rep = reproduce(a.previous_draws, draw_rows) if a.previous_draws else None
    (a.out/'reproduction.json').write_text(json.dumps(dict(available=rep is not None, check=rep), indent=2,
                                                      allow_nan=False), encoding='utf-8')
    done = dict(paths=len(selected), draws=len(draw_rows), wall_seconds=time.time()-start,
                finite=sum(r['finite'] for r in draw_rows),
                geometry_valid=sum(r['geometry_valid'] for r in draw_rows),
                valid_nonpolar_primary=sum(r[f'valid_nonpolar_{cv.tag(cv.PRIMARY_SYMPREC)}'] for r in draw_rows))
    (a.out/'run_summary.json').write_text(json.dumps(dict(done, reproduction=rep), indent=2, allow_nan=False),
                                          encoding='utf-8')
    print('done', json.dumps(done), 'reproduction', json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
