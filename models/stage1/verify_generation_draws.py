"""Post-hoc check of generation runs: common random numbers and actual initial noise.

For every saved draw of each generation directory (generation_audit output with
states/*.npz), this script
  * checks the recorded draw seed equals draw_seed(protocol seed, path_id, k),
    so the same standard normal is used for a path/candidate in every run;
  * reloads the run's checkpoint, recomputes the learned per-site rms, and
    regenerates the scaled initial noise with flow.noise_draw from that seed;
    the saved `initial_noise` must reproduce it (float32 storage tolerance);
  * records per draw the SHA256 of the standard normal block and the actual
    noise scale sigma = alpha * (rms + floor) per site (learned magnitude head).
Optionally compares two runs of the same checkpoint (e.g. C-2 seed 42 versus the
final-campaign Model D) draw by draw. It does not change or rerun any generation.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

# absolute imports: also runs as a standalone copy next to a deployed code tree (PYTHONPATH=<code>)
from models.stage1.flow import PolarFlow, center, noise_draw
from models.stage1.generation_selection import draw_seed
from models.stage1.noise_study import CONDITIONS
from models.stage1.train_flow import load_paths

COMPARE_COLUMNS = ('finite', 'initial_centered_rms', 'rmsd', 'strain_error', 'cosine', 'projection', 'transverse',
                   'predicted_rms', 'geometry_valid', 'valid_nonpolar_0p01', 'same_sg_as_reference_0p01')
COMPARE_ARRAYS = ('initial_noise', 'offset', 'strain', 'frac', 'lattice', 'history_offset', 'history_strain')


def standard_normal(n, seed, dtype):
    """The block flow.noise_draw scales: randn((n, 3)) from a fresh generator."""
    return torch.randn((n, 3), dtype=dtype, generator=torch.Generator().manual_seed(seed))


def block_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x.numpy() if torch.is_tensor(x) else x).tobytes()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_draws(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def verify_run(run, paths_by_id, checkpoint=None, tol=2e-6):
    proto = json.loads((run / 'protocol.json').read_text(encoding='utf-8'))
    ck_path = Path(checkpoint or proto['checkpoint'])
    if sha256(ck_path) != proto['checkpoint_sha256']:
        raise SystemExit(f'{run}: checkpoint SHA256 differs from protocol')
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = PolarFlow(**ck['config']).eval()
    model.load_state_dict(ck['model'])
    floor = ck['settings']['floor']
    prior = ck['settings'].get('prior_kind', 'species')
    rows, problems = [], []
    for pid in proto['selected_path_ids']:
        z_np = np.load(run / 'states' / f'{pid}.npz')
        meta, path = paths_by_id[pid]
        with torch.no_grad():
            h = model.polar_context(path.z, path.polar, path.lattice)
            rms, _ = model.scales(h, path.z)
        n = len(meta['z'])
        for i, (cond, cand, seed) in enumerate(zip(z_np['condition'], z_np['candidate'], z_np['seed'])):
            cond, cand, seed = str(cond), int(cand), int(seed)
            alpha, fl = CONDITIONS[cond]
            if seed != draw_seed(proto['seed'], pid, cand - 1):
                problems.append(f'{pid} {cond} k={cand}: recorded seed differs from draw_seed')
            if not math.isclose(float(z_np['noise_scale'][i]), alpha) or not math.isclose(float(z_np['noise_floor'][i]), fl):
                problems.append(f'{pid} {cond} k={cand}: noise scale/floor differs from condition table')
            eps = standard_normal(n, seed, path.lattice.dtype)
            with torch.no_grad():
                xi = noise_draw(path.z, path.lattice, rms, alpha, fl, torch.Generator().manual_seed(seed), prior)
            sigma = (alpha * (rms + fl)).double()
            saved = z_np['initial_noise'][i]
            finite = bool(z_np['finite'][i])
            diff = float(np.abs(saved - xi.numpy()).max()) if finite else None
            scale = max(1., float(np.abs(xi.numpy()).max()))
            if finite and not diff <= tol * scale:
                problems.append(f'{pid} {cond} k={cand}: saved initial noise not reproduced (max diff {diff:.3g})')
            init_rms = None
            if finite:  # saved noise is already centered (fractional, polar lattice metric)
                cart = saved.astype(np.float64) @ path.lattice.double().numpy()
                init_rms = float(np.sqrt((cart ** 2).sum(-1).mean()))
            rows.append(dict(path_id=pid, condition=cond, candidate=cand, seed=seed, standard_normal_sha256=block_sha(eps),
                             finite=finite, initial_noise_max_abs_diff=diff,
                             sigma_mean=float(sigma.mean()), sigma_min=float(sigma.min()), sigma_max=float(sigma.max()),
                             learned_rms_mean=float(rms.double().mean()), initial_centered_rms=init_rms))
        # draws.csv must list the same draws in the same order as the npz
        if draws_order_mismatch(run, pid, z_np):
            problems.append(f'{pid}: draws.csv order/seeds differ from states npz')
    return proto, rows, problems


def draws_order_mismatch(run, pid, z_np, _cache={}):
    key = str(run)
    if key not in _cache:
        _cache.clear()
        _cache[key] = read_draws(run / 'draws.csv')
    sel = [(r['condition'], int(r['candidate']), int(r['seed'])) for r in _cache[key] if r['path_id'] == pid]
    npz = [(str(c), int(k), int(s)) for c, k, s in zip(z_np['condition'], z_np['candidate'], z_np['seed'])]
    return sel != npz


def compare_runs(new, old, limit_paths=None):
    """Draw-by-draw comparison of two generation directories of the same checkpoint weights."""
    a = {(r['path_id'], r['condition'], r['candidate']): r for r in read_draws(new / 'draws.csv')}
    b = {(r['path_id'], r['condition'], r['candidate']): r for r in read_draws(old / 'draws.csv')}
    pids = json.loads((new / 'protocol.json').read_text(encoding='utf-8'))['selected_path_ids']
    keys = [k for k in a if k[0] in pids]
    out = dict(new=str(new), old=str(old), draws_new=len(keys), missing_in_old=sum(k not in b for k in keys),
               csv_columns={}, arrays={})
    for c in COMPARE_COLUMNS:
        worst, mism = 0., 0
        for k in keys:
            if k not in b:
                continue
            x, y = a[k].get(c, ''), b[k].get(c, '')
            try:
                fx, fy = float(x), float(y)
                if math.isnan(fx) and math.isnan(fy):
                    continue
                worst = max(worst, abs(fx - fy))
            except ValueError:
                mism += x != y
        out['csv_columns'][c] = dict(max_abs_diff=worst, nonnumeric_mismatch=mism)
    for name in COMPARE_ARRAYS:
        worst, present = 0., 0
        for pid in pids:
            x, y = np.load(new / 'states' / f'{pid}.npz'), np.load(old / 'states' / f'{pid}.npz')
            if name in x and name in y:
                present += 1
                d = np.abs(x[name] - y[name])
                d = d[~np.isnan(d)]
                worst = max(worst, float(d.max()) if d.size else 0.)
        out['arrays'][name] = dict(paths=present, max_abs_diff=worst)
    return out


def write_rows(path, rows):
    fields = list(rows[0]) if rows else ['run']
    with open(path, 'wb') as fb, gzip.GzipFile(filename='', mode='wb', fileobj=fb, mtime=0) as raw, \
            io.TextIOWrapper(raw, encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths', type=Path, required=True)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='generation_audit output directories')
    p.add_argument('--compare', nargs=2, type=Path, action='append', default=[], metavar=('NEW', 'OLD'))
    p.add_argument('--out', type=Path, required=True, help='new directory')
    p.add_argument('--threads', type=int, default=6)
    a = p.parse_args()
    if a.out.exists():
        p.error('output must be new')
    torch.set_num_threads(a.threads)
    paths_by_id = {r['path_id']: (r, t) for r, t in load_paths(a.paths)}
    report = dict(schema='stage1_generation_draw_verification/v1', runs={}, problems={}, comparisons=[])
    all_rows = []
    for run in a.runs:
        proto, rows, problems = verify_run(run, paths_by_id)
        report['runs'][run.name] = dict(label=proto['label'], checkpoint_sha256=proto['checkpoint_sha256'],
                                        draws=len(rows), finite=sum(r['finite'] for r in rows),
                                        max_initial_noise_diff=max((r['initial_noise_max_abs_diff'] or 0.) for r in rows)
                                        if rows else None)
        if problems:
            report['problems'][run.name] = problems[:50]
        all_rows += [dict(run=run.name, **r) for r in rows]
    # common random numbers: one standard normal per (path, candidate) across all runs and conditions
    blocks = {}
    for r in all_rows:
        blocks.setdefault((r['path_id'], r['candidate']), set()).add((r['seed'], r['standard_normal_sha256']))
    report['common_random_numbers'] = dict(path_candidates=len(blocks),
                                           all_identical_across_runs_and_conditions=all(len(v) == 1 for v in blocks.values()))
    for new, old in a.compare:
        report['comparisons'].append(compare_runs(new, old))
    report['passed'] = not report['problems'] and report['common_random_numbers']['all_identical_across_runs_and_conditions']
    a.out.mkdir(parents=True)
    (a.out / 'draw_verification.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    write_rows(a.out / 'draw_noise.csv.gz', all_rows)
    print(json.dumps(dict(passed=report['passed'], runs=len(report['runs']), problems=sum(map(len, report['problems'].values())),
                          crn=report['common_random_numbers'],
                          comparisons=[dict(c['arrays'], **{'csv:' + k: v['max_abs_diff'] for k, v in c['csv_columns'].items()})
                                       for c in report['comparisons']]), indent=1))
    # nonzero exit blocks a dependent scheduler job (afterok); run-to-run differences alone do not fail
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
