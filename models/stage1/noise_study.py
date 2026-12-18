"""Stage 1 noise calibration and frozen-checkpoint noise intervention.

Development paths only: every train and validation path of the fixed split
(all train paths, not only the cohort's training subset). Test paths are never
evaluated. One checkpoint per `run`; `merge` concatenates finished runs.
Reference-dependent quantities are diagnostics, not deployable features.

Noise conditions change only the initial draw. Every condition reuses the same
standard-normal draw per (seed, path, candidate), the same Euler solver, the
same coordinate caps (cap floor = the checkpoint's training floor, independent
of the condition's noise floor) and the same strain limit. N2 equals the
training/selection prior, so on validation paths it reproduces the generation
record stored in generation-selected checkpoints. N0 is deterministic and is
generated once per path.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import torch

from .audit_flow import digest
from .deformation_metric import centered_covariance
from .flow import PolarFlow, bound_offset, center, noise_draw, rollout
from .generation_selection import draw_seed
from .train_flow import cohort_paths, load_paths

CONDITIONS = {'N0': (0., .01), 'N1': (.125, .01), 'N2': (.25, .01),
              'N3': (.5, .01), 'N4': (.25, 0.)}
REFERENCE_FLOOR = .01   # Å RMS; below it reference-relative ratios are undefined
PREDICTION_FLOOR = 1e-8  # Å RMS; below it the prediction direction is undefined
METRICS = ('rmsd', 'relative_rmsd', 'strain_error', 'predicted_rms', 'predicted_dmax',
           'amplitude_ratio', 'projection', 'transverse', 'cosine', 'identity_residual')


def average(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else None


def development_paths(paths, split_file, cohort, path_file):
    """All fixed-split train then validation paths; test is never returned."""
    train, _, _ = cohort_paths(paths, split_file, cohort, path_file)  # validates split
    split = json.loads(Path(split_file).read_text(encoding='utf-8'))
    cohort_train = {r['path_id'] for r, _ in train}
    by_id = {r['path_id']: (r, t) for r, t in paths}
    return [dict(partition=part, cohort_train=pid in cohort_train,
                 meta=by_id[pid][0], path=by_id[pid][1])
            for part in ('train', 'validation') for pid in split[part]]


def noise_moments(sigma):
    """Analytic per-atom mean square |xi_i|^2 (Å^2) before and after centering.

    sigma is the per-atom Cartesian standard deviation of each component.
    Centered: tr((P diag(sigma^2) P) x I3)/N = 3 (1 - 1/N) mean(sigma^2).
    """
    raw = 3*float(sigma.double().square().mean())
    centered = float(torch.trace(centered_covariance(sigma)))/len(sigma)
    return raw, centered


def initial_ms(xi, lattice):
    return float((xi.double()@lattice.double()).square().sum(-1).mean())


def monte_carlo(path, rms, noise_scale, floor, draws, seed, prior_kind='species'):
    """Sampled centered mean square of the actual noise_draw; mean and standard error."""
    g = torch.Generator(device=path.lattice.device).manual_seed(seed)
    ms = torch.tensor([initial_ms(noise_draw(path.z, path.lattice, rms, noise_scale, floor, g, prior_kind),
                                  path.lattice) for _ in range(draws)], dtype=torch.float64)
    return float(ms.mean()), float(ms.std()/math.sqrt(draws)) if draws > 1 else None


def endpoint_metrics(p, q, strain_error):
    """Draw-level endpoint metrics; p, q are centered Cartesian (N,3) in Å.

    projection = <p,q>/|q|^2, transverse = |p - projection q|/|q|,
    relative_rmsd = |p-q|/|q| = rmsd/reference RMS, so
    relative_rmsd^2 = (projection-1)^2 + transverse^2 (identity_residual checks it).
    Reference-relative entries are None when reference RMS < REFERENCE_FLOOR;
    cosine is also None when predicted RMS < PREDICTION_FLOOR.
    """
    p, q = p.double(), q.double()
    n = len(q)
    qn, pn = float(q.norm()), float(p.norm())
    d = p-q
    out = dict(rmsd=float(d.square().sum(-1).mean().sqrt()), strain_error=strain_error,
               predicted_rms=pn/math.sqrt(n), predicted_dmax=float(p.norm(dim=-1).max()),
               relative_rmsd=None, amplitude_ratio=None, projection=None, transverse=None,
               cosine=None, identity_residual=None)
    if qn/math.sqrt(n) >= REFERENCE_FLOOR:
        par = float((p*q).sum())/qn**2
        perp = float((p-par*q).norm())/qn
        rel = float(d.norm())/qn
        out.update(relative_rmsd=rel, amplitude_ratio=pn/qn, projection=par, transverse=perp,
                   identity_residual=rel**2-((par-1)**2+perp**2))
        if pn/math.sqrt(n) >= PREDICTION_FLOOR:
            out['cosine'] = max(-1., min(1., float((p*q).sum())/(pn*qn)))
    return out


@torch.no_grad()
def study_path(model, path, path_id, settings, conditions, *, candidates=10, steps=64,
               seed=42, cap_factor=5., strain_limit=.30, keep_states=False, keep_history=False):
    """Draw records and per-condition aggregates for one path.

    keep_states adds result['states'], aligned with result['draws'] (None for
    failed draws): initial noise, endpoint (U, E), generated frac and lattice;
    keep_history also adds the (steps+1)-frame (U, E) rollout history.
    Neither option changes any draw or aggregate.
    """
    prior_kind = settings.get('prior_kind', 'species')
    h = model.polar_context(path.z, path.polar, path.lattice)
    rms, maximum = model.scales(h, path.z)
    caps = (maximum+settings['floor'])*cap_factor
    q = center(path.offsets[-1])@path.lattice
    target_strain = path.strains[-1]
    draws, rows, states = [], {}, []
    for name in conditions:
        scale, floor = CONDITIONS[name]
        deterministic = scale == 0
        group, vectors = [], []
        for k in range(1 if deterministic else candidates):
            s = draw_seed(seed, path_id, k)
            r = dict(condition=name, noise_scale=scale, noise_floor=floor, candidate=k+1,
                     seed=s, finite=False)
            state = None
            try:
                # Fresh generator per draw: identical standard normals across conditions.
                xi = noise_draw(path.z, path.lattice, rms, scale, floor,
                                torch.Generator(device=path.lattice.device).manual_seed(s), prior_kind)
                r.update(initial_centered_rms=math.sqrt(initial_ms(xi, path.lattice)),
                         initial_cap_hit=bound_offset(xi, path.lattice, caps)[1] if cap_factor else False)
                pred = rollout(model, path.z, path.polar, path.lattice, steps=steps,
                               floor=settings['floor'], cap_factor=cap_factor,
                               strain_limit=strain_limit, polar_h=h, initial_noise=xi,
                               save_path=keep_history)
                if keep_states:
                    state = dict(initial_noise=xi, offset=pred['offset'], strain=pred['strain'],
                                 frac=pred['frac'], lattice=pred['lattice'])
                    if keep_history:
                        state.update(history_offset=torch.stack([f['offset'] for f in pred['frames']]),
                                     history_strain=torch.stack([f['strain'] for f in pred['frames']]))
                p = center(pred['offset'])@path.lattice
                strain = float((pred['strain']-target_strain).norm())
                m = endpoint_metrics(p, q, strain)
                if (not all(math.isfinite(m[x]) for x in ('rmsd', 'strain_error', 'predicted_rms'))
                        or not bool(torch.isfinite(pred['lattice']).all())):
                    raise FloatingPointError('nonfinite generation')
                r.update(finite=True, cap_hits=pred['cap_hits'],
                         strain_cap_hits=pred['strain_cap_hits'], **m)
                vectors.append(p.flatten())
            except (FloatingPointError, ValueError, torch.linalg.LinAlgError) as exc:
                r['error'] = f'{type(exc).__name__}: {exc}'
                state = None
            group.append(r)
            states.append(state)
        ok = [r for r in group if r['finite']]
        n = len(q)
        if deterministic:
            diversity = 0. if ok else None
        else:
            diversity = float(torch.pdist(torch.stack(vectors)).mean()/math.sqrt(n)) if len(vectors) > 1 else None
        residuals = [abs(r['identity_residual']) for r in ok if r['identity_residual'] is not None]
        rows[name] = dict(condition=name, noise_scale=scale, noise_floor=floor,
                          deterministic=deterministic, computed_draws=len(group), finite=len(ok),
                          **{'mean_'+key: average([r[key] for r in ok]) for key in METRICS},
                          best_rmsd=min((r['rmsd'] for r in ok), default=None),
                          # Selection convention: failures count -1 on eligible paths.
                          selection_direction_score=(average([r['cosine'] if r['cosine'] is not None else -1.
                                                              for r in group])
                                                     if float(q.norm())/math.sqrt(n) >= REFERENCE_FLOOR else None),
                          mean_pairwise_rmsd=diversity,
                          mean_initial_centered_rms=average([r.get('initial_centered_rms') for r in group]),
                          initial_cap_hit_rate=average([float(r['initial_cap_hit']) for r in group
                                                        if 'initial_cap_hit' in r]),
                          mean_cap_hits=average([r['cap_hits'] for r in ok]),
                          mean_strain_cap_hits=average([r['strain_cap_hits'] for r in ok]),
                          max_abs_identity_residual=max(residuals, default=None))
        draws.extend(group)
    out = dict(rms=rms, maximum=maximum, draws=draws, rows=rows)
    if keep_states:
        out['states'] = states
    return out


def calibration_row(path, rms, settings, study, mc_draws, mc_seed):
    """Path-level noise calibration at the checkpoint's training prior."""
    prior_kind = settings.get('prior_kind', 'species')
    q = (center(path.offsets[-1])@path.lattice).double()
    n = len(q)
    ref_rms = float(q.square().sum(-1).mean().sqrt())
    sigma = settings['noise_scale']*(rms+settings['floor'])
    if prior_kind == 'uniform':
        sigma = sigma.square().mean().sqrt().expand_as(sigma)
    raw_ms, centered_ms = noise_moments(sigma)
    mc_mean, mc_se = monte_carlo(path, rms, settings['noise_scale'], settings['floor'],
                                 mc_draws, mc_seed, prior_kind)
    train_draws = [r for r in study['draws'] if r['condition'] == 'N2' and 'initial_centered_rms' in r]
    actual_ms = average([r['initial_centered_rms']**2 for r in train_draws])
    defined = ref_rms >= REFERENCE_FLOOR
    pred_rms = float(rms.double().square().mean().sqrt())
    row = dict(atoms=n, species=len(path.z.unique()), reference_rms=ref_rms,
               reference_dmax=float(q.norm(dim=-1).max()),
               reference_strain_norm=float(path.strains[-1].double().norm()),
               predicted_rms=pred_rms, predicted_max=float(study['maximum'].max()),
               rms_calibration_ratio=pred_rms/ref_rms if defined else None,
               sigma_rms=float(sigma.double().square().mean().sqrt()),
               expected_raw_noise_rms=math.sqrt(raw_ms),
               expected_centered_noise_rms=math.sqrt(centered_ms),
               mc_draws=mc_draws, mc_centered_noise_rms=math.sqrt(mc_mean),
               mc_relative_difference=mc_mean/centered_ms-1,
               mc_z_score=(mc_mean-centered_ms)/mc_se if mc_se else None,
               actual_draws=len(train_draws),
               actual_centered_noise_rms=math.sqrt(actual_ms) if actual_ms is not None else None,
               noise_to_reference_ratio=math.sqrt(centered_ms)/ref_rms if defined else None,
               snr=ref_rms**2/centered_ms if defined and centered_ms > 0 else None)
    train_row = study['rows'].get('N2')
    if train_row:
        row.update({k: train_row[k] for k in ('finite', 'mean_rmsd', 'mean_relative_rmsd',
                    'mean_strain_error', 'mean_amplitude_ratio', 'mean_projection',
                    'mean_transverse', 'mean_cosine', 'mean_predicted_rms', 'mean_predicted_dmax')})
    return row


def species_rows(path, rms, maximum, settings):
    out = []
    for z in path.z.unique().tolist():
        i = int((path.z == z).nonzero()[0])
        out.append(dict(z=z, count=int((path.z == z).sum()),
                        reference_rms=float(path.rms_target[i]), reference_max=float(path.max_target[i]),
                        predicted_rms=float(rms[i]), predicted_max=float(maximum[i]),
                        sigma=settings['noise_scale']*(float(rms[i])+settings['floor'])))
    return out


def reproduction_check(stored, rows):
    """Compare N2 validation aggregates with a checkpoint's stored generation record."""
    pairs = (('mean_rmsd', 'mean_rmsd'), ('best_rmsd', 'best_rmsd'),
             ('mean_strain_error', 'mean_strain_error'), ('mean_pairwise_rmsd', 'mean_pairwise_rmsd'),
             ('direction_score', 'selection_direction_score'))
    index = {r['path_id']: r for r in stored['paths']}
    diffs = {a: 0. for a, _ in pairs}
    finite_mismatch = []
    for pid, row in rows.items():
        s = index[pid]
        if s['finite'] != row['finite']:
            finite_mismatch.append(pid)
        for a, b in pairs:
            if (s[a] is None) != (row[b] is None):
                diffs[a] = math.inf
            elif s[a] is not None:
                diffs[a] = max(diffs[a], abs(s[a]-row[b]))
    return dict(stored_epoch=stored.get('epoch'), paths_compared=len(rows),
                finite_mismatch=finite_mismatch, max_abs_difference=diffs)


def write_csv(path, rows):
    keys = list(rows[0])
    if any(list(r) != keys for r in rows):
        raise ValueError('inconsistent CSV columns for '+str(path))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, keys, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read_path_table(path):
    with open(path, newline='', encoding='utf-8') as f:
        return {r['path_id']: r for r in csv.DictReader(f)}


def run(a):
    torch.set_num_threads(a.threads)
    conditions = a.conditions.split(',')
    if any(c not in CONDITIONS for c in conditions) or len(set(conditions)) != len(conditions):
        raise SystemExit('unknown or repeated condition')
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit('output directory is not empty')
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    prov = ck.get('provenance', {})
    if (prov.get('paths_sha256') != digest(a.paths) or prov.get('split_sha256') != digest(a.split)
            or prov.get('cohort') != a.cohort):
        raise SystemExit('checkpoint and fixed split/data/cohort do not match')
    settings = ck['settings']
    if 'N2' in conditions and (settings['noise_scale'], settings['floor']) != CONDITIONS['N2']:
        raise SystemExit('N2 is defined as the training prior; checkpoint settings differ')
    table = read_path_table(a.path_table)
    selected = development_paths(load_paths(a.paths), a.split, a.cohort, a.paths)
    if a.partition != 'all':
        selected = [x for x in selected if x['partition'] == a.partition]
    if a.limit_paths:
        selected = selected[:a.limit_paths]
    with torch.random.fork_rng(devices=[]):
        model = PolarFlow(**ck['config']).eval()
    model.load_state_dict(ck['model'])
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = dict(label=a.label, checkpoint=str(a.checkpoint), checkpoint_sha256=digest(a.checkpoint),
                    epoch=ck['epoch'], checkpoint_selection=ck.get('selection'), settings=settings,
                    model_config=ck['config'], paths_sha256=digest(a.paths), split_sha256=digest(a.split),
                    path_table_sha256=digest(a.path_table), cohort=a.cohort, conditions={c: CONDITIONS[c] for c in conditions},
                    candidates=a.candidates, steps=a.steps, seed=a.seed, solver='euler',
                    cap_factor=a.cap_factor, cap_floor=settings['floor'], strain_limit=a.strain_limit,
                    mc_draws=a.mc_draws, reference_floor=REFERENCE_FLOOR, prediction_floor=PREDICTION_FLOOR,
                    partition=a.partition, smoke=bool(a.limit_paths),
                    selected_path_ids=[x['meta']['path_id'] for x in selected],
                    torch_version=str(torch.__version__), threads=a.threads)
    (a.out/'protocol.json').write_text(json.dumps(protocol, indent=2, allow_nan=False), encoding='utf-8')
    calibration, species, intervention, validation_n2 = [], [], [], {}
    start = time.time()
    with (a.out/'draws.jsonl').open('w', encoding='utf-8') as f:
        for i, x in enumerate(selected):
            meta, path = x['meta'], x['path']
            pid = meta['path_id']
            info = table[pid]
            head = dict(label=a.label, path_id=pid, mpid=meta['mpid'], formula=meta['formula'],
                        partition=x['partition'], cohort_train=x['cohort_train'],
                        band=info['band'], group=info['group'])
            study = study_path(model, path, pid, settings, conditions, candidates=a.candidates,
                               steps=a.steps, seed=a.seed, cap_factor=a.cap_factor,
                               strain_limit=a.strain_limit)
            for r in study['draws']:
                f.write(json.dumps(dict(head, **r), allow_nan=False)+'\n')
            f.flush()
            calibration.append(dict(head, **calibration_row(path, study['rms'], settings, study,
                                                            a.mc_draws, draw_seed(a.seed, pid, 'mc'))))
            species.extend(dict(head, **r) for r in species_rows(path, study['rms'], study['maximum'], settings))
            intervention.extend(dict(head, **r) for r in study['rows'].values())
            if x['partition'] == 'validation' and 'N2' in study['rows']:
                validation_n2[pid] = study['rows']['N2']
            print(f'{i+1}/{len(selected)} {pid} {x["partition"]} '
                  f'N2 rmsd={study["rows"].get("N2", {}).get("mean_rmsd")} {time.time()-start:.0f}s', flush=True)
    write_csv(a.out/'noise_calibration.csv', calibration)
    write_csv(a.out/'noise_calibration_species.csv', species)
    write_csv(a.out/'noise_intervention_metrics.csv', intervention)
    check = None
    if 'generation_validation' in ck and validation_n2:
        check = reproduction_check(ck['generation_validation'], validation_n2)
    (a.out/'reproduction_check.json').write_text(json.dumps(dict(available=check is not None, check=check),
                                                            indent=2), encoding='utf-8')
    print('done', len(selected), 'paths', f'{time.time()-start:.0f}s', 'reproduction', json.dumps(check), flush=True)


def merge(a):
    """Concatenate finished runs (same columns) and list their protocols."""
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit('output directory is not empty')
    a.out.mkdir(parents=True, exist_ok=True)
    names = ('noise_calibration.csv', 'noise_calibration_species.csv', 'noise_intervention_metrics.csv')
    for name in names:
        rows = []
        for d in a.inputs:
            with open(d/name, newline='', encoding='utf-8') as f:
                rows.extend(csv.DictReader(f))
        write_csv(a.out/name, rows)
    runs = [dict(directory=d.name,
                 protocol=json.loads((d/'protocol.json').read_text(encoding='utf-8')),
                 reproduction=json.loads((d/'reproduction_check.json').read_text(encoding='utf-8')))
            for d in a.inputs]
    for r in runs:
        r['protocol'].pop('selected_path_ids')
    (a.out/'noise_runs.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')
    print('merged', len(runs), 'runs')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    for name in ('paths', 'split', 'checkpoint', 'path_table', 'out'):
        r.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    r.add_argument('--label', required=True)
    r.add_argument('--cohort', choices=['dmax_010', 'dmax_030', 'smooth_all'], default='dmax_030')
    r.add_argument('--conditions', default=','.join(CONDITIONS))
    r.add_argument('--partition', choices=['all', 'train', 'validation'], default='all')
    r.add_argument('--candidates', type=int, default=10)
    r.add_argument('--steps', type=int, default=64)
    r.add_argument('--seed', type=int, default=42)
    r.add_argument('--cap-factor', type=float, default=5.)
    r.add_argument('--strain-limit', type=float, default=.30)
    r.add_argument('--mc-draws', type=int, default=2000)
    r.add_argument('--threads', type=int, default=6)
    r.add_argument('--limit-paths', type=int, default=0, help='positive value marks a smoke run')
    m = sub.add_parser('merge')
    m.add_argument('--inputs', type=Path, nargs='+', required=True)
    m.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'run':
        if (min(a.candidates, a.steps, a.threads) < 1 or a.mc_draws < 2 or a.limit_paths < 0
                or not math.isfinite(a.cap_factor) or a.cap_factor < 0 or not 0 < a.strain_limit < 1):
            p.error('invalid budget or projection settings')
        run(a)
    else:
        merge(a)


if __name__ == '__main__':
    main()
