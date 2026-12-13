"""Read-only analysis of the Stage 1 Extension direction campaign (54 held-out generations).

Inputs: the frozen generation outputs (generation_audit, one directory per fit),
the 54 fixed-budget fits, the draw verification (verify_generation_draws) and
the frozen fold manifest / path table / trajectories. No fitting, generation,
checkpoint selection or symmetry reclassification; coordinate metrics are
recomputed independently in float64 from the saved NPZ endpoints and checked
against the recorded values, as in final_campaign_analysis (whose metric
implementations are reused: endpoint, ros, path_summary, aggregate).

Additions relative to the final campaign (definitions recorded in
INTEGRITY_REPORT.json["definitions"]):
  * positive-support direction metrics (cosine, projection, amplitude ratio for
    every reference r > 0) next to the stored historical 0.01 A support;
  * magnitude-only oracle skill per draw, max(0, cos)^2 (0 for a stationary
    prediction, undefined for r = 0), aggregated with r^2 weights;
  * per-path bias/dispersion decomposition of the mean squared error, best-of-K
    reconstruction and direction, space-group diversity of valid candidates;
  * paired factorial / trajectory contrasts within matched seed and path, with
    composition/alias-group bootstrap (ratio-of-sums metrics recomputed per arm).
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil

import numpy as np

from . import final_campaign_analysis as fca

CONDITIONS = fca.CONDITIONS  # list values, as recorded in protocol.json

ARMS = ('I1', 'I2', 'I3', 'I4', 'C1', 'C2')
ARM_SPEC = {'I1': ('smidt', 'linear', 0.), 'I2': ('smidt+ricci', 'linear', 0.),
            'I3': ('smidt', 'linear', .25), 'I4': ('smidt+ricci', 'linear', .25),
            'C1': ('smidt', 'archive', 0.), 'C2': ('smidt', 'archive', .25)}
STOCHASTIC = ('I3', 'I4', 'C2')
ARM_CONDITIONS = {a: (('N0', 'N1', 'N2') if a in STOCHASTIC else ('N0',)) for a in ARMS}
FOLDS = fca.FOLDS
SEEDS = (42, 43, 44)
BANDS = fca.BANDS
TAGS = fca.TAGS
FLOOR = fca.FLOOR
STATIONARY = 1e-8
BOOT_DRAWS, BOOT_SEED = 2000, 42
EXPECTED_DRAWS = {'N0': 3204, 'N1+N2': 32040}

# Paired contrasts: weights over arms. Positive estimate = the '+' arm(s) higher.
CONTRASTS = {
    'data_alpha0': ({'I2': 1, 'I1': -1}, 'I2 - I1', 'Ricci expansion, training alpha 0'),
    'data_alpha025': ({'I4': 1, 'I3': -1}, 'I4 - I3', 'Ricci expansion, training alpha 0.25'),
    'noise_smidt': ({'I3': 1, 'I1': -1}, 'I3 - I1', 'training noise, Smidt only'),
    'noise_expanded': ({'I4': 1, 'I2': -1}, 'I4 - I2', 'training noise, Smidt + Ricci'),
    'data_x_noise': ({'I4': 1, 'I3': -1, 'I2': -1, 'I1': 1}, '(I4 - I3) - (I2 - I1)', 'data x noise interaction'),
    'trajectory_alpha0': ({'I1': 1, 'C1': -1}, 'I1 - C1', 'linear minus archive path, alpha 0'),
    'trajectory_alpha025': ({'I3': 1, 'C2': -1}, 'I3 - C2', 'linear minus archive path, alpha 0.25'),
}
STOCHASTIC_CONTRASTS = ('data_alpha025', 'trajectory_alpha025')

# (path-record key, kind, support); kind 'mean' = mean over units, 'ros'/'oracle'/'best' = ratio of sums
MEAN_METRICS = (
    'mean_cosine', 'frac_cosine_positive', 'mean_cosine_pos', 'frac_cosine_positive_pos',
    'mean_amplitude_ratio', 'mean_amplitude_ratio_pos', 'mean_projection', 'mean_projection_pos',
    'mean_longitudinal2', 'mean_transverse2', 'mean_rmsd', 'best_rmsd', 'mean_strain_error',
    'mean_oracle_skill', 'geometry_valid_rate') + tuple(
        f'{k}_{t}_rate' for t in TAGS for k in ('valid_nonpolar', 'nonpolar_geometry', 'centrosymmetric_valid')) + (
    'same_sg_as_reference_0p01_rate', 'full_recovery_0p01_rate', 'reference_distinct_nonpolar_0p01_rate',
    'any_valid_0p01')
RATIO_METRICS = {  # name: (numerator kind, support cutoff: None = all covered, 0 = r > 0, FLOOR = r >= 0.01)
    'ros_all': ('ros', None), 'ros_positive': ('ros', 0.), 'ros_cutoff_001': ('ros', FLOOR),
    'oracle_ros_positive': ('oracle', 0.), 'oracle_ros_cutoff_001': ('oracle', FLOOR),
    'best_of_k_ros_all': ('best', None)}
STOCHASTIC_MEAN_METRICS = ('best_cosine', 'best_cosine_pos', 'bias2', 'dispersion2', 'diversity',
                           'unique_valid_nonpolar_scaled', 'unique_reference_distinct_scaled', 'sg_diversity_0p01')


# ---------------------------------------------------------------- per-draw / per-path extensions
def oracle_skill(r, cosine, finite):
    """Best skill from nonnegative rescaling along the predicted direction; None if undefined."""
    if not finite or r is None or r <= 0:
        return None
    if cosine is None:  # stationary prediction (|p| < 1e-8): rescaling cannot leave identity
        return 0.
    return max(0., cosine) ** 2


def bias_dispersion(vectors, q):
    """mean_k |p_k - q|^2/n = |m - q|^2/n + mean_k |p_k - m|^2/n (per-site mean squares, A^2)."""
    if not vectors:
        return None, None
    p = np.stack(vectors)
    m = p.mean(axis=0)
    bias2 = float(np.mean(np.sum((m - q) ** 2, axis=-1)))
    disp2 = float(np.mean(np.sum((p - m) ** 2, axis=-1)))
    return bias2, disp2


def path_extras(xs, vectors, q):
    """Extensions to fca.path_summary for one path/condition (xs = its draw rows)."""
    fin = [x for x in xs if x['finite']]
    def frac_pos(key):
        d = [x[key] for x in fin if x[key] is not None]
        return (sum(c > 0 for c in d) / len(d) if d else None), len(d), sum(c > 0 for c in d)
    out = {}
    for key, name in (('cosine', ''), ('cosine_pos', '_pos')):
        f, n, k = frac_pos(key)
        out['frac_cosine_positive' + name] = f
        out['cosine_defined' + name] = n
        out['cosine_positive_count' + name] = k
        out['best_cosine' + name] = max((x[key] for x in fin if x[key] is not None), default=None)
    for key in ('cosine_pos', 'projection_pos', 'amplitude_ratio_pos', 'oracle_skill'):
        out['mean_' + key] = fca.mean(x[key] for x in fin)
    out['stationary_count'] = sum(x['stationary'] for x in xs)
    out['best_e2'] = min((x['rmsd'] ** 2 for x in fin if x['rmsd'] is not None), default=None)
    v = [vectors[x['candidate']] for x in fin if x['candidate'] in vectors]
    out['bias2'], out['dispersion2'] = bias_dispersion(v, q)
    if v and float(np.sum(q * q)) > 0:
        m = np.stack(v).mean(axis=0)
        nm = float(np.linalg.norm(m))
        c = float(np.sum(m * q) / (nm * np.linalg.norm(q))) if nm >= STATIONARY else None
        out['prediction_mean_oracle_skill'] = oracle_skill(1., c, True)
    else:
        out['prediction_mean_oracle_skill'] = None
    sgs = {x['sg_0p01'] for x in xs if x['valid_nonpolar_0p01'] and x['sg_0p01']}
    out['sg_diversity_0p01'] = len(sgs)
    out['valid_space_groups_0p01'] = ';'.join(sorted(sgs, key=lambda s: (len(s), s)))
    return out


def ratio_parts(row, kind):
    """(numerator, denominator) of one path for an r^2-weighted ratio-of-sums metric."""
    r2 = row['reference_rms'] ** 2
    if kind == 'ros':
        return (row['mean_e2'], r2) if row['mean_e2'] is not None else None
    if kind == 'best':
        return (row['best_e2'], r2) if row['best_e2'] is not None else None
    if kind == 'oracle':
        return (r2 * row['mean_oracle_skill'], r2) if row['mean_oracle_skill'] is not None else None
    raise ValueError(kind)


def in_support(row, cutoff):
    return cutoff is None or (row['reference_rms'] > 0 if cutoff == 0 else row['reference_rms'] >= cutoff)


def ratio_value(rows, name):
    kind, cutoff = RATIO_METRICS[name]
    parts = [ratio_parts(r, kind) for r in rows if in_support(r, cutoff)]
    parts = [p for p in parts if p is not None]
    den = sum(p[1] for p in parts)
    if den <= 0:
        return None, len(parts)
    num = sum(p[0] for p in parts)
    return (num / den if kind == 'oracle' else 1 - num / den), len(parts)


def aggregate_extra(rows, draws):
    out = {}
    for name in RATIO_METRICS:
        out[name], out[name + '_paths'] = ratio_value(rows, name)
    for name in ('positive', 'cutoff_001'):  # actual skill on exactly the oracle support
        cutoff = 0. if name == 'positive' else FLOOR
        sup = [r for r in rows if in_support(r, cutoff) and r['mean_oracle_skill'] is not None]
        out[f'ros_on_oracle_support_{name}'] = ratio_value(sup, 'ros_' + ('positive' if name == 'positive' else 'cutoff_001'))[0]
    for key in ('', '_pos'):
        n = sum(r['cosine_defined' + key] for r in rows)
        out['draw_frac_cosine_positive' + key] = sum(r['cosine_positive_count' + key] for r in rows) / n if n else None
        out['cosine_defined_draws' + key] = n
        cs = np.array([d['cosine' if not key else 'cosine_pos'] for d in draws
                       if d['finite'] and d['cosine' if not key else 'cosine_pos'] is not None])
        for qn, qv in zip(('q05', 'q25', 'median', 'q75', 'q95'), (.05, .25, .5, .75, .95)):
            out[f'cosine{key}_{qn}'] = float(np.quantile(cs, qv)) if len(cs) else None
    out['stationary_draws'] = sum(r['stationary_count'] for r in rows)
    out['zero_reference_paths'] = sum(r['reference_rms'] == 0 for r in rows)
    out['oracle_undefined_paths'] = sum(r['mean_oracle_skill'] is None for r in rows)
    for k in ('mean_cosine_pos', 'mean_projection_pos', 'mean_amplitude_ratio_pos', 'mean_oracle_skill',
              'frac_cosine_positive', 'frac_cosine_positive_pos', 'best_cosine', 'best_cosine_pos', 'bias2',
              'dispersion2', 'prediction_mean_oracle_skill', 'sg_diversity_0p01'):
        out['mean_' + k if not k.startswith('mean_') else k] = fca.mean(r[k] for r in rows)
    for k in ('initial_centered_rms',):
        out['mean_draw_' + k] = fca.mean(d[k] for d in draws if d['finite'])
    return out


# ---------------------------------------------------------------- paired contrasts
def contrast(units, weights, metric, draws=BOOT_DRAWS, seed=BOOT_SEED):
    """units: {arm: {(seed, path_id): path_row}}; same unit keys are matched across arms.

    Mean metrics: mean over common units of sum_a w_a x_a. Ratio metrics: sum_a w_a M_a with
    M_a the r^2-weighted ratio of sums recomputed on the common support (all weighted arms defined).
    Bootstrap resamples whole composition/alias groups (all seeds and paths of a group together).
    """
    arms = list(weights)
    keys = sorted(set.intersection(*(set(units[a]) for a in arms)))
    ratio = metric in RATIO_METRICS
    per_group = defaultdict(lambda: np.zeros(2 + 2 * len(arms)))  # [num, den, arm nums..., arm dens...]
    n_units = 0
    for k in keys:
        rows = [units[a][k] for a in arms]
        group = rows[0]['group']
        if any(r['group'] != group for r in rows):
            raise ValueError('paired group mismatch')
        if ratio:
            kind, cutoff = RATIO_METRICS[metric]
            if not in_support(rows[0], cutoff):
                continue
            parts = [ratio_parts(r, kind) for r in rows]
            if any(p is None for p in parts):
                continue
            if any(not math.isclose(p[1], parts[0][1], rel_tol=1e-9, abs_tol=1e-12) for p in parts):
                raise ValueError('paired reference mismatch')
            den = parts[0][1]
            sign = 1. if kind == 'oracle' else -1.
            num = sign * sum(w * p[0] for w, p in zip(weights.values(), parts))
            arm_num = [p[0] for p in parts]
            arm_den = [den] * len(arms)
        else:
            vals = [r[metric] for r in rows]
            if any(v is None for v in vals):
                continue
            num, den = sum(w * v for w, v in zip(weights.values(), vals)), 1.
            arm_num, arm_den = vals, [1.] * len(arms)
        per_group[group] += np.array([num, den, *arm_num, *arm_den])
        n_units += 1
    out = dict(units=n_units, groups=len(per_group), estimate=None, ci_low=None, ci_high=None, arm_values={})
    if not per_group:
        return out
    z = np.array([per_group[g] for g in sorted(per_group)])
    if z[:, 1].sum() <= 0:
        return out
    out['estimate'] = float(z[:, 0].sum() / z[:, 1].sum())
    na = len(arms)
    for i, a in enumerate(arms):
        num, den = z[:, 2 + i].sum(), z[:, 2 + na + i].sum()
        val = num / den
        if ratio and RATIO_METRICS[metric][0] != 'oracle':
            val = 1 - val
        out['arm_values'][a] = float(val)
    if len(z) >= 2:
        idx = np.random.default_rng(seed).integers(len(z), size=(draws, len(z)))
        b = z[idx].sum(axis=1)
        ok = b[:, 1] > 0
        est = b[ok, 0] / b[ok, 1]
        out['ci_low'], out['ci_high'] = map(float, np.quantile(est, [.025, .975]))
    return out


def contrast_table(path_rows, names, conditions, metrics):
    """Rows for pooled (3 seeds), per-seed and per-fold scopes and distortion bands."""
    units = defaultdict(dict)
    for r in path_rows:
        units[(r['arm'], r['condition'])][(r['seed'], r['path_id'])] = r
    out = []
    for name in names:
        weights, label, meaning = CONTRASTS[name]
        for cond in conditions:
            if any(cond not in ARM_CONDITIONS[a] for a in weights):
                continue
            for band in ('all',) + BANDS:
                for scope, sel in [('pooled_seeds', None)] + [(f'seed_{s}', ('seed', s)) for s in SEEDS] + \
                                  [(f, ('fold', f)) for f in FOLDS]:
                    def keep(r):
                        return (band == 'all' or r['band'] == band) and (
                            sel is None or (r['seed'] if sel[0] == 'seed' else r['fold']) == sel[1])
                    u = {a: {k: r for k, r in units[(a, cond)].items() if keep(r)} for a in weights}
                    for metric in metrics:
                        res = contrast(u, weights, metric)
                        row = dict(contrast=name, definition=label, meaning=meaning,
                                   sign='positive = first arm(s) of the definition higher', condition=cond,
                                   scope=scope, band=band, metric=metric,
                                   kind='ratio_of_sums' if metric in RATIO_METRICS else 'mean_over_paired_units',
                                   estimate=res['estimate'], ci_low=res['ci_low'], ci_high=res['ci_high'],
                                   paired_units=res['units'], groups=res['groups'],
                                   arm_values=json.dumps(res['arm_values'], sort_keys=True))
                        out.append(row)
    # seed variability of pooled estimates (training seeds are not independent materials)
    by = defaultdict(dict)
    for r in out:
        if r['scope'].startswith('seed_'):
            by[(r['contrast'], r['condition'], r['band'], r['metric'])][r['scope']] = r['estimate']
    for r in out:
        if r['scope'] == 'pooled_seeds':
            s = [v for v in by[(r['contrast'], r['condition'], r['band'], r['metric'])].values() if v is not None]
            r['seed_estimates'] = json.dumps(s)
            r['seed_sd'] = float(np.std(s, ddof=1)) if len(s) > 1 else None
            r['seed_sign_agreement'] = (all(x > 0 for x in s) or all(x < 0 for x in s)) if s else None
    return out


# ---------------------------------------------------------------- run audit (adapted from fca.audit_run)
def audit_run(d, arm, fold, seed, fm, table, raw, hashes, fit, maxima, smoke=False):
    """smoke=True accepts a --limit-paths run (prefix of the outer fold) for pipeline testing only."""
    proto = fca.load(d / 'protocol.json')
    label = f'{arm}_{fold}_s{seed}'
    conditions = list(ARM_CONDITIONS[arm])
    fca.require(bool(proto['smoke']) == smoke and proto['steps'] == 64 and proto['candidates'] == 10 and proto['seed'] == 42
                and proto['solver'] == 'euler' and proto['cap_factor'] == 5 and proto['cap_floor'] == .01
                and proto['strain_limit'] == .30 and proto['save_history'], f'{label}: generation protocol')
    fca.require(proto['conditions'] == {k: CONDITIONS[k] for k in conditions}, f'{label}: conditions')
    fca.require(proto['paths_sha256'] == hashes['paths'] and proto['path_table_sha256'] == hashes['table']
                and proto['fold_manifest_sha256'] == hashes['folds'], f'{label}: input hash')
    fca.require(proto['symprecs'] == [.001, .01, .05, .1] and proto['primary_symprec'] == .01, 'symmetry tolerances')
    prov = proto['checkpoint_provenance']
    fca.require(proto['role'] == 'held_out' and proto['fold'] == fold and proto['fold_model'] == 'D'
                and prov['mode'] == 'fixed_budget' and prov['fold'] == fold and prov['seed'] == seed
                and prov['fold_manifest_sha256'] == hashes['folds']
                and proto['checkpoint_sha256'] == fit['checkpoint_sha256'] and proto['epoch'] == fit['epochs'],
                f'{label}: checkpoint mismatch')
    fca.require(math.isclose(proto['settings']['noise_scale'], ARM_SPEC[arm][2])
                and prov.get('path_kind', 'archive') == ARM_SPEC[arm][1], f'{label}: arm identity')
    spec = fm['folds'][fold]
    train, outer = set(spec['cohorts']['D']['train']), set(spec['outer_evaluation'])
    full_outer = outer
    fca.require(set(proto['leakage']['cfm_training_paths']) == train and set(proto['leakage']['outer_paths']) == full_outer
                and not train & full_outer and not proto['leakage']['historical_test_in_population'], f'{label}: leakage')
    ids = proto['selected_path_ids']
    if smoke:
        fca.require(set(ids) <= outer and len(set(ids)) == len(ids), f'{label}: smoke membership')
        outer = set(ids)
    fca.require(len(ids) == len(outer) and set(ids) == outer, f'{label}: path membership')
    draws, refs, uniq = (fca.records(d / n) for n in ('draws.csv', 'references.csv', 'uniqueness.csv'))
    refmap = {r['path_id']: r for r in refs}
    umap = {(r['path_id'], r['condition']): r for r in uniq}
    fca.require(len(refmap) == len(refs) == len(outer) and set(refmap) == outer, 'reference coverage')
    fca.require(len(umap) == len(uniq) == len(outer) * len(conditions), 'uniqueness coverage')
    by = fca.groups_of(draws, ('path_id',))
    fca.require({p for p, in by} == outer and {x.stem for x in (d / 'states').glob('*.npz')} == outer, 'coverage')
    run_draws, run_paths, states = [], [], []
    for pid in ids:
        meta, ref, rows = table[pid], refmap[pid], by[pid, ]
        keys = [(r['condition'], int(r['candidate'])) for r in rows]
        expected_keys = {(c, k) for c in conditions for k in range(1, 2 if c == 'N0' else 11)}
        fca.require(len(keys) == len(expected_keys) and set(keys) == expected_keys, f'{label}/{pid}: draw keys')
        file = d / 'states' / f'{pid}.npz'
        states.append(dict(run=label, path_id=pid, bytes=file.stat().st_size, sha256=fca.digest(file)))
        with np.load(file, allow_pickle=False) as z:
            fca.require(str(z['path_id']) == pid, 'NPZ path ID')
            fca.require(list(zip(z['condition'].tolist(), z['candidate'].tolist())) == keys, 'NPZ draw order')
            fca.require(np.array_equal(z['seed'], [int(r['seed']) for r in rows]), 'NPZ seed')
            fca.require(np.array_equal(z['finite'], [fca.flag(r['finite']) for r in rows]), 'NPZ finite')
            source = raw[pid]
            for key, value in (('z', source['z']), ('polar_frac', source['frac'][0]),
                               ('polar_lattice', source['lattice'][0]), ('target_frac', source['frac'][-1]),
                               ('target_lattice', source['lattice'][-1])):
                fca.require(np.array_equal(z[key], value), f'{pid}: {key} differs from raw archive')
            lat = z['polar_lattice'].astype(float)
            tu, te = z['target_offset'].astype(float), z['target_strain'].astype(float)
            fca.require(np.allclose(tu, fca.centered(z['target_frac'] - z['polar_frac']), atol=2e-6, rtol=2e-5),
                        'target offset')
            independent_te = fca.strain_from_lattices(lat, z['target_lattice'])
            fca.close(0., float(np.linalg.norm(te - independent_te)), 'target_log_strain_norm_error', maxima, pid)
            fca.close(float(meta['endpoint_rms']), fca.rms(fca.centered(tu) @ lat), 'reference_rms', maxima, pid)
            q = fca.centered(tu) @ lat
            u, e, frac, cell, xi = (z[k].astype(float) for k in ('offset', 'strain', 'frac', 'lattice', 'initial_noise'))
            hu, he = z['history_offset'], z['history_strain']
            fca.require(hu.shape == (len(rows), 65, len(z['z']), 3) and he.shape == (len(rows), 65, 3, 3)
                        and np.array_equal(z['time_grid'], np.arange(65) / 64), 'history shape/time grid')
            vectors = defaultdict(dict)
            for i, r in enumerate(rows):
                c, k = keys[i]
                ctx = f'{label}/{pid}/{c}/{k}'
                fca.require(r['group'] == meta['group'] and r['band'] == meta['band'], 'draw labels')
                s = int.from_bytes(hashlib.sha256(f'42:{pid}:{k-1}'.encode()).digest()[:8], 'big') % (2 ** 63)
                fca.require(int(r['seed']) == s, 'Gaussian seed mismatch')
                fca.require([fca.number(r['noise_scale']), fca.number(r['noise_floor'])] == CONDITIONS[c], 'condition')
                finite = fca.flag(r['finite'])
                x = dict(run=label, job='EXT', arm=arm, model=arm, seed=seed, fold=fold, role='held_out',
                         population='held_out', path_id=pid, group=meta['group'], band=meta['band'], condition=c,
                         candidate=k, draw_seed=s, reference_rms=fca.rms(q), finite=finite)
                for key in fca.METRICS:
                    x[key] = fca.number(r.get(key))
                x.update(cosine_pos=None, projection_pos=None, amplitude_ratio_pos=None, stationary=False)
                if finite:
                    fca.require(all(np.isfinite(a[i]).all() for a in (u, e, frac, cell, xi)), f'{ctx}: invalid state')
                    expected_cell = fca.lattice_from_strain(lat, e[i])
                    maxima['generated_lattice_max_component_error_A'] = max(
                        maxima.get('generated_lattice_max_component_error_A', 0.),
                        float(np.max(np.abs(cell[i] - expected_cell))))
                    fca.require(np.allclose(cell[i], expected_cell, rtol=2e-4, atol=2e-5), 'lattice vs U/E state')
                    pe = frac[i] - (z['polar_frac'] + u[i])
                    pe -= np.round(pe)
                    fca.close(0., float(np.max(np.abs(pe))), 'generated_fractional_periodic_error', maxima, ctx)
                    calc, v = fca.endpoint(u[i], e[i], tu, independent_te, lat)
                    for key in ('rmsd', 'strain_error', 'predicted_rms', 'predicted_dmax', 'reference_rms'):
                        fca.close(fca.number(r.get(key)), calc[key], key, maxima, ctx)
                        fca.require(fca.number(r.get(key)) is not None, f'{ctx}: missing {key}')
                    for key in ('relative_rmsd', 'amplitude_ratio', 'projection', 'transverse', 'cosine'):
                        fca.close(fca.number(r.get(key)), calc.get(key), key, maxima, ctx)
                    fca.close(fca.number(r['initial_centered_rms']), fca.rms(xi[i] @ lat), 'initial_centered_rms',
                              maxima, ctx)
                    for key in ('draw_skill_positive', 'longitudinal2', 'transverse2'):
                        x[key] = calc.get(key)
                    x['rmsd'], x['reference_rms'] = calc['rmsd'], calc['reference_rms']
                    x['cosine_pos'] = calc.get('cosine')
                    x['projection_pos'] = calc.get('projection')
                    x['amplitude_ratio_pos'] = calc.get('amplitude_ratio')
                    x['stationary'] = calc['predicted_rms'] < STATIONARY
                    vectors[c][k] = v
                    fca.require(np.max(np.abs(fca.centered(u[i]) - u[i])) < 2e-5, 'translation gauge')
                    fca.require(np.isfinite(hu[i]).all() and np.isfinite(he[i]).all()
                                and np.array_equal(hu[i, -1], u[i]) and np.array_equal(he[i, -1], e[i]), 'history endpoint')
                    if c == 'N0':
                        fca.require(np.max(np.abs(xi[i])) == 0, 'N0 nonzero noise')
                else:
                    fca.require(fca.number(r['rmsd']) is None, 'failed draw has RMSD')
                x['oracle_skill'] = oracle_skill(x['reference_rms'], x['cosine_pos'], finite)
                x['geometry_valid'] = fca.flag(r['geometry_valid'])
                x['initial_cap_hit'] = fca.flag(r['initial_cap_hit'])
                x['cap_hit'] = bool(fca.number(r['cap_hits']) or 0)
                x['strain_cap_hit'] = bool(fca.number(r['strain_cap_hits']) or 0)
                for key in ('matches_reference_scaled', 'matches_reference_unscaled'):
                    x[key] = fca.flag(r[key])
                for tag in TAGS:
                    inp, rp = fca.flag(ref['input_polar_' + tag]), fca.flag(ref['reference_polar_' + tag])
                    x['input_polar_' + tag], x['reference_polar_' + tag] = inp, rp
                    npolar = fca.flag(r['polar_' + tag]) is False
                    valid = bool(finite and x['geometry_valid'] and npolar and inp is True)
                    fca.require(valid == fca.flag(r['valid_nonpolar_' + tag]), f'{ctx}: validity flag')
                    x['valid_nonpolar_' + tag] = valid
                    x['nonpolar_geometry_' + tag] = bool(finite and x['geometry_valid'] and npolar)
                    x['centrosymmetric_valid_' + tag] = bool(valid and fca.flag(r['centrosymmetric_' + tag]))
                    x['symmetry_failed_' + tag] = bool(r['symmetry_error_' + tag])
                    x['sg_' + tag], x['pg_' + tag] = r['sg_' + tag], r['pg_' + tag]
                    x['reference_sg_' + tag] = ref['reference_sg_' + tag]
                    for key in ('same_sg_as_reference', 'full_recovery', 'reference_distinct_nonpolar'):
                        x[key + '_' + tag] = fca.flag(r[key + '_' + tag])
                    same = (r['sg_' + tag] == ref['reference_sg_' + tag]
                            if r['sg_' + tag] and ref['reference_sg_' + tag] else None)
                    fca.require(x['same_sg_as_reference_' + tag] == same, 'space group recovery flag')
                    recovered = bool(x['geometry_valid'] and same is True and x['matches_reference_scaled'] is True)
                    fca.require(x['full_recovery_' + tag] == recovered and
                                x['reference_distinct_nonpolar_' + tag] == bool(valid and not recovered), 'recovery flags')
                run_draws.append(x)
            by_key = {key: i for i, key in enumerate(keys)}
            if 'N1' in conditions:  # common standard normals: N1 noise is exactly half of N2 (same floor)
                for k in range(1, 11):
                    j, h = by_key['N1', k], by_key['N2', k]
                    if fca.flag(rows[j]['finite']) and fca.flag(rows[h]['finite']):
                        fca.require(np.allclose(xi[j], .5 * xi[h], atol=2e-6, rtol=2e-5), 'paired Gaussian noise mismatch')
            for c in conditions:
                xs = [x for x in run_draws[-len(rows):] if x['condition'] == c]
                ur = umap[pid, c]
                fca.require(int(ur['computed_draws']) == len(xs) and int(ur['finite']) == sum(x['finite'] for x in xs)
                            and int(ur['geometry_valid']) == sum(x['geometry_valid'] for x in xs), 'uniqueness totals')
                for tag in TAGS:
                    fca.require(int(ur['valid_nonpolar_' + tag]) == sum(x['valid_nonpolar_' + tag] for x in xs),
                                'valid count mismatch')
                ps = fca.path_summary(xs, ur, vectors[c])
                ps.update(arm=arm, seed=seed, **path_extras(xs, vectors[c], q))
                run_paths.append(ps)
    summary = fca.load(d / 'run_summary.json')
    fca.require(summary['paths'] == len(outer) and summary['draws'] == len(run_draws)
                and summary['finite'] == sum(x['finite'] for x in run_draws)
                and summary['valid_nonpolar_primary'] == sum(x['valid_nonpolar_0p01'] for x in run_draws), 'run totals')
    inv = dict(run=label, arm=arm, fold=fold, seed=seed, directory=str(d.resolve()),
               checkpoint_sha256=proto['checkpoint_sha256'], checkpoint_epoch=proto['epoch'], paths=len(outer),
               draws=len(run_draws), finite=summary['finite'], wall_seconds=summary['wall_seconds'],
               conditions=conditions, source_hashes={n: fca.digest(d / n) for n in
                                                     ('protocol.json', 'draws.csv', 'references.csv', 'uniqueness.csv',
                                                      'run_summary.json')})
    return run_draws, run_paths, inv, states


# ---------------------------------------------------------------- summaries
def summarize(paths, draws):
    dindex = defaultdict(list)
    for x in draws:
        dindex[(x['arm'], x['seed'], x['fold'], x['condition'])].append(x)
    out = []
    for arm in ARMS:
        for cond in ARM_CONDITIONS[arm]:
            for seed_sel in SEEDS + ('all',):
                for fold_sel in FOLDS + ('all',):
                    rs = [r for r in paths if r['arm'] == arm and r['condition'] == cond and
                          (seed_sel == 'all' or r['seed'] == seed_sel) and (fold_sel == 'all' or r['fold'] == fold_sel)]
                    ds = [x for s in SEEDS for f in FOLDS if (seed_sel == 'all' or s == seed_sel)
                          and (fold_sel == 'all' or f == fold_sel) for x in dindex[(arm, s, f, cond)]]
                    for band in ('all',) + BANDS:
                        xs = [r for r in rs if band == 'all' or r['band'] == band]
                        dx = [x for x in ds if band == 'all' or x['band'] == band]
                        if xs:
                            agg, ext = fca.aggregate(xs), aggregate_extra(xs, dx)
                            for k in set(agg) & set(ext):  # ros_* recomputed here must equal fca.ros
                                fca.require(agg[k] == ext[k] or (agg[k] is not None and ext[k] is not None and
                                            math.isclose(agg[k], ext[k], rel_tol=1e-12, abs_tol=1e-15)), f'{k} differs')
                            agg.update(ext)
                            out.append(dict(arm=arm, data=ARM_SPEC[arm][0], path_kind=ARM_SPEC[arm][1],
                                            training_alpha=ARM_SPEC[arm][2], condition=cond,
                                            inference_alpha=CONDITIONS[cond][0], candidates_per_path=1 if cond == 'N0' else 10,
                                            seed=seed_sel, fold=fold_sel, band=band,
                                            unit_note='path rows = paths x seeds when seed=all',
                                            **agg))
    return out


ORACLE_COLUMNS = ('paths', 'ros_all', 'ros_positive', 'ros_positive_paths', 'oracle_ros_positive',
                  'oracle_ros_positive_paths', 'ros_on_oracle_support_positive', 'ros_cutoff_001',
                  'ros_cutoff_001_paths', 'oracle_ros_cutoff_001', 'oracle_ros_cutoff_001_paths',
                  'ros_on_oracle_support_cutoff_001', 'zero_reference_paths', 'near_zero_paths', 'stationary_draws',
                  'oracle_undefined_paths', 'mean_oracle_skill', 'mean_prediction_mean_oracle_skill')
STOCH_COLUMNS = ('paths', 'groups', 'attempts', 'finite_rate', 'mean_rmsd', 'best_rmsd', 'ros_all', 'best_of_k_ros_all',
                 'mean_cosine', 'mean_best_cosine', 'draw_frac_cosine_positive', 'mean_bias2', 'mean_dispersion2',
                 'diversity', 'oracle_ros_positive', 'mean_prediction_mean_oracle_skill', 'mean_draw_initial_centered_rms',
                 'unique_valid_nonpolar_scaled', 'unique_reference_distinct_scaled', 'mean_sg_diversity_0p01',
                 'valid_nonpolar_0p01_draw_rate', 'reference_distinct_nonpolar_0p01_draw_rate',
                 'full_recovery_0p01_draw_rate', 'path_success_0p01', 'path_success_given_polar_0p01')


def parse_run_dir(name):
    """'I4_fold_2_s43_held_out' -> ('I4', 'fold_2', 43)."""
    base = name[:-len('_held_out')] if name.endswith('_held_out') else name
    arm, rest = base.split('_', 1)
    fold, seed = rest.rsplit('_s', 1)
    if arm not in ARMS or fold not in FOLDS or int(seed) not in SEEDS:
        raise ValueError('unexpected run name ' + name)
    return arm, fold, int(seed)


def noise_table(noise_rows):
    out = []
    keyed = defaultdict(list)
    for r in noise_rows:
        arm, seed = parse_run_dir(r['run'])[0], parse_run_dir(r['run'])[2]
        keyed[(arm, r['condition'], seed)].append(r)
        keyed[(arm, r['condition'], 'all')].append(r)
    for (arm, cond, seed), rs in sorted(keyed.items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1], str(kv[0][2]))):
        fin = [r for r in rs if r['finite'] == 'True']
        def col(k):
            return [float(r[k]) for r in fin if r[k] not in ('', 'None')]
        row = dict(arm=arm, condition=cond, inference_alpha=CONDITIONS[cond][0], seed=seed, draws=len(rs), finite=len(fin))
        for k in ('initial_centered_rms', 'sigma_mean', 'sigma_min', 'sigma_max', 'learned_rms_mean'):
            v = col(k)
            row[k + '_mean'] = float(np.mean(v)) if v else None
            row[k + '_median'] = float(np.median(v)) if v else None
        row['max_initial_noise_reproduction_error'] = max(col('initial_noise_max_abs_diff') or [0.])
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gen-root', type=Path, required=True, help='runs/gen (54 <arm>_<fold>_s<seed>_held_out dirs)')
    p.add_argument('--fits-root', type=Path, required=True)
    p.add_argument('--verify', type=Path, required=True, help='verify_generation_draws output directory (full)')
    p.add_argument('--folds', type=Path, default=fca.BASE / 'grouped_3fold/grouped_3fold_splits.json')
    p.add_argument('--path-table', type=Path, default=fca.BASE / 'path_table.csv')
    p.add_argument('--paths', type=Path, default=Path('data/generated/stage1/smidt_full/trajectories.json'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true', help='pipeline test on --limit-paths runs; not a result')
    a = p.parse_args()
    fca.require(not a.out.exists(), 'output already exists; use a new directory')
    hashes = dict(paths=fca.digest(a.paths), table=fca.digest(a.path_table), folds=fca.digest(a.folds))
    fm = fca.load(a.folds)
    table = {r['path_id']: r for r in fca.records(a.path_table)}
    raw = {r['path_id']: r for r in fca.load(a.paths)['trajectories']}
    verify = fca.load(a.verify / 'draw_verification.json')
    with gzip.open(a.verify / 'draw_noise.csv.gz', 'rt', encoding='utf-8', newline='') as fh:
        noise_rows = list(csv.DictReader(fh))
    maxima, draws, paths, inventory, states = {}, [], [], [], []
    for arm in ARMS:
        for fold in FOLDS:
            for seed in SEEDS:
                name = f'{arm}_{fold}_s{seed}'
                if a.smoke and not (a.gen_root / f'{name}_held_out').is_dir():
                    continue
                fd = a.fits_root / name
                ts = fca.load(fd / 'training_summary.json')
                fit = dict(checkpoint_sha256=fca.digest(fd / 'last.pt'), epochs=ts['epochs'])
                dr, pr, inv, st = audit_run(a.gen_root / f'{name}_held_out', arm, fold, seed, fm, table, raw, hashes,
                                            fit, maxima, smoke=a.smoke)
                draws += dr; paths += pr; inventory.append(inv); states += st
                print(name, len(dr), flush=True)
    n0 = sum(x['condition'] == 'N0' for x in draws)
    nk = sum(x['condition'] in ('N1', 'N2') for x in draws)
    checks = dict(
        runs=len(inventory) == 54,
        n0_generations=n0 == EXPECTED_DRAWS['N0'], n1_n2_generations=nk == EXPECTED_DRAWS['N1+N2'],
        oof_coverage_each_arm_seed_condition=all(
            len({r['path_id'] for r in paths if r['arm'] == arm and r['seed'] == s and r['condition'] == c}) == 178
            for arm in ARMS for s in SEEDS for c in ARM_CONDITIONS[arm]),
        oof_groups=len({r['group'] for r in paths}) == 125,
        draw_verification_passed=bool(verify['passed']),
        common_random_numbers=bool(verify['common_random_numbers']['all_identical_across_runs_and_conditions']),
        verified_runs=len(verify['runs']) == 54)
    if a.smoke:
        checks = dict(smoke_run_not_a_result=False, **checks)
    a.out.mkdir(parents=True)
    fca.write_csv(a.out / 'draw_metrics.csv.gz', draws)
    fca.write_csv(a.out / 'path_metrics.csv.gz', paths)
    fca.write_csv(a.out / 'state_inventory.csv.gz', states)
    summary = summarize(paths, draws)
    fca.write_csv(a.out / 'summary.csv', summary)
    fca.write_csv(a.out / 'oracle_skill.csv', [
        {k: r[k] for k in ('arm', 'condition', 'seed', 'fold', 'band') + ORACLE_COLUMNS} for r in summary])
    fca.write_csv(a.out / 'stochastic_exploration.csv', [
        {k: r[k] for k in ('arm', 'condition', 'inference_alpha', 'candidates_per_path', 'seed', 'fold', 'band') + STOCH_COLUMNS}
        for r in summary if r['arm'] in STOCHASTIC])
    fca.write_csv(a.out / 'initial_noise_summary.csv', noise_table(noise_rows))
    metrics = MEAN_METRICS + tuple(RATIO_METRICS)
    fca.write_csv(a.out / 'factorial_effects.csv', contrast_table(paths, list(CONTRASTS), ('N0',), metrics))
    fca.write_csv(a.out / 'paired_comparisons.csv', contrast_table(
        paths, STOCHASTIC_CONTRASTS, ('N1', 'N2'), metrics + STOCHASTIC_MEAN_METRICS))
    fca.write_json(a.out / 'run_inventory.json', dict(schema='stage1_extension_generation_inventory/v1', runs=inventory))
    fca.write_json(a.out / 'draw_verification.json', verify)
    report = dict(
        schema='stage1_extension_direction_integrity/v1', passed=all(checks.values()), checks=checks,
        counts=dict(N0=n0, N1_plus_N2=nk, total=len(draws), finite=sum(x['finite'] for x in draws),
                    path_rows=len(paths), states=len(states)),
        input_sha256=hashes, max_recompute_differences=maxima,
        c2_seed42_vs_final_model_D_generation=verify.get('comparisons'),
        definitions=dict(
            primary_symprec=.01, symprec_sensitivity=[.001, .05, .1],
            direction_support=('stored cosine/projection/amplitude_ratio: historical support r >= 0.01 A; '
                               '*_pos: independent float64 recompute for every r > 0; cosine undefined if |p| < 1e-8 '
                               '(stationary, counted in stationary_draws)'),
            oracle=('per draw max(0, cos)^2 with cos = cosine_pos; 0 for a stationary prediction; undefined for r = 0 '
                    'or failed draws; path value = mean over finite draws; aggregate = sum r^2 * path value / sum r^2 '
                    'on support r > 0 (oracle_ros_positive) or r >= 0.01 (oracle_ros_cutoff_001); '
                    'ros_on_oracle_support_* is the actual ratio-of-sums skill on exactly the same paths'),
            ros='final_campaign_analysis.ros: 1 - sum mean_k e^2 / sum r^2 over finite draws; all / positive / 0.01 support',
            best_of_k='per path minimum e^2 over finite candidates; ratio of sums as ros',
            bias_dispersion='mean_k e^2 = bias2 + dispersion2 (per-site mean squares in A^2) about the candidate mean',
            validity='all attempted candidates are the denominator of *_draw_rate and *_rate; failed draws count as invalid',
            contrasts=('matched (training seed, outer path) units; mean metrics averaged over units; ratio metrics '
                       'recomputed per arm on the common support; 95% percentile bootstrap over composition/alias '
                       'groups (2000, seed 42), conditional on the fitted models; seed variability reported separately '
                       '(seed_estimates, seed_sd); units are not independent materials'),
            not_claimed=('N0 (K=1) versus N1/N2 (K=10) best-of-K differences do not isolate the effect of noise; '
                         'oracle skill is not a deployable refinement; space-group classification alone does not '
                         'validate a physical parent; Ricci is training-only (no Ricci held-out result)')))
    fca.write_json(a.out / 'INTEGRITY_REPORT.json', report)
    print(json.dumps(dict(passed=report['passed'], checks=checks, counts=report['counts']), indent=1))


if __name__ == '__main__':
    main()
