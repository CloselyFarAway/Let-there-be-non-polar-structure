"""Read-only postprocessing of the frozen Stage 1 Job A/B campaign.

No model loading, fitting, rollout, or symmetry reclassification. Recompute
coordinate metrics independently from saved NPZ endpoints; check the recorded
crystallographic flags and counts. Publish only compact scalar results and
provenance. Requires NumPy and the standard library.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

FOLDS = ('fold_1', 'fold_2', 'fold_3')
MODELS = 'ABCD'
BANDS = ('low', 'medium', 'high')
TAGS = ('0p001', '0p01', '0p05', '0p1')
CONDITIONS = {'N0': [0., .01], 'N1': [.125, .01], 'N2': [.25, .01],
              'N3': [.5, .01], 'N4': [.25, 0.]}
FLOOR = .01
BASE = Path('trajectory_audit_results')
METRICS = ('rmsd', 'strain_error', 'predicted_rms', 'predicted_dmax',
           'relative_rmsd', 'amplitude_ratio', 'projection', 'transverse', 'cosine',
           'longitudinal2', 'transverse2', 'initial_centered_rms', 'draw_skill_positive')
RATES = ('finite', 'geometry_valid', 'initial_cap_hit', 'cap_hit', 'strain_cap_hit',
         'matches_reference_scaled', 'matches_reference_unscaled') + tuple(
             f'{key}_{tag}' for tag in TAGS for key in
             ('valid_nonpolar', 'nonpolar_geometry', 'centrosymmetric_valid',
              'same_sg_as_reference', 'full_recovery', 'reference_distinct_nonpolar',
              'symmetry_failed'))
UNIQUE = ('unique_valid_nonpolar_scaled', 'unique_valid_nonpolar_unscaled',
          'unique_reference_distinct_scaled')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def records(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def number(v):
    if v in (None, ''):
        return None
    x = float(v)
    require(math.isfinite(x), f'nonfinite scalar: {v}')
    return x


def flag(v):
    if v in (None, ''):
        return None
    require(v in (True, False, 'True', 'False', '0', '1'), f'bad bool: {v}')
    return v in (True, 'True', '1')


def mean(values):
    xs = [x for x in values if x is not None]
    return sum(xs)/len(xs) if xs else None


def write_json(path, x):
    path.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def centered(x):
    return x-x.mean(axis=-2, keepdims=True)


def rms(x):
    return float(np.sqrt(np.mean(np.sum(x*x, axis=-1))))


def lattice_from_strain(lattice, strain):
    c = np.linalg.cholesky(lattice@lattice.T)
    values, vectors = np.linalg.eigh((strain+strain.T)/2)
    exp_e = (vectors*np.exp(values))@vectors.T
    return c@exp_e@np.linalg.solve(c,lattice)


def strain_from_lattices(lattice, target):
    c = np.linalg.cholesky(lattice@lattice.T)
    x = np.linalg.solve(c,target)
    values, vectors = np.linalg.eigh(x@x.T)
    require(np.all(values>0), 'nonpositive reference stretch')
    return (vectors*(.5*np.log(values)))@vectors.T


def endpoint(u, e, target_u, target_e, lattice):
    """Independent float64 endpoint metrics in the polar-reference chart."""
    p, q = centered(u)@lattice, centered(target_u)@lattice
    r, a, err = rms(q), rms(p), rms(p-q)
    out = dict(reference_rms=r, rmsd=err, predicted_rms=a,
               predicted_dmax=float(np.linalg.norm(p, axis=-1).max()),
               strain_error=float(np.linalg.norm(e-target_e)))
    if r > 0:
        proj = float(np.sum(p*q)/np.sum(q*q))
        trans = rms(p-proj*q)/r
        out['draw_skill_positive'] = 1-(err/r)**2
        out.update(relative_rmsd=err/r, amplitude_ratio=a/r, projection=proj,
                   transverse=trans, longitudinal2=(proj-1)**2, transverse2=trans**2,
                   cosine=float(np.clip(np.sum(p*q)/(np.linalg.norm(p)*np.linalg.norm(q)), -1, 1))
                   if a >= 1e-8 else None)
    return out, p


def ros(rows, cutoff=None):
    # All finite-covered paths enter the full ratio, even if r=0; no per-path division.
    # Positive-only and historical .01 A variants are explicit sensitivity analyses.
    xs = [r for r in rows if r['mean_e2'] is not None and
          (cutoff is None or (r['reference_rms'] > 0 if cutoff == 0 else r['reference_rms'] >= cutoff))]
    den = sum(r['reference_rms']**2 for r in xs)
    return (1-sum(r['mean_e2'] for r in xs)/den if den > 0 else None, len(xs), den)


def close(stored, computed, key, maxima, context):
    if stored is None or computed is None:
        return
    d = abs(stored-computed)
    maxima[key] = max(maxima.get(key, 0.), d)
    # Saved states/model calculations are float32; independent recompute is float64.
    require(math.isclose(stored, computed, rel_tol=2e-4, abs_tol=2e-5),
            f'{context}: {key} mismatch {stored} vs {computed}')


def groups_of(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def path_summary(rows, uniq, vectors):
    first = rows[0]
    out = {k: first[k] for k in ('run', 'job', 'fold', 'model', 'role', 'population',
                                 'path_id', 'group', 'band', 'condition', 'reference_rms')}
    out.update(attempts=len(rows), finite_count=sum(r['finite'] for r in rows),
               mean_e2=mean(r['rmsd']**2 for r in rows if r['rmsd'] is not None),
               best_rmsd=min((r['rmsd'] for r in rows if r['rmsd'] is not None), default=None))
    for k in METRICS:
        out['mean_'+k] = mean(r.get(k) for r in rows)
    for k in RATES:
        out[k+'_count'] = sum(r.get(k) is True for r in rows)
        out[k+'_rate'] = out[k+'_count']/len(rows)
    for tag in TAGS:
        out['input_polar_'+tag] = first['input_polar_'+tag]
        out['reference_polar_'+tag] = first['reference_polar_'+tag]
        out['any_valid_'+tag] = int(out['valid_nonpolar_'+tag+'_count'] > 0)
    v = [vectors[r['candidate']] for r in rows if r['finite']]
    out['diversity'] = (mean(rms(a-b) for a, b in itertools.combinations(v, 2))
                        if len(v) > 1 else 0. if len(v) == 1 and first['condition']=='N0' else None)
    for k in UNIQUE:
        out[k] = int(uniq[k])
    require(0 <= out['unique_valid_nonpolar_scaled'] <= out['valid_nonpolar_0p01_count'],
            'invalid uniqueness count')
    return out


def aggregate(rows):
    n = len(rows)
    attempts = sum(r['attempts'] for r in rows)
    finite = sum(r['finite_count'] for r in rows)
    out = dict(paths=n, groups=len({r['group'] for r in rows}), attempts=attempts,
               finite=finite, finite_rate=finite/attempts,
               all_failed_paths=sum(r['finite_count']==0 for r in rows),
               near_zero_paths=sum(r['reference_rms']<FLOOR for r in rows))
    for k, cut in (('all', None), ('positive', 0.), ('cutoff_001', FLOOR)):
        s, count, den = ros(rows, cut)
        out.update({f'ros_{k}': s, f'ros_{k}_paths': count, f'ros_{k}_denominator_A2': den})
    for k in ('mean_rmsd', 'best_rmsd', 'mean_strain_error', 'mean_relative_rmsd',
              'mean_amplitude_ratio', 'mean_projection', 'mean_cosine',
              'mean_longitudinal2', 'mean_transverse2', 'diversity', *UNIQUE):
        out[k] = mean(r[k] for r in rows)
    out['path_macro_skill_positive'] = mean(r['mean_draw_skill_positive'] for r in rows)
    group_rows = groups_of(rows, ('group',))
    out['group_macro_ros_all'] = mean(ros(x)[0] for x in group_rows.values())
    out['group_macro_rmsd'] = mean(mean(r['mean_rmsd'] for r in x) for x in group_rows.values())
    band_rows = groups_of(rows, ('band',))
    out['balanced_ros_all'] = mean(ros(x)[0] for x in band_rows.values()) if len(band_rows)==3 else None
    out['balanced_rmsd'] = mean(mean(r['mean_rmsd'] for r in x) for x in band_rows.values()) if len(band_rows)==3 else None
    for k in RATES:
        out[k+'_draw_rate'] = sum(r[k+'_count'] for r in rows)/attempts
        out[k+'_path_macro'] = mean(r[k+'_rate'] for r in rows)
    for tag in TAGS:
        eligible = [r for r in rows if r['input_polar_'+tag] is True]
        out['eligible_input_paths_'+tag] = len(eligible)
        out['valid_nonpolar_given_polar_'+tag] = (
            sum(r['valid_nonpolar_'+tag+'_count'] for r in eligible)/sum(r['attempts'] for r in eligible)
            if eligible else None)
        out['path_success_'+tag] = mean(r['any_valid_'+tag] for r in rows)
        out['path_success_given_polar_'+tag] = mean(r['any_valid_'+tag] for r in eligible)
    return out


def paired(left, right, draws=2000, seed=42):
    """Paired path-macro differences; bootstrap whole composition groups."""
    l, r = ({x['path_id']: x for x in xs} for xs in (left, right))
    require(len(l)==len(left) and len(r)==len(right) and l.keys()==r.keys(), 'unmatched paired paths')
    out = []
    for metric in ('mean_rmsd', 'best_rmsd', 'mean_strain_error', 'mean_projection',
                   'mean_longitudinal2', 'mean_transverse2', 'diversity',
                   'valid_nonpolar_0p01_rate', 'any_valid_0p01', 'unique_valid_nonpolar_scaled'):
        ds = defaultdict(list)
        for p in sorted(l):
            a, b = l[p], r[p]
            require(a['group']==b['group'], 'paired group mismatch')
            if a[metric] is not None and b[metric] is not None:
                ds[a['group']].append(a[metric]-b[metric])
        sizes = np.array([len(ds[g]) for g in sorted(ds)])
        sums = np.array([sum(ds[g]) for g in sorted(ds)])
        val = float(sums.sum()/sizes.sum()) if len(sizes) else None
        lo = hi = None
        if len(sizes) >= 2:
            rng = np.random.default_rng(seed)
            idx = rng.integers(len(sizes), size=(draws, len(sizes)))
            boot = sums[idx].sum(axis=1)/sizes[idx].sum(axis=1)
            lo, hi = map(float, np.quantile(boot, [.025, .975]))
        out.append(dict(metric=metric, delta_left_minus_right=val, ci_low=lo, ci_high=hi,
                        paired_paths=int(sizes.sum()), groups=len(sizes)))
    # Ratio-of-sums difference with the same path support in both arms.
    ds = defaultdict(lambda: [0., 0., 0])
    for p in sorted(l):
        a, b = l[p], r[p]
        require(math.isclose(a['reference_rms'],b['reference_rms'],abs_tol=2e-5), 'paired reference mismatch')
        if a['mean_e2'] is not None and b['mean_e2'] is not None:
            x = ds[a['group']]
            x[0] += b['mean_e2']-a['mean_e2']
            x[1] += a['reference_rms']**2
            x[2] += 1
    z = np.array([ds[g] for g in sorted(ds)])
    val = lo = hi = None
    if len(z) and z[:,1].sum()>0:
        val = float(z[:,0].sum()/z[:,1].sum())
        if len(z)>=2:
            idx = np.random.default_rng(seed).integers(len(z),size=(draws,len(z)))
            b = z[idx].sum(axis=1)
            v = b[b[:,1]>0]
            if len(v):
                lo,hi = map(float,np.quantile(v[:,0]/v[:,1],[.025,.975]))
    out.append(dict(metric='ros_all_common_support',delta_left_minus_right=val,ci_low=lo,ci_high=hi,
                    paired_paths=int(z[:,2].sum()) if len(z) else 0,groups=len(z)))
    return out


def verify_training(root, fm, fm_hash, raw_hash, out):
    trainings = {}
    for file in sorted(root.rglob('training_summary.json')):
        d = file.parent
        cfg = load(d/'run_config.json')
        p = cfg['provenance']
        if p.get('mode') != 'fixed_budget':
            continue
        f, m = p['fold'], p['fold_model']
        require((f,m) not in trainings, 'duplicate fixed-budget training')
        expected = fm['folds'][f]['cohorts'][m]['train']
        split = load(d/'split.json')
        require(set(split['train'])==set(expected) and len(split['train'])==len(expected), 'training membership')
        require(set(split['outer_evaluation_not_used_in_training'])==set(fm['folds'][f]['outer_evaluation']), 'training outer membership')
        require(set(split['historical_test_not_used'])==set(fm['historical_test']), 'training historical membership')
        require(p['paths_sha256']==raw_hash and p['fold_manifest_sha256']==fm_hash, 'training input hash')
        require(p['epochs']==100 and p['seed']==42 and p['time_sampling']=='uniform' and p['time_samples']==1
                and p['lr']==.001 and p['validation_paths']==p['test_paths']==0, 'training protocol')
        require(cfg['settings']==dict(noise_scale=.25,floor=.01,lattice_weight=1.,magnitude_weight=1.)
                and cfg['model']==dict(hidden=128,layers=4,frequencies=16)
                and cfg['generation_selection'] is None, 'training V1 settings')
        summary = load(file)
        hist = records(d/'history.csv')
        require([int(x['epoch']) for x in hist]==list(range(1,101)), 'training epoch coverage')
        require(all(int(x['optimizer_updates'])==int(x['epoch'])*len(expected) for x in hist), 'update count')
        for x in hist:
            for k in ('train_loss','train_coordinate','train_strain','train_magnitude'):
                require(number(x[k]) is not None, 'missing training loss')
        require(summary['epochs']==100 and summary['optimizer_updates']==100*len(expected)
                and not any(summary['evaluated'].values()) and summary['checkpoint']=='last.pt', 'training summary')
        checkpoint=d/'last.pt'
        require(checkpoint.is_file(), f'missing {checkpoint}')
        require(not list(d.glob('best*.pt')), 'unexpected selected checkpoint')
        trainings[f,m]=dict(fold=f,model=m,checkpoint_sha256=digest(checkpoint),
                             path=str(checkpoint.resolve()),train_paths=len(expected),
                             optimizer_updates=summary['optimizer_updates'],wall_seconds=summary['wall_seconds'])
        dest=out/'training'/f/m
        dest.mkdir(parents=True)
        for name in ('run_config.json','split.json','history.csv','training_summary.json'):
            shutil.copyfile(d/name,dest/name)
    require(set(trainings)==set(itertools.product(FOLDS,MODELS)), 'expected exactly 12 training runs')
    return trainings


def run_id(proto):
    # Original labels are provenance, not unique identifiers. A training and
    # held-out generation may legitimately have the same CLI label.
    if proto['population']=='development':
        return 'A_epoch_%04d' % int(proto['epoch'])
    require(proto['fold'] in FOLDS and proto['fold_model'] in MODELS
            and proto['role'] in ('in_sample','held_out'),'invalid fold generation identity')
    return '_'.join(('B',proto['fold'],proto['fold_model'],proto['role']))


def audit_run(d, proto, fm, table, raw, fm_hash, input_hashes, trainings, maxima, out, state_index):
    label = run_id(proto)
    job = 'A' if proto['population']=='development' else 'B'
    fold, model = proto.get('fold') or '', proto.get('fold_model') or ''
    role = proto.get('role') or 'development'
    require(not proto['smoke'] and proto['steps']==64 and proto['candidates']==10
            and proto['seed']==42 and proto['solver']=='euler' and proto['cap_factor']==5
            and proto['cap_floor']==.01 and proto['strain_limit']==.30, f'{label}: generation protocol')
    require(proto['paths_sha256']==input_hashes['paths'] and proto['path_table_sha256']==input_hashes['table'],
            f'{label}: input hash')
    require(proto['symprecs']==[.001,.01,.05,.1] and proto['primary_symprec']==.01, 'symmetry tolerances')
    conditions = list(CONDITIONS) if job=='A' else ['N0','N1','N2']
    require(proto['conditions']=={k:CONDITIONS[k] for k in conditions}, f'{label}: conditions')
    dev=set(table)-set(fm['historical_test'])
    prov=proto['checkpoint_provenance']
    if job=='A':
        expected=dev
        require(proto['split_sha256']==input_hashes['split'] and prov['cohort']=='dmax_030', 'Job A provenance')
        require(not proto['leakage']['historical_test_in_population'], 'Job A test leakage')
    else:
        spec=fm['folds'][fold]
        train=set(spec['cohorts'][model]['train'])
        outer=set(spec['outer_evaluation'])
        require(role in ('in_sample','held_out'), 'unknown role')
        expected=train if role=='in_sample' else outer
        require(proto['save_history'], 'GAN history not saved')
        require(proto['fold_manifest_sha256']==fm_hash and prov['fold_manifest_sha256']==fm_hash
                and prov['mode']=='fixed_budget' and prov['fold']==fold and prov['fold_model']==model
                and proto['epoch']==100 and proto['checkpoint_sha256']==trainings[fold,model]['checkpoint_sha256'],
                'Job B checkpoint mismatch')
        require(set(proto['leakage']['cfm_training_paths'])==train and set(proto['leakage']['outer_paths'])==outer
                and not train & outer and not proto['leakage']['historical_test_in_population'], 'GAN leakage')
    ids=proto['selected_path_ids']
    require(len(ids)==len(expected) and set(ids)==expected, f'{label}: path membership')
    draws=records(d/'draws.csv')
    refs=records(d/'references.csv')
    uniq=records(d/'uniqueness.csv')
    refmap={r['path_id']:r for r in refs}
    umap={(r['path_id'],r['condition']):r for r in uniq}
    require(len(refmap)==len(refs)==len(expected) and set(refmap)==expected,'reference coverage')
    require(len(umap)==len(uniq)==len(expected)*len(conditions) and set(umap)==set(itertools.product(expected,conditions)),
            'uniqueness coverage')
    by=groups_of(draws,('path_id',))
    require(set(p for p, in by)==expected,'draw path coverage')
    require({x.stem for x in (d/'states').glob('*.npz')}==expected,'NPZ path coverage')
    run_draws, run_paths = [], []
    for pid in ids:
        meta=table[pid]
        ref=refmap[pid]
        rows=by[pid,]
        keys=[(r['condition'],int(r['candidate'])) for r in rows]
        expected_keys={(c,k) for c in conditions for k in range(1,2 if c=='N0' else 11)}
        require(len(keys)==len(expected_keys) and set(keys)==expected_keys, f'{label}/{pid}: draw keys')
        file=d/'states'/f'{pid}.npz'
        state_index.append(dict(run=label,path_id=pid,path=str(file.resolve()),bytes=file.stat().st_size,
                                sha256=digest(file),role=role))
        with np.load(file,allow_pickle=False) as z:
            require(str(z['path_id'])==pid,'NPZ path ID')
            require(list(zip(z['condition'].tolist(),z['candidate'].tolist()))==keys,'NPZ draw order')
            require(np.array_equal(z['seed'],[int(r['seed']) for r in rows]),'NPZ seed')
            require(np.array_equal(z['finite'],[flag(r['finite']) for r in rows]),'NPZ finite')
            source=raw[pid]
            for key,value in (('z',source['z']),('polar_frac',source['frac'][0]),('polar_lattice',source['lattice'][0]),
                              ('target_frac',source['frac'][-1]),('target_lattice',source['lattice'][-1])):
                require(np.array_equal(z[key],value),f'{pid}: {key} differs from raw archive')
            lat=z['polar_lattice'].astype(float)
            tu=z['target_offset'].astype(float); te=z['target_strain'].astype(float)
            require(np.allclose(tu,centered(z['target_frac']-z['polar_frac']),atol=2e-6,rtol=2e-5),'target offset')
            independent_te=strain_from_lattices(lat,z['target_lattice'])
            close(0.,float(np.linalg.norm(te-independent_te)),'target_log_strain_norm_error',maxima,pid)
            close(float(meta['endpoint_rms']),rms(centered(tu)@lat),'reference_rms',maxima,pid)
            u,e,frac,cell,xi=(z[k].astype(float) for k in ('offset','strain','frac','lattice','initial_noise'))
            require(u.shape==(len(rows),len(z['z']),3) and e.shape==(len(rows),3,3),'state shapes')
            if proto['save_history']:
                hu,he=z['history_offset'],z['history_strain']
                require(hu.shape==(len(rows),65,len(z['z']),3) and he.shape==(len(rows),65,3,3)
                        and np.array_equal(z['time_grid'],np.arange(65)/64),'history shape/time grid')
            vectors=defaultdict(dict)
            population=('seen' if meta['model_b_train']=='True' else
                        'excluded_high' if meta['partition']=='train' else 'validation') if job=='A' else role
            for i,r in enumerate(rows):
                c,k=keys[i]
                ctx=f'{label}/{pid}/{c}/{k}'
                require(r['group']==meta['group'] and r['band']==meta['band'],'draw labels')
                seed=int.from_bytes(hashlib.sha256(f'42:{pid}:{k-1}'.encode()).digest()[:8],'big')%(2**63)
                require(int(r['seed'])==seed,'Gaussian seed mismatch')
                require([number(r['noise_scale']),number(r['noise_floor'])]==CONDITIONS[c],'draw condition')
                finite=flag(r['finite'])
                x=dict(run=label,job=job,fold=fold,model=model,role=role,population=population,
                       path_id=pid,group=meta['group'],band=meta['band'],condition=c,candidate=k,seed=seed,
                       reference_rms=rms(centered(tu)@lat),finite=finite)
                for key in METRICS:
                    x[key]=number(r.get(key))
                if finite:
                    require(all(np.isfinite(a[i]).all() for a in (u,e,frac,cell,xi)),f'{ctx}: invalid finite state')
                    expected_cell=lattice_from_strain(lat,e[i])
                    cell_error=float(np.max(np.abs(cell[i]-expected_cell)))
                    maxima['generated_lattice_max_component_error_A']=max(maxima.get('generated_lattice_max_component_error_A',0.),cell_error)
                    require(np.allclose(cell[i],expected_cell,rtol=2e-4,atol=2e-5),'generated lattice does not match U/E state')
                    periodic_error=frac[i]-(z['polar_frac']+u[i])
                    periodic_error-=np.round(periodic_error)
                    close(0.,float(np.max(np.abs(periodic_error))),'generated_fractional_periodic_error',maxima,ctx)
                    calc,v=endpoint(u[i],e[i],tu,independent_te,lat)
                    for key in ('rmsd','strain_error','predicted_rms','predicted_dmax','reference_rms'):
                        close(number(r.get(key)),calc[key],key,maxima,ctx)
                        require(number(r.get(key)) is not None,f'{ctx}: missing {key}')
                    for key in ('relative_rmsd','amplitude_ratio','projection','transverse','cosine'):
                        close(number(r.get(key)),calc.get(key),key,maxima,ctx)
                    close(number(r['initial_centered_rms']),rms(xi[i]@lat),'initial_centered_rms',maxima,ctx)
                    # Stored direction/projection retains the historical reference floor.
                    # Use independent full-positive skill and error decomposition separately.
                    for key in ('draw_skill_positive','longitudinal2','transverse2'):
                        x[key]=calc.get(key)
                    x['rmsd']=calc['rmsd']
                    x['reference_rms']=calc['reference_rms']
                    vectors[c][k]=v
                    require(np.max(np.abs(centered(u[i])-u[i]))<2e-5,'translation gauge')
                    if proto['save_history']:
                        require(np.isfinite(hu[i]).all() and np.isfinite(he[i]).all()
                                and np.array_equal(hu[i,-1],u[i]) and np.array_equal(he[i,-1],e[i]),'history endpoint')
                    if c=='N0':
                        require(np.max(np.abs(xi[i]))==0,'N0 nonzero noise')
                else:
                    require(number(r['rmsd']) is None,'failed draw has RMSD')
                x['geometry_valid']=flag(r['geometry_valid'])
                x['initial_cap_hit']=flag(r['initial_cap_hit'])
                x['cap_hit']=bool(number(r['cap_hits']) or 0)
                x['strain_cap_hit']=bool(number(r['strain_cap_hits']) or 0)
                for key in ('matches_reference_scaled','matches_reference_unscaled'):
                    x[key]=flag(r[key])
                for tag in TAGS:
                    inp=flag(ref['input_polar_'+tag]); rp=flag(ref['reference_polar_'+tag])
                    x['input_polar_'+tag]=inp; x['reference_polar_'+tag]=rp
                    npolar=flag(r['polar_'+tag]) is False
                    valid=bool(finite and x['geometry_valid'] and npolar and inp is True)
                    require(valid==flag(r['valid_nonpolar_'+tag]),f'{ctx}: validity flag')
                    x['valid_nonpolar_'+tag]=valid
                    x['nonpolar_geometry_'+tag]=bool(finite and x['geometry_valid'] and npolar)
                    x['centrosymmetric_valid_'+tag]=bool(valid and flag(r['centrosymmetric_'+tag]))
                    x['symmetry_failed_'+tag]=bool(r['symmetry_error_'+tag])
                    x['sg_'+tag]=r['sg_'+tag]; x['pg_'+tag]=r['pg_'+tag]
                    for key in ('same_sg_as_reference','full_recovery','reference_distinct_nonpolar'):
                        x[key+'_'+tag]=flag(r[key+'_'+tag])
                    same=(r['sg_'+tag]==ref['reference_sg_'+tag]
                          if r['sg_'+tag] and ref['reference_sg_'+tag] else None)
                    require(x['same_sg_as_reference_'+tag]==same,'space group recovery flag')
                    recovered=bool(x['geometry_valid'] and same is True and x['matches_reference_scaled'] is True)
                    require(x['full_recovery_'+tag]==recovered and
                            x['reference_distinct_nonpolar_'+tag]==bool(valid and not recovered),'structure recovery flags')
                run_draws.append(x)
            # N1/N2/N3 differ only by a scalar noise multiplier; verify actual
            # pre-cap centered noise vectors, not merely recorded seeds.
            by_key={key:i for i,key in enumerate(keys)}
            for c,ratio in (('N1',.5),('N3',2.)):
                if c in conditions:
                    for k in range(1,11):
                        j,h=by_key[c,k],by_key['N2',k]
                        if flag(rows[j]['finite']) and flag(rows[h]['finite']):
                            require(np.allclose(xi[j],ratio*xi[h],atol=2e-6,rtol=2e-5),'paired Gaussian noise mismatch')
            for c in conditions:
                xs=run_draws[-len(rows):]
                xs=[x for x in xs if x['condition']==c]
                ur=umap[pid,c]
                require(int(ur['computed_draws'])==len(xs) and int(ur['finite'])==sum(x['finite'] for x in xs)
                        and int(ur['geometry_valid'])==sum(x['geometry_valid'] for x in xs),'uniqueness totals')
                for tag in TAGS:
                    require(int(ur['valid_nonpolar_'+tag])==sum(x['valid_nonpolar_'+tag] for x in xs),'valid count mismatch')
                run_paths.append(path_summary(xs,ur,vectors[c]))
    summary=load(d/'run_summary.json')
    require(summary['paths']==len(expected) and summary['draws']==len(run_draws)
            and summary['finite']==sum(x['finite'] for x in run_draws)
            and summary['geometry_valid']==sum(x['geometry_valid'] for x in run_draws)
            and summary['valid_nonpolar_primary']==sum(x['valid_nonpolar_0p01'] for x in run_draws),'run summary totals')
    # A's checkpoint file may be stored outside campaign root; record if accessible.
    checkpoint=Path(proto['checkpoint'])
    checkpoint_verified=checkpoint.is_file()
    if checkpoint_verified:
        require(digest(checkpoint)==proto['checkpoint_sha256'],'checkpoint hash mismatch')
    reproduction=load(d/'reproduction.json')
    dest=out/'runs'/label
    dest.mkdir(parents=True)
    for name in ('protocol.json','run_summary.json','reproduction.json','references.csv','uniqueness.csv'):
        shutil.copyfile(d/name,dest/name)
    return run_draws,run_paths,dict(run=label,original_label=proto['label'],job=job,fold=fold,model=model,role=role,
        directory=str(d.resolve()),checkpoint_sha256=proto['checkpoint_sha256'],epoch=proto['epoch'],
        checkpoint_file_verified=checkpoint_verified or job=='B',paths=len(expected),draws=len(run_draws),
        finite=summary['finite'],reproduction=reproduction,source_hashes={name:digest(d/name) for name in
        ('protocol.json','draws.csv','references.csv','uniqueness.csv','run_summary.json','reproduction.json')})


def summarize(paths, draws, out):
    result=[]
    for key, rows in groups_of(paths,('job','run','fold','model','population','condition')).items():
        head=dict(zip(('job','run','fold','model','population','condition'),key))
        for band in ('all',*BANDS):
            xs=[r for r in rows if band=='all' or r['band']==band]
            if xs:
                result.append(dict(head,band=band,**aggregate(xs)))
    oof=[r for r in paths if r['job']=='B' and r['role']=='held_out']
    for (m,c), rows in groups_of(oof,('model','condition')).items():
        require(len(rows)==178 and len({r['path_id'] for r in rows})==178,'OOF coverage')
        for band in ('all',*BANDS):
            xs=[r for r in rows if band=='all' or r['band']==band]
            if xs:
                result.append(dict(job='B',run='pooled_OOF',fold='all',model=m,population='held_out',
                                   condition=c,band=band,**aggregate(xs)))
    write_csv(out/'summary.csv',result)
    comparisons=[]
    def compare(name,left,right,head):
        for band in ('all',*BANDS):
            a=[r for r in left if band=='all' or r['band']==band]
            b=[r for r in right if band=='all' or r['band']==band]
            if a and b:
                comparisons.extend(dict(head,comparison=name,band=band,**x) for x in paired(a,b))
    for key,rows in groups_of([r for r in paths if r['job']=='A'],('run','population')).items():
        by={c:[r for r in rows if r['condition']==c] for c in CONDITIONS}
        for c in ('N0','N1','N3','N4'):
            compare(c+'-N2',by[c],by['N2'],dict(job='A',run=key[0],population=key[1]))
    for c in ('N0','N1','N2'):
        for m in 'ABC':
            compare(m+'-D',[r for r in oof if r['model']==m and r['condition']==c],
                    [r for r in oof if r['model']=='D' and r['condition']==c],dict(job='B',condition=c))
    for m in MODELS:
        for c in ('N0','N1'):
            compare(c+'-N2',[r for r in oof if r['model']==m and r['condition']==c],
                    [r for r in oof if r['model']==m and r['condition']=='N2'],dict(job='B',model=m))
    write_csv(out/'paired_comparisons.csv',comparisons)
    # Descriptive association, not independent draws or a new selection score.
    assoc=[]
    # Preserve per-run associations and add pooled OOF by specialist.
    pooled=[dict(r,run='pooled_OOF_'+r['model']) for r in draws if r['job']=='B' and r['role']=='held_out']
    for key,rs in groups_of(draws+pooled,('job','run','population','condition','band')).items():
        for tag in TAGS:
            eligible=[r for r in rs if r['finite'] and r['input_polar_'+tag] is True and r['draw_skill_positive'] is not None]
            for lo,hi in ((None,0.),(0.,.5),(.5,.9),(.9,None)):
                xs=[r for r in eligible if (lo is None or r['draw_skill_positive']>=lo)
                    and (hi is None or r['draw_skill_positive']<hi)]
                if xs:
                    assoc.append(dict(zip(('job','run','population','condition','band'),key),symprec_tag=tag,
                        skill_lower=lo,skill_upper_exclusive=hi,draws=len(xs),paths=len({r['path_id'] for r in xs}),
                        groups=len({r['group'] for r in xs}),successes=sum(r['valid_nonpolar_'+tag] for r in xs),
                        success_rate=mean(r['valid_nonpolar_'+tag] for r in xs)))
    write_csv(out/'skill_validity_bins.csv',assoc)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Common parent of Job A/B generation and 12 training directories')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--folds',type=Path,default=BASE/'grouped_3fold/grouped_3fold_splits.json')
    p.add_argument('--path-table',type=Path,default=BASE/'path_table.csv')
    p.add_argument('--paths',type=Path,default=Path('data/generated/stage1/smidt_full/trajectories.json'))
    p.add_argument('--split',type=Path,default=Path('data/generated/stage1/cohorts/splits.json'))
    p.add_argument('--manifest',type=Path,default=Path('data/raw/manifest.json'))
    a=p.parse_args()
    require(a.root.is_dir(),'campaign root missing')
    require(not a.out.exists(),'output already exists; use a new directory')
    require(not a.out.resolve().is_relative_to(a.root.resolve()),'output must be outside campaign root')
    a.out.mkdir(parents=True)
    try:
        fm=load(a.folds); fm_hash=digest(a.folds)
        hashes=dict(paths=digest(a.paths),split=digest(a.split),manifest=digest(a.manifest),table=digest(a.path_table))
        require(hashes['paths']==fm['provenance']['paths_sha256'] and hashes['split']==fm['provenance']['original_split_sha256']
                and hashes['manifest']==fm['provenance']['manifest_sha256'],'input hashes differ from frozen fold')
        # Independent raw group and dmax verification through the existing campaign verifier.
        from models.stage1.grouped_folds import verify
        verification=verify(a.folds,a.paths,a.split,a.manifest)
        write_json(a.out/'fold_verification.json',verification)
        require(verification['passed'],'fold verification failed')
        table={r['path_id']:r for r in records(a.path_table)}
        raw={r['path_id']:r for r in load(a.paths)['trajectories']}
        require(len(table)==len(raw)==200 and table.keys()==raw.keys(),'raw path coverage')
        trainings=verify_training(a.root,fm,fm_hash,hashes['paths'],a.out)
        maxima={}; state_index=[]; all_draws=[]; all_paths=[]; runs=[]
        for file in sorted(a.root.rglob('protocol.json')):
            proto=load(file)
            if proto.get('population') not in ('development','fold') or 'symprecs' not in proto:
                continue
            require(run_id(proto) not in {r['run'] for r in runs},'duplicate campaign run identity')
            d,ps,run=audit_run(file.parent,proto,fm,table,raw,fm_hash,hashes,trainings,maxima,a.out,state_index)
            all_draws.extend(d); all_paths.extend(ps); runs.append(run)
            print(run['run'],run['draws'],flush=True)
        ar=[r for r in runs if r['job']=='A']
        br=[r for r in runs if r['job']=='B']
        require(len(ar)==6 and len({r['checkpoint_sha256'] for r in ar})==6,'expected six Job A checkpoints')
        require(sorted(r['epoch'] for r in ar)==[19,24,30,47,70,85],'unexpected Job A checkpoint epochs')
        require(len(br)==24 and {(r['fold'],r['model'],r['role']) for r in br}
                ==set(itertools.product(FOLDS,MODELS,('in_sample','held_out'))),'Job B run matrix')
        require(sum(r['draws'] for r in ar)==43788 and sum(r['draws'] for r in br)==29904
                and len(all_draws)==73692 and len(all_paths)==9612,'campaign totals')
        write_csv(a.out/'draw_metrics.csv.gz',all_draws)
        write_csv(a.out/'path_metrics.csv.gz',all_paths)
        write_csv(a.out/'state_inventory.csv.gz',state_index)
        write_csv(a.out/'training_matrix.csv',list(trainings.values()))
        write_json(a.out/'run_inventory.json',runs)
        summarize(all_paths,all_draws,a.out)
        write_json(a.out/'INTEGRITY_REPORT.json',dict(passed=True,inputs=hashes,fold_manifest_sha256=fm_hash,
            analysis_sha256=digest(Path(__file__)),runs=len(runs),training_runs=len(trainings),
            draws=len(all_draws),finite=sum(r['finite'] for r in all_draws),path_conditions=len(all_paths),
            state_files=len(state_index),endpoint_max_abs_difference=maxima,
            notes=['Independent coordinate/state recomputation; crystallographic flags audited for consistency, not rerun.',
                   'All attempted candidates count in validity rates; reconstruction is finite-only with coverage.',
                   'Group bootstrap conditional on fixed fitted models; one training seed, no independent seed uncertainty.',
                   'Checkpoint runtime code hashes and scheduler exits require separate server provenance.']))
        files=sorted(x for x in a.out.rglob('*') if x.is_file())
        (a.out/'SHA256SUMS.txt').write_text(''.join(f'{digest(x)}  {x.relative_to(a.out)}\n' for x in files),encoding='utf-8')
    except Exception as exc:
        write_json(a.out/'INTEGRITY_REPORT.json',dict(passed=False,error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__=='__main__':
    main()
