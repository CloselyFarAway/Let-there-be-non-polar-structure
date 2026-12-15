"""Stage 1 multimodal Phase A-D readiness audit (evaluation only; no fitting, no model changes).

  data       population, leakage, representative / M0 rules, sampling law and exposure (section B)
  estimator  frozen magnitude-estimator audit per fold (section C)
  flow       teacher-forced velocity decomposition + generation audit for smoke runs (sections D, F, G)
  compare    tensor-level comparison of two checkpoints / histories (determinism checks)

Teacher-forced decomposition. For condition c the source is centered Cartesian Gaussian noise
(per-site sigma_i = alpha (rms_i + floor), covariance Sigma = C D C per axis, C the centering
projector) and, for M2 only, Sym(3) Gaussian strain noise sigma_e^2 I_6 in a Frobenius-orthonormal
basis (zero otherwise). The terminal law is sum_f pi_f delta_{X_f}. With the endpoint-linear path
the marginal-optimal velocity is v*(s,t) = sum_f w_f(s,t) (X_f - s)/(1-t),
w_f ∝ pi_f N(s; t X_f, (1-t)^2 Sigma_src); for arms without strain noise the strain state
e_t = t e_f is a deterministic function of the family, so only families whose strain matches
e_t receive weight (t > 0). M3 additionally conditions on the oracle descriptor of the sampled
family. With tangent T = X_1 - X_0 the V1 loss decomposes as
E|v - T|^2 = E|v - v*|^2 + E|v* - T|^2 (cross term zero in expectation), separating the
approximation error from the irreducible conditional variance.
"""
import argparse
import csv
import gzip
import hashlib
import inspect
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import multimodal as mm
from . import train_multimodal as tm
from .flow import bound_offset, center, flow_step, noise_draw

T_GRID = (0.05, 0.25, 0.5, 0.75, 0.95)
TF_DRAWS = 8
SYMPRECS = (0.001, 0.01, 0.05, 0.1)
DUP_TOL = 0.01          # joint (gamma 1) distance below which two candidates of one condition are duplicates
BANDS = ((0., .1), (.1, .3), (.3, math.inf))   # reference dmax bands, Angstrom
STRAIN_TOL = 1e-6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_default) + '\n', encoding='utf-8', newline='\n')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def stats(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not xs:
        return dict(n=0)
    a = np.asarray(xs)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                q25=float(np.quantile(a, .25)), q75=float(np.quantile(a, .75)))


def band_of(x):
    for lo, hi in BANDS:
        if lo <= x < hi:
            return f'{lo:g}-{hi:g}'
    return None


def cond_source(c):
    cats = sorted({f['category'] for f in c['families']})
    return cats[0] if len(cats) == 1 else 'mixed:' + '+'.join(cats)


# ====================================================================== B. data
def audit_data(a):
    from data_pipeline.audit_source_overlap import alias_index, aliases, canonical_formula
    from data_pipeline.build_multimodal_inputs import rep_key
    raw = json.loads(a.inputs.read_text(encoding='utf-8'))['conditions']
    man = json.loads((a.inputs.parent / 'eligibility_split_manifest.json').read_text(encoding='utf-8'))
    db = a.db
    parents = json.loads((db / 'parent_index.json').read_text(encoding='utf-8'))['parents']
    polar_index = {p['polar_condition_id']: p for p in
                   json.loads((db / 'polar_index.json').read_text(encoding='utf-8'))['polar_conditions']}
    ledger = json.loads((db / 'verification_ledger.json').read_text(encoding='utf-8'))['records']
    old = json.loads(a.folds.read_text(encoding='utf-8'))
    lookup, _ = alias_index(json.loads(a.manifest.read_text(encoding='utf-8-sig')))
    out, checks = {}, {}

    # counts
    fams = [f for c in raw for f in c['families']]
    per_fold = {}
    for fd in ('fold_1', 'fold_2', 'fold_3'):
        cs = [c for c in raw if c['fold'] == fd]
        per_fold[fd] = dict(conditions=len(cs), families=sum(len(c['families']) for c in cs),
                            multi=sum(len(c['families']) > 1 for c in cs),
                            by_category=dict(Counter(f['category'] for c in cs for f in c['families'])))
    out['counts'] = dict(conditions=len(raw), families=len(fams), multi_family_conditions=sum(len(c['families']) > 1 for c in raw),
                         per_fold=per_fold, by_category=dict(Counter(f['category'] for f in fams)),
                         family_count_histogram=dict(Counter(len(c['families']) for c in raw)))
    checks['frozen_counts_571_672_83'] = (len(raw), len(fams), out['counts']['multi_family_conditions']) == (571, 672, 83)
    checks['224_families_per_fold'] = all(v['families'] == 224 for v in per_fold.values())
    checks['family_ids_unique'] = len({f['family_id'] for f in fams}) == len(fams)
    checks['condition_ids_unique'] = len({c['polar_condition_id'] for c in raw}) == len(raw)
    checks['categories_known'] = set(out['counts']['by_category']) <= {
        'smidt_reference', 'ricci_relaxed_reference', 'ricci_unrelaxed_candidate', 'bcs_generated_candidate'}

    # grouped separation (independent recomputation from polar_index + alias manifest)
    def keys(c):
        p = polar_index[c['polar_condition_id']]
        return ({('formula', canonical_formula(p['formula']))} | {('mpid', p['mpid'])}
                | {('alias', v) for v in aliases(p['mpid'], lookup)})
    sep = {}
    for fd in ('fold_1', 'fold_2', 'fold_3'):
        o = set().union(*[keys(c) for c in raw if c['fold'] == fd])
        t = set().union(*[keys(c) for c in raw if c['fold'] != fd])
        shared = o & t
        sep[fd] = dict(shared_formula=sum(k[0] == 'formula' for k in shared), shared_mpid=sum(k[0] == 'mpid' for k in shared),
                       shared_alias=sum(k[0] == 'alias' for k in shared),
                       groups_split_across_folds=0)
    by_group = defaultdict(set)
    for c in raw:
        by_group[c['group']].add(c['fold'])
    split_groups = [g for g, v in by_group.items() if len(v) > 1]
    out['grouped_separation'] = dict(per_fold=sep, groups=len(by_group), groups_split_across_folds=split_groups)
    checks['zero_formula_mpid_alias_overlap'] = all(v['shared_formula'] == v['shared_mpid'] == v['shared_alias'] == 0
                                                     for v in sep.values())
    checks['no_group_split_across_folds'] = not split_groups

    # historical Smidt folds and test exclusion
    smidt = defaultdict(set)
    for r in ledger:
        if r.get('category') == 'smidt_reference':
            smidt[r['polar_condition_id']].add(r['source_refs']['path_id'])
    old_fold = {pid: fd for fd in ('fold_1', 'fold_2', 'fold_3') for pid in old['folds'][fd]['outer_evaluation']}
    hist = set(old['historical_test'])
    hist_conds = {c for c, ps in smidt.items() if ps & hist}
    hist_keys = set().union(*[keys(dict(polar_condition_id=c)) for c in hist_conds]) if hist_conds else set()
    present = {c['polar_condition_id'] for c in raw}
    fold_mismatch, smidt_in = [], 0
    for c in raw:
        for pid in smidt.get(c['polar_condition_id'], ()):
            if pid in old_fold:
                smidt_in += 1
                if old_fold[pid] != c['fold']:
                    fold_mismatch.append(dict(condition=c['polar_condition_id'], path=pid, old=old_fold[pid], new=c['fold']))
    leaked = [c['polar_condition_id'] for c in raw if keys(c) & hist_keys]
    out['historical'] = dict(historical_test_paths=len(hist), historical_test_conditions=len(hist_conds),
                             historical_test_conditions_present=sorted(hist_conds & present),
                             conditions_sharing_key_with_historical_test=leaked,
                             smidt_paths_in_population=smidt_in, historical_fold_mismatches=fold_mismatch,
                             excluded_conditions_in_manifest=len(man['historical_test_excluded_conditions']),
                             manifest_conflicts=man['historical_conflicts'])
    checks['historical_test_absent'] = not (hist_conds & present) and not leaked
    checks['historical_smidt_folds_preserved'] = not fold_mismatch

    # Zhang & Zhu isolation: static source check of the multimodal pipeline
    files = ['data_pipeline/build_multimodal_inputs.py', 'models/stage1/multimodal.py', 'models/stage1/train_multimodal.py',
             'models/stage1/mode_descriptor.py', 'data_pipeline/parent_verifier.py', 'data_pipeline/build_parent_database.py']
    hits = {f: [i + 1 for i, line in enumerate(Path(f).read_text(encoding='utf-8').splitlines())
                if 'zhang' in line.lower() or 'zz_' in line.lower()] for f in files if Path(f).exists()}
    out['zhang_zhu'] = dict(manifest_statement=man['inputs'].get('zhang_zhu'), source_lines_mentioning=hits,
                            note='mentions are documentation strings only if listed lines are docstrings; '
                                 'population categories contain no Zhang & Zhu source')
    checks['zhang_zhu_not_in_population'] = checks['categories_known']

    # representatives and M0 (independent recomputation from the parent index)
    hist_excl = set(man['historical_test_excluded_conditions'])
    elig = [p for p in parents if p['status'] == 'verified' and p['geometry'].get('geometry_valid')
            and not p['exceeds_model_strain_cap'] and p['polar_condition_id'] not in hist_excl]
    by_f = defaultdict(list)
    for p in elig:
        by_f[p['family_id']].append(p)
    rep = {f: min(ps, key=rep_key) for f, ps in by_f.items()}
    mism, m0_bad = [], []
    for c in raw:
        for f in c['families']:
            r = rep.get(f['family_id'])
            if r is None or r['parent_id'] != f['parent_id']:
                mism.append(dict(family=f['family_id'], used=f['parent_id'], expected=r and r['parent_id']))
        order = sorted(c['families'], key=lambda f: (rep_key(rep[f['family_id']]), f['family_id']))
        if c['m0_index'] != 0 or order[0]['family_id'] != c['families'][0]['family_id']:
            m0_bad.append(c['polar_condition_id'])
    out['representatives'] = dict(recomputed_families=len(rep), mismatches=mism, m0_mismatches=m0_bad,
                                  m0_category=dict(Counter(c['families'][0]['category'] for c in raw)),
                                  families_with_multiple_eligible_records=sum(len(v) > 1 for v in by_f.values()))
    checks['representatives_reproduced'] = not mism and len(rep) == len(fams)
    checks['m0_reproduced'] = not m0_bad

    # sampling law and exposure of smoke runs
    exp = {}
    for run in a.runs:
        cfg = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        ex = json.loads((run / 'exposure.json').read_text(encoding='utf-8'))
        ids = set(json.loads(Path(cfg['subset']).read_text(encoding='utf-8'))) if cfg.get('subset') else None
        cs = [c for c in raw if c['fold'] != cfg['fold'] and (ids is None or c['polar_condition_id'] in ids)]
        probs = mm.sampling_probabilities([dict(c) for c in cs], cfg['arm'])
        rows, chi, dof = [], 0., 0
        n = cfg['max_updates']
        for (cid, fid), p in sorted(probs.items()):
            o = ex['per_family'].get(f'{cid}|{fid}', 0)
            rows.append(dict(condition=cid, family=fid, expected_probability=p, expected=p * n, observed=o))
            if p > 0:
                chi += (o - p * n) ** 2 / (p * n)
                dof += 1
        cond_obs = Counter()
        for r in rows:
            cond_obs[r['condition']] += r['observed']
        from scipy.stats import chi2
        exp[cfg['arm']] = dict(run=str(run), updates=n, train_conditions=len(cs),
                               eligible_families=sum(r['expected_probability'] > 0 for r in rows),
                               zero_exposure_eligible_families=[r['family'] for r in rows
                                                                if r['expected_probability'] > 0 and r['observed'] == 0],
                               nonzero_exposure_ineligible=[r['family'] for r in rows
                                                            if r['expected_probability'] == 0 and r['observed'] > 0],
                               total_observed=sum(r['observed'] for r in rows),
                               chi2=chi, dof=dof - 1, p_value=float(chi2.sf(chi, max(dof - 1, 1))),
                               per_condition=dict(cond_obs), per_family=rows)
    out['exposure'] = exp
    checks['exposure_totals_equal_budget'] = all(v['total_observed'] == v['updates'] for v in exp.values())
    checks['no_ineligible_exposure'] = all(not v['nonzero_exposure_ineligible'] for v in exp.values())
    out['checks'] = checks
    write_json(a.out / 'data_audit.json', out)
    rows = [dict(arm=arm, **r) for arm, v in exp.items() for r in v['per_family']]
    write_csv(a.out / 'exposure_per_family.csv', rows)
    print(json.dumps(checks, indent=1))


# ====================================================================== C. estimator
def audit_estimator(a):
    conds = tm.load_conditions(a.inputs)
    rows, per_fold = [], {}
    sig = list(inspect.signature(mm.MagnitudeEstimator.forward).parameters)
    for fd in ('fold_1', 'fold_2', 'fold_3'):
        d = a.estimators / fd
        rep = json.loads((d / 'report.json').read_text(encoding='utf-8'))
        hist = list(csv.DictReader((d / 'history.csv').open(encoding='utf-8')))
        est, ck = tm.load_estimator(d / 'estimator.pt')
        train, outer = tm.fold_split(conds, fd)
        fit, val = tm.internal_split(train)
        pop = {**{c['polar_condition_id']: 'fit' for c in fit}, **{c['polar_condition_id']: 'internal_val' for c in val},
               **{c['polar_condition_id']: 'outer_diagnostic' for c in outer}}
        g = torch.Generator().manual_seed(1234)
        frows = []
        for c in conds:
            with torch.no_grad():
                rms, mx = est(c['z'], c['polar'], c['lattice'])
            z = c['z']
            # independent target recomputation (numpy): RMS sqrt(mean_f mean_s |u L|^2), max max_f max_s
            L = c['lattice'].double().numpy()
            mags = [np.linalg.norm(f['u'].double().numpy() @ L, axis=1) for f in c['families']]
            zn = z.numpy()
            for s in np.unique(zn):
                m = zn == s
                rt = math.sqrt(np.mean([np.mean(mg[m] ** 2) for mg in mags]))
                mt = max(float(mg[m].max()) for mg in mags)
                ok = abs(rt - float(c['rms_target'][m][0])) < 1e-5 and abs(mt - float(c['max_target'][m][0])) < 1e-5
                frows.append(dict(fold=fd, population=pop[c['polar_condition_id']], condition=c['polar_condition_id'],
                                  species=int(s), n_sites=int(m.sum()), families=len(c['families']),
                                  multi=len(c['families']) > 1, source=cond_source(c),
                                  band=band_of(max(float(mg.max()) for mg in mags)),
                                  rms_ref=rt, rms_pred=float(rms[m][0]), max_ref=mt, max_pred=float(mx[m][0]),
                                  rms_ratio=float(rms[m][0]) / rt if rt >= .01 else None,
                                  max_ratio=float(mx[m][0]) / mt if mt >= .01 else None,
                                  target_reproduced=ok))
            # noise RMS: analytic before / after centering, Monte Carlo after centering and after cap projection
            sigma = (mm.ALPHA * (rms.double() + mm.FLOOR)).numpy()
            n = len(z)
            pre = math.sqrt(3 * float(np.mean(sigma ** 2)))
            post = math.sqrt(3 * float((sigma ** 2).sum()) * (1 - 1 / n) / n)
            caps = (mx + mm.FLOOR) * 5.
            mc_c, mc_p, hits = [], [], 0
            for _ in range(32):
                x = noise_draw(z, c['lattice'], rms, mm.ALPHA, mm.FLOOR, g)
                mc_c.append(float((x @ c['lattice']).norm(dim=-1).square().mean().sqrt()))
                y, h = bound_offset(x, c['lattice'], caps)
                hits += int(h)
                mc_p.append(float((y @ c['lattice']).norm(dim=-1).square().mean().sqrt()))
            ref_rms = math.sqrt(np.mean([np.mean(mg ** 2) for mg in mags]))
            rows.append(dict(fold=fd, population=pop[c['polar_condition_id']], condition=c['polar_condition_id'],
                             multi=len(c['families']) > 1, source=cond_source(c), n_sites=n,
                             noise_rms_pre_centering=pre, noise_rms_post_centering_analytic=post,
                             noise_rms_post_centering_mc=float(np.mean(mc_c)), noise_rms_post_cap_mc=float(np.mean(mc_p)),
                             initial_cap_hit_fraction=hits / 32, reference_rms_family_mean=ref_rms,
                             noise_to_reference_rms=float(np.mean(mc_p)) / ref_rms if ref_rms > 0 else None))
        summ = {}
        for p in ('fit', 'internal_val', 'outer_diagnostic'):
            rs = [r for r in frows if r['population'] == p]
            e = dict(species_entries=len(rs), conditions=len({r['condition'] for r in rs}),
                     rms_abs_error=stats(abs(r['rms_pred'] - r['rms_ref']) for r in rs),
                     max_abs_error=stats(abs(r['max_pred'] - r['max_ref']) for r in rs),
                     rms_error_rms=math.sqrt(np.mean([(r['rms_pred'] - r['rms_ref']) ** 2 for r in rs])),
                     max_error_rms=math.sqrt(np.mean([(r['max_pred'] - r['max_ref']) ** 2 for r in rs])),
                     rms_ratio=stats(r['rms_ratio'] for r in rs), max_ratio=stats(r['max_ratio'] for r in rs))
            for key in ('band', 'source', 'multi'):
                e[f'rms_ratio_by_{key}'] = {str(k): stats(r['rms_ratio'] for r in rs if r[key] == k)
                                            for k in sorted({r[key] for r in rs}, key=str)}
                e[f'max_ratio_by_{key}'] = {str(k): stats(r['max_ratio'] for r in rs if r[key] == k)
                                            for k in sorted({r[key] for r in rs}, key=str)}
            nr = [r for r in rows if r['fold'] == fd and r['population'] == p]
            e['noise'] = {k: stats(r[k] for r in nr) for k in ('noise_rms_pre_centering', 'noise_rms_post_centering_analytic',
                                                                 'noise_rms_post_centering_mc', 'noise_rms_post_cap_mc',
                                                                 'initial_cap_hit_fraction', 'noise_to_reference_rms')}
            summ[p] = e
        vals = [float(h['internal_val_loss']) for h in hist]
        per_fold[fd] = dict(report=rep, checkpoint_sha256=sha(d / 'estimator.pt'),
                            checkpoint_matches_report=sha(d / 'estimator.pt') == rep['checkpoint_sha256'],
                            inputs_sha256_matches=rep['inputs_sha256'] == sha(a.inputs),
                            fit_conditions=len(fit), internal_val_conditions=len(val), outer_conditions=len(outer),
                            internal_val_groups=len({c['group'] for c in val}),
                            fit_val_group_overlap=len({c['group'] for c in fit} & {c['group'] for c in val}),
                            history_points=len(hist), val_min_update=int(hist[int(np.argmin(vals))]['update']),
                            selected_equals_history_argmin=int(hist[int(np.argmin(vals))]['update']) == rep['selected_update'],
                            all_targets_reproduced=all(r['target_reproduced'] for r in frows), summary=summ)
        rows_all = frows
        write_csv(a.out / f'estimator_{fd}_species_predictions.csv', rows_all)
    write_csv(a.out / 'estimator_noise_per_condition.csv', rows)
    write_json(a.out / 'estimator_audit.json', dict(
        forward_signature=sig, polar_only_inference=sig == ['self', 'z', 'polar', 'lattice'],
        floor_convention='sigma_i = alpha * (rms_i + floor), floor added before scaling (noise_draw)',
        aggregation='rms: sqrt(mean_f mean_{i in s} |u_f,i L|^2); max: max_f max_{i in s} |u_f,i L| (recomputed in numpy)',
        outer_note='outer_diagnostic rows are reported for calibration only; no selection used them',
        folds=per_fold))
    print(json.dumps({k: dict(sel=v['report']['selected_update'], ok=v['checkpoint_matches_report'],
                              targets=v['all_targets_reproduced']) for k, v in per_fold.items()}, indent=1))


# ====================================================================== D/F/G. flow
class Analytic:
    """Marginal-optimal velocity for one condition (float64)."""

    def __init__(self, c, rms, arm, sigma_e):
        self.L = c['lattice'].double()
        sigma = (mm.ALPHA * (rms.double() + mm.FLOOR))
        n = len(sigma)
        C = torch.eye(n, dtype=torch.float64) - 1. / n
        self.P = torch.linalg.pinv(C @ torch.diag(sigma ** 2) @ C, hermitian=True)
        self.U = torch.stack([f['u'].double() for f in c['families']])
        self.E = torch.stack([f['e'].double() for f in c['families']])
        self.arm, self.sigma_e = arm, sigma_e
        F = len(c['families'])
        if arm == 'M0':
            self.pi = torch.zeros(F, dtype=torch.float64)
            self.pi[c['m0_index']] = 1.
        else:
            self.pi = torch.full((F,), 1. / F, dtype=torch.float64)
        self.modes = [json.dumps([f['mode']['global'].tolist(), f['mode']['site'].tolist()]) for f in c['families']]

    def velocity(self, x, e, t, k):
        x, e = x.double(), e.double()
        logw = torch.log(self.pi.clamp_min(1e-300))
        logw = torch.where(self.pi > 0, logw, torch.full_like(logw, -math.inf))
        d = (x[None] - t * self.U) @ self.L                       # (F, N, 3)
        q = torch.einsum('fna,nm,fma->f', d, self.P, d)
        de = e[None] - t * self.E
        if self.arm == 'M2':
            q = q + de.square().sum((1, 2)) / self.sigma_e ** 2
        else:
            ok = de.flatten(1).norm(dim=1) <= STRAIN_TOL * max(1., float(e.norm()))
            logw = torch.where(ok, logw, torch.full_like(logw, -math.inf))
        if self.arm == 'M3':
            same = torch.tensor([m == self.modes[k] for m in self.modes])
            logw = torch.where(same, logw, torch.full_like(logw, -math.inf))
        logw = logw - q / (2 * (1 - t) ** 2)
        w = torch.softmax(logw, 0)
        vx = torch.einsum('f,fna->na', w, self.U - x[None]) / (1 - t)
        ve = torch.einsum('f,fij->ij', w, self.E - e[None]) / (1 - t)
        return vx, ve, w


def sqerr(vx, ve, tx, te, L):
    return float(((vx - tx) @ L).square().sum(-1).mean()), float((ve - te).square().sum())


def teacher_forced(model, arm, c, sc, sigma_e, an):
    rows = []
    L = c['lattice'].double()
    h = model.polar_context(c['z'], c['polar'], c['lattice'])
    fams = [c['m0_index']] if arm == 'M0' else range(len(c['families']))
    for k in fams:
        f = c['families'][k]
        for t in T_GRID:
            acc = defaultdict(list)
            for r in range(TF_DRAWS):
                g = torch.Generator().manual_seed(tm.draw_seed(c['polar_condition_id'], 1000 * k + r, f'tf{t}'))
                x0 = noise_draw(c['z'], c['lattice'], sc[0], mm.ALPHA, mm.FLOOR, g)
                e0 = (mm.strain_noise(sigma_e, c['lattice'].dtype, 'cpu', g) if arm == 'M2' else c['lattice'].new_zeros(3, 3))
                (x, e), (dx, de) = mm.conditional_target(x0, e0, f['u'], f['e'], t)
                with torch.no_grad():
                    kw = dict(mode=f['mode']) if arm == 'M3' else {}
                    vx, ve = model(c['z'], c['polar'], c['lattice'], x, e, t, h, **kw)
                sx, se, w = an.velocity(x, e, t, k)
                raw = sqerr(vx.double(), ve.double(), dx.double(), de.double(), L)
                apx = sqerr(vx.double(), ve.double(), sx, se, L)
                irr = sqerr(sx, se, dx.double(), de.double(), L)
                for name, v in (('raw', raw), ('approx', apx), ('irreducible', irr)):
                    acc[f'{name}_coordinate'].append(v[0])
                    acc[f'{name}_strain'].append(v[1])
                acc['posterior_true_family'].append(float(w[k]))
                tn = float((dx.double() @ L).square().sum(-1).mean())
                acc['tangent_coordinate_sq'].append(tn)
                cos = float(((vx.double() @ L) * (dx.double() @ L)).sum() / ((vx.double() @ L).norm() * (dx.double() @ L).norm()).clamp_min(1e-12))
                acc['velocity_cosine_to_tangent'].append(cos)
            row = dict(arm=arm, condition=c['polar_condition_id'], family=f['family_id'], category=f['category'],
                       n_families=len(c['families']), t=t, draws=TF_DRAWS)
            row.update({k2: float(np.mean(v)) for k2, v in acc.items()})
            row['decomposition_residual'] = (row['raw_coordinate'] + row['raw_strain']
                                             - (row['approx_coordinate'] + row['approx_strain']
                                                + row['irreducible_coordinate'] + row['irreducible_strain']))
            rows.append(row)
    return rows


@torch.no_grad()
def rollout_record(model, arm, c, sc, sigma_e, mode, x0, e0, steps=64, every=8):
    """Mirror of multimodal.rollout that also keeps the state history (checked against it)."""
    rms, maximum = sc
    caps = (maximum + mm.FLOOR) * 5.
    x, _ = bound_offset(x0, c['lattice'], caps)
    e = e0
    hist = [(0., x.clone(), e.clone())]
    h = model.polar_context(c['z'], c['polar'], c['lattice'])
    kw = dict(mode=mode) if arm == 'M3' else {}

    def field(u, s, t):
        return model(c['z'], c['polar'], c['lattice'], u, s, t, h, **kw)
    hits = sh = 0
    for i in range(steps):
        (x, e), _, hit, s_hit = flow_step(field, (x, e), i, steps, c['lattice'], caps, .30)
        hits += int(hit)
        sh += int(s_hit)
        if (i + 1) % every == 0:
            hist.append(((i + 1) / steps, x.clone(), e.clone()))
    return dict(offset=x, strain=e, cap_hits=hits, strain_cap_hits=sh, history=hist)


class Crystal:
    """Polar-chart crystallographic context of one condition."""

    def __init__(self, c):
        from pymatgen.core import Element
        from data_pipeline import parent_verifier as pv
        from models.stage1.crystal_validity import to_structure
        from models.stage1.lattice import deform
        self.pv, self.to_structure, self.deform = pv, to_structure, deform
        self.c = c
        self.species = [Element.from_Z(int(k)).symbol for k in c['z']]
        self.frac0 = c['polar'].double().numpy()
        self.L = c['lattice'].double().numpy()
        self.ps = to_structure(c['z'], self.frac0, self.L)
        self.polar_ops = pv.cell_operations(self.ps, pv.PRIMARY)
        self.gauges = pv.polar_permutations(self.polar_ops, self.species, self.frac0, self.L)
        self.ref_ops = []
        for f in c['families']:
            s = self.structure(f['u'], f['e'])
            self.ref_ops.append(pv.cell_operations(s, pv.PRIMARY))

    def structure(self, u, e):
        lat = self.deform(self.c['lattice'].double(), e.double()).numpy()
        return self.to_structure(self.c['z'], self.frac0 + u.double().numpy(), lat)

    def gauge_identity(self):
        """Polar ops are parent symmetries: every gauge image of a reference equals the reference."""
        out = []
        for k, f in enumerate(self.c['families']):
            a = (f['u'].double().numpy(), f['e'].double().numpy())
            worst_c = worst_s = 0.
            for perm, w_rot, rot in self.gauges:
                b = self.pv.apply_gauge(*a, perm, w_rot, rot)
                d = self.pv.distances(b, a, self.L)
                worst_c, worst_s = max(worst_c, d['coordinate_rms_angstrom']), max(worst_s, d['strain_frobenius'])
            out.append(dict(family=f['family_id'], gauges=len(self.gauges), polar_ops=len(self.polar_ops),
                            max_coordinate_rms=worst_c, max_strain=worst_s))
        return out

    def evaluate(self, u, e):
        from models.stage1.crystal_validity import geometry
        from models.stage1.validation import symmetry_info
        out = dict(geometry_valid=None, symmetry={}, verified_embedding=False, verify_failure=None,
                   parent_sg_0p01=None, recovered_families=[], reference_distinct_verified=False)
        try:
            s = self.structure(u, e)
        except Exception as exc:
            out['verify_failure'] = f'structure: {type(exc).__name__}'
            return out
        g = geometry(s, self.ps)
        out['geometry_valid'] = bool(g['geometry_valid'])
        for p in SYMPRECS:
            try:
                si = symmetry_info(s, p)
                out['symmetry'][str(p)] = dict(sg=si['space_group'], polar=si['polar'])
            except Exception as exc:
                out['symmetry'][str(p)] = dict(sg=None, polar=None, error=type(exc).__name__)
        s01 = out['symmetry']['0.01']
        out['parent_sg_0p01'] = s01['sg']
        out['nonpolar_0p01'] = s01['polar'] is False
        if out['geometry_valid'] and out['nonpolar_0p01']:
            rec = {}
            try:
                res = self.pv.verify_pair(self.ps, s, rec, source_correspondence=True)
                out['verified_embedding'] = True
                h = res['parent_ops']
                out['recovered_families'] = [self.c['families'][k]['family_id'] for k, r in enumerate(self.ref_ops)
                                             if self.pv.relate(h, r, self.polar_ops, 'equal') is not None]
                out['reference_distinct_verified'] = not out['recovered_families']
            except self.pv.PairFailure as exc:
                out['verify_failure'] = str(exc)
            except Exception as exc:
                out['verify_failure'] = f'{type(exc).__name__}: {exc}'
        return out

    def dist(self, a, b, gauge=False):
        a = (a[0].double().numpy(), a[1].double().numpy())
        b = (b[0].double().numpy(), b[1].double().numpy())
        if not gauge:
            return self.pv.distances(a, b, self.L)
        return self.pv.gauge_min_distances(a, b, self.gauges, self.L)[1]


def endpoint_vs(c, u, e, f):
    from .noise_study import endpoint_metrics
    L = c['lattice'].double()
    p, q = center(u.double()) @ L, f['u'].double() @ L
    se = float((e.double() - f['e'].double()).norm())
    m = endpoint_metrics(p, q, se)
    qn2 = float(q.square().sum(-1).mean())
    en2 = float(f['e'].double().square().sum())
    m['coordinate_skill'] = 1 - m['rmsd'] ** 2 / qn2 if math.sqrt(qn2) >= .01 else None
    m['strain_skill'] = 1 - se ** 2 / en2 if math.sqrt(en2) >= 1e-3 else None
    m['joint_skill'] = 1 - (m['rmsd'] ** 2 + se ** 2) / (qn2 + en2) if (qn2 + en2) > 0 else None
    m['joint_distance'] = math.hypot(m['rmsd'], se)
    return m


def audit_flow(a):
    conds = {c['polar_condition_id']: c for c in tm.load_conditions(a.inputs)}
    ids = json.loads(a.conditions.read_text(encoding='utf-8'))
    est, eck = tm.load_estimator(a.estimator)
    est_sha = sha(a.estimator)
    out = a.out
    tf_rows, cand_rows, cond_rows, fam_rows, failures, run_info = [], [], [], [], [], {}
    raw_store = {}
    crystal = {cid: Crystal(conds[cid]) for cid in ids}
    gauge_rows = [dict(condition=cid, **r) for cid in ids for r in crystal[cid].gauge_identity()]
    # endpoint reconstruction: deform == lattice_from_strain (Gram), periodic wrap invariance of the structure
    from data_pipeline.verify_ricci_pairs import lattice_from_strain
    recon = []
    for cid in ids:
        c = conds[cid]
        for f in c['families']:
            L = c['lattice'].double()
            d1 = crystal[cid].deform(L, f['e'].double()).numpy()
            d2 = lattice_from_strain(L.numpy(), f['e'].double().numpy())
            recon.append(dict(condition=cid, family=f['family_id'],
                              gram_relative=float(np.abs(d1 @ d1.T - d2 @ d2.T).max() / np.abs(d2 @ d2.T).max()),
                              centered_u_mean_abs=float(f['u'].double().mean(0).abs().max())))
    smoke_ref = None
    if a.compare_infer and a.compare_infer.exists():
        smoke_ref = {(r['run'], r['condition'], r['draw']): r for r in
                     json.loads(a.compare_infer.read_text(encoding='utf-8'))['rows']}
    infer_mismatch = []
    for run in a.runs:
        model, ck = tm.load_flow(run / 'last.pt')
        cfg = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        hist = list(csv.DictReader((run / 'history.csv').open(encoding='utf-8')))
        arm, sigma_e = ck['arm'], ck['sigma_e']
        run_info[arm] = dict(run=str(run), checkpoint_sha256=sha(run / 'last.pt'), config=cfg,
                             estimator_sha256_recorded=ck['estimator_sha256'],
                             estimator_shared=ck['estimator_sha256'] == est_sha == cfg['estimator_sha256'],
                             estimator_fold_matches=eck['fold'] == ck['fold'],
                             parameters_finite=all(bool(torch.isfinite(v).all()) for v in ck['model'].values()),
                             history_finite=all(math.isfinite(float(h['loss'])) for h in hist),
                             history=dict(first=hist[0], last=hist[-1], points=len(hist)),
                             initial_parameters_sha256=cfg['initial_parameters_sha256'])
        for cid in ids:
            c = conds[cid]
            with torch.no_grad():
                sc = est(c['z'], c['polar'], c['lattice'])
            an = Analytic(c, sc[0], arm, sigma_e)
            tf_rows += teacher_forced(model, arm, c, sc, sigma_e, an)
            n = len(c['families'])
            draws = [('N0', j) for j in (range(n) if arm == 'M3' else [0])] + [('stochastic', j) for j in range(a.k)]
            cands = []
            for kind, j in draws:
                if kind == 'N0':
                    x0, e0 = c['lattice'].new_zeros(len(c['z']), 3), c['lattice'].new_zeros(3, 3)
                    fam_k = j if arm == 'M3' else None
                else:
                    gx = torch.Generator().manual_seed(tm.draw_seed(cid, j, 'coordinate'))
                    ge = torch.Generator().manual_seed(tm.draw_seed(cid, j, 'strain'))
                    x0 = mm.noise_draw(c['z'], c['lattice'], sc[0], mm.ALPHA, mm.FLOOR, gx)
                    e0 = (mm.strain_noise(sigma_e, c['lattice'].dtype, 'cpu', ge) if arm == 'M2'
                          else c['lattice'].new_zeros(3, 3))
                    fam_k = j % n if arm == 'M3' else None
                mode = c['families'][fam_k]['mode'] if fam_k is not None else None
                try:
                    r = rollout_record(model, arm, c, sc, sigma_e, mode, x0, e0)
                    ref = mm.rollout(model, arm, c, sc, sigma_e, mode=mode, steps=64, initial=(x0, e0))
                    same = bool(torch.equal(ref['offset'], r['offset']) and torch.equal(ref['strain'], r['strain']))
                    finite, err = True, None
                except FloatingPointError as exc:
                    r, same, finite, err = None, None, False, str(exc)
                row = dict(arm=arm, condition=cid, kind=kind, draw=j, n_families=n, multi=n > 1,
                           conditioned_family=c['families'][fam_k]['family_id'] if fam_k is not None else None,
                           finite=finite, error=err, rollout_equals_reference_implementation=same)
                if r is not None:
                    row.update(cap_hits=r['cap_hits'], strain_cap_hits=r['strain_cap_hits'],
                               initial_coordinate_rms=float((x0 @ c['lattice']).norm(dim=-1).square().mean().sqrt()),
                               initial_strain_norm=float(e0.norm()),
                               predicted_rms=float((r['offset'] @ c['lattice']).norm(dim=-1).square().mean().sqrt()),
                               predicted_strain_norm=float(r['strain'].norm()))
                    per = [endpoint_vs(c, r['offset'], r['strain'], f) for f in c['families']]
                    kbest = int(np.argmin([m['joint_distance'] for m in per]))
                    row.update(nearest_family=c['families'][kbest]['family_id'],
                               nearest_category=c['families'][kbest]['category'],
                               **{f'nearest_{k2}': v for k2, v in per[kbest].items()})
                    if fam_k is not None:
                        row.update({f'conditioned_{k2}': v for k2, v in per[fam_k].items()})
                    row['per_family_joint_distance'] = [m['joint_distance'] for m in per]
                    row.update(crystal[cid].evaluate(r['offset'], r['strain']))
                    row['symmetry'] = json.dumps(row['symmetry'])
                    if kind == 'stochastic' and smoke_ref is not None:
                        s0 = smoke_ref.get((run.name, cid, j))
                        if s0 is not None and (abs(s0['nearest_joint_distance'] - per[kbest]['joint_distance']) > 1e-6
                                               or s0['cap_hits'] != r['cap_hits']):
                            infer_mismatch.append(dict(run=run.name, condition=cid, draw=j))
                    cands.append((row, r, x0, e0))
                cand_rows.append(row)
                raw_store[f'{arm}|{cid}|{kind}|{j}'] = dict(
                    x0=x0.tolist(), e0=e0.tolist(),
                    history=[(t, x.tolist(), e.tolist()) for t, x, e in r['history']] if r else None)
            # per-condition and per-family tables (stochastic draws only; N0 separate)
            st = [(row, r) for row, r, _, _ in cands if row['kind'] == 'stochastic']
            fams = [f['family_id'] for f in c['families']]
            dup = 0
            for i, (ri, xi) in enumerate(st):
                for rj, xj in st[:i]:
                    d = crystal[cid].dist((xi['offset'], xi['strain']), (xj['offset'], xj['strain']), gauge=True)
                    if d['joint_gamma_1'] < DUP_TOL:
                        dup += 1
                        break
            near = Counter(row['nearest_family'] for row, _ in st)
            cond_rows.append(dict(
                arm=arm, condition=cid, n_families=n, multi=n > 1, source=cond_source(c), attempted=a.k,
                generated=len(st), finite=sum(row['finite'] for row, _ in st),
                cap_activated=sum(row.get('cap_hits', 0) > 0 for row, _ in st),
                strain_cap_activated=sum(row.get('strain_cap_hits', 0) > 0 for row, _ in st),
                geometry_invalid=sum(row.get('geometry_valid') is False for row, _ in st),
                polar_0p01=sum(row.get('nonpolar_0p01') is False for row, _ in st),
                nonpolar_0p01=sum(bool(row.get('nonpolar_0p01')) for row, _ in st),
                geometry_valid_nonpolar_0p01=sum(bool(row.get('nonpolar_0p01')) and bool(row.get('geometry_valid'))
                                                 for row, _ in st),
                verified_embedding=sum(row.get('verified_embedding', False) for row, _ in st),
                verified_family_recovered=len({f for row, _ in st for f in row.get('recovered_families', [])}),
                reference_distinct_verified=sum(row.get('reference_distinct_verified', False) for row, _ in st),
                family_coverage_nearest=len(set(near) & set(fams)) / n,
                top_family_share=max(near.values()) / len(st) if st else None,
                duplicate_candidates=dup, duplicate_rate=dup / len(st) if st else None,
                mean_candidate_to_reference=float(np.mean([row['nearest_joint_distance'] for row, _ in st])) if st else None,
                mean_reference_to_candidate=float(np.mean([min(row['per_family_joint_distance'][k] for row, _ in st)
                                                           for k in range(n)])) if st else None,
                mean_nearest_coordinate_skill=stats(row['nearest_coordinate_skill'] for row, _ in st).get('mean'),
                mean_nearest_cosine=stats(row['nearest_cosine'] for row, _ in st).get('mean'),
                mean_nearest_amplitude_ratio=stats(row['nearest_amplitude_ratio'] for row, _ in st).get('mean'),
                mean_nearest_strain_error=stats(row['nearest_strain_error'] for row, _ in st).get('mean'),
                m3_conditioned_is_nearest=(sum(row['conditioned_family'] == row['nearest_family'] for row, _ in st)
                                           if arm == 'M3' else None)))
            for k, f in enumerate(c['families']):
                ds = [row['per_family_joint_distance'][k] for row, _ in st]
                fam_rows.append(dict(arm=arm, condition=cid, family=f['family_id'], category=f['category'], n_families=n,
                                     reference_rms=float((f['u'].double() @ c['lattice'].double()).norm(dim=-1).square().mean().sqrt()),
                                     reference_strain=float(f['e'].norm()),
                                     candidates_nearest=near.get(f['family_id'], 0),
                                     reference_to_candidate_min=min(ds) if ds else None,
                                     verified_recovered=sum(f['family_id'] in row.get('recovered_families', []) for row, _ in st),
                                     m3_conditioned_draws=(sum(row['conditioned_family'] == f['family_id'] for row, _ in st)
                                                           if arm == 'M3' else None),
                                     m3_conditioned_mean_joint_distance=(
                                         float(np.mean([row['conditioned_joint_distance'] for row, _ in st
                                                        if row['conditioned_family'] == f['family_id']]))
                                         if arm == 'M3' else None)))
            # representative failure cases: worst nearest distance per arm/condition; any nonfinite
            if st:
                worst = max(st, key=lambda x: x[0]['nearest_joint_distance'])[0]
                failures.append(dict(reason='largest candidate-to-reference distance', arm=arm, condition=cid,
                                     kind=worst['kind'], draw=worst['draw'],
                                     key=f"{arm}|{cid}|{worst['kind']}|{worst['draw']}"))
            for row, r, _, _ in cands:
                if not row['finite'] or row.get('verify_failure') not in (None, 'parent_is_polar'):
                    failures.append(dict(reason=row.get('error') or row.get('verify_failure'), arm=arm, condition=cid,
                                         kind=row['kind'], draw=row['draw'], key=f"{arm}|{cid}|{row['kind']}|{row['draw']}"))
    fail_cases = []
    for fl in failures:
        arm_, cid, kind, j = fl['key'].split('|')
        c = conds[cid]
        rs = raw_store[fl['key']]
        fail_cases.append(dict(fl, z=c['z'].tolist(), polar=c['polar'].tolist(), lattice=c['lattice'].tolist(),
                               references=[dict(family=f['family_id'], u=f['u'].tolist(), e=f['e'].tolist())
                                           for f in c['families']], **rs))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'teacher_forced.csv', tf_rows)
    write_csv(out / 'candidates.csv', cand_rows)
    write_csv(out / 'per_condition.csv', cond_rows)
    write_csv(out / 'per_family.csv', fam_rows)
    write_csv(out / 'gauge_identity.csv', gauge_rows)
    write_csv(out / 'reconstruction.csv', recon)
    write_json(out / 'failure_cases.json', fail_cases)
    with gzip.open(out / 'raw_states.json.gz', 'wt', encoding='utf-8') as fh:
        json.dump(raw_store, fh)

    def agg(rows, key):
        res = {}
        for arm in sorted({r['arm'] for r in rows}):
            rs = [r for r in rows if r['arm'] == arm]
            res[arm] = {str(v): dict(conditions=sum(1 for r in rs if r[key] == v),
                                     **{m: float(np.mean([r[m] for r in rs if r[key] == v and r[m] is not None]))
                                        for m in ('family_coverage_nearest', 'top_family_share', 'mean_candidate_to_reference',
                                                  'mean_reference_to_candidate', 'duplicate_rate')
                                        if any(r[m] is not None for r in rs if r[key] == v)},
                                     **{m: int(sum(r[m] for r in rs if r[key] == v))
                                        for m in ('generated', 'finite', 'cap_activated', 'geometry_invalid', 'polar_0p01',
                                                  'nonpolar_0p01', 'geometry_valid_nonpolar_0p01', 'verified_embedding',
                                                  'reference_distinct_verified')})
                        for v in sorted({r[key] for r in rs}, key=str)}
        return res
    tf_sum = {}
    for arm in sorted({r['arm'] for r in tf_rows}):
        rs = [r for r in tf_rows if r['arm'] == arm]
        tf_sum[arm] = {str(t): {m: float(np.mean([r[m] for r in rs if r['t'] == t]))
                                for m in ('raw_coordinate', 'raw_strain', 'approx_coordinate', 'approx_strain',
                                          'irreducible_coordinate', 'irreducible_strain', 'posterior_true_family',
                                          'tangent_coordinate_sq', 'velocity_cosine_to_tangent', 'decomposition_residual')}
                       for t in T_GRID}
    n0 = [r for r in cand_rows if r['kind'] == 'N0']
    summary = dict(label=a.label, conditions=ids, k=a.k, steps=64, estimator=str(a.estimator), estimator_sha256=est_sha,
                   runs=run_info, teacher_forced_by_t=tf_sum,
                   by_multi=agg(cond_rows, 'multi'), by_source=agg(cond_rows, 'source'),
                   n0=[{k2: r.get(k2) for k2 in ('arm', 'condition', 'draw', 'conditioned_family', 'finite', 'nearest_family',
                                                'nearest_joint_distance', 'nearest_coordinate_skill', 'nearest_cosine',
                                                'nearest_amplitude_ratio', 'nonpolar_0p01', 'verified_embedding')} for r in n0],
                   checks=dict(all_candidates_finite=all(r['finite'] for r in cand_rows),
                               rollout_mirror_identical=all(r['rollout_equals_reference_implementation'] for r in cand_rows
                                                            if r['finite']),
                               smoke_infer_reproduced=(not infer_mismatch) if smoke_ref is not None else None,
                               smoke_infer_mismatches=infer_mismatch,
                               estimator_shared_all_arms=all(v['estimator_shared'] for v in run_info.values()),
                               gauge_identity_max_coordinate=max(r['max_coordinate_rms'] for r in gauge_rows),
                               gauge_identity_max_strain=max(r['max_strain'] for r in gauge_rows),
                               reconstruction_max_gram_relative=max(r['gram_relative'] for r in recon),
                               max_abs_decomposition_residual_relative=max(
                                   abs(r['decomposition_residual']) / max(r['raw_coordinate'] + r['raw_strain'], 1e-12)
                                   for r in tf_rows)))
    write_json(out / 'summary.json', summary)
    print(json.dumps(dict(checks=summary['checks'], by_multi=summary['by_multi']), indent=1, default=_default))


# ====================================================================== compare
def compare(a):
    x = torch.load(a.a / a.checkpoint, map_location='cpu', weights_only=False)
    y = torch.load(a.b / a.checkpoint, map_location='cpu', weights_only=False)
    sx, sy = x['model'], y['model']
    diff = {k: float((sx[k].double() - sy[k].double()).abs().max()) for k in sx}
    h = {}
    for name in ('history.csv',):
        pa, pb = a.a / name, a.b / name
        if pa.exists() and pb.exists():
            ra, rb = list(csv.DictReader(pa.open())), list(csv.DictReader(pb.open()))
            keys = [k for k in ra[0] if k != 'wall_seconds']
            h[name] = all(all(r1[k] == r2[k] for k in keys) for r1, r2 in zip(ra, rb)) and len(ra) == len(rb)
    res = dict(a=str(a.a), b=str(a.b), tensors_equal=all(v == 0 for v in diff.values()),
               max_abs_parameter_difference=max(diff.values()), history_equal_excluding_wall_time=h,
               a_sha256=sha(a.a / a.checkpoint), b_sha256=sha(a.b / a.checkpoint))
    print(json.dumps(res))
    if a.out:
        rows = json.loads(a.out.read_text()) if a.out.exists() else []
        rows.append(res)
        write_json(a.out, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('data')
    d.add_argument('--inputs', type=Path, required=True)
    d.add_argument('--db', type=Path, default=Path('stage1_multimodal_results/parent_database/v1_2026-12-13'))
    d.add_argument('--folds', type=Path, default=Path('trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json'))
    d.add_argument('--manifest', type=Path, default=Path('data/raw/manifest.json'))
    d.add_argument('--runs', type=Path, nargs='*', default=[])
    d.add_argument('--out', type=Path, required=True)
    e = sub.add_parser('estimator')
    e.add_argument('--inputs', type=Path, required=True)
    e.add_argument('--estimators', type=Path, required=True)
    e.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('flow')
    f.add_argument('--inputs', type=Path, required=True)
    f.add_argument('--runs', type=Path, nargs='+', required=True)
    f.add_argument('--estimator', type=Path, required=True)
    f.add_argument('--conditions', type=Path, required=True)
    f.add_argument('--label', required=True)
    f.add_argument('--k', type=int, default=12)
    f.add_argument('--compare-infer', type=Path)
    f.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('compare')
    c.add_argument('--a', type=Path, required=True)
    c.add_argument('--b', type=Path, required=True)
    c.add_argument('--checkpoint', default='last.pt')
    c.add_argument('--out', type=Path)
    for s in (d, e, f, c):
        s.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dict(data=audit_data, estimator=audit_estimator, flow=audit_flow, compare=compare)[a.cmd](a)


if __name__ == '__main__':
    main()
