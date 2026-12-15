"""Post-audit corrective validation: extended controlled overfit diagnostics (evaluation only).

Runs after `multimodal_audit flow` has audited one checkpoint set (same training subset,
estimator, draws). Training-subset diagnostics assess fitting competence only; no checkpoint
selection or hyperparameter change is made from them, and no outer-fold condition is used.

  diagnostics  per checkpoint set, from the audit's raw_states.json.gz:
                 * reference positive control: each exact reference (u, E) through the same
                   reconstruction / symmetry / verify_pair pipeline as generated candidates
                 * oracle-field rollout: the marginal-optimal field (multimodal_audit.Analytic, float64)
                   integrated from the SAME initial draws with the same Euler-64 / caps; its endpoint
                   error is what the source noise leaves with a perfect field (solver + noise), the
                   learned-minus-oracle error is attributed to the learned field.  For arms without
                   strain noise the strain-consistency mask of Analytic is dropped in the rollout
                   (posterior over coordinates only; the mask empties off the training support)
                 * source-noise retention beta = <r, x0> / <x0, x0> (centered Cartesian),
                   r = endpoint - nearest reference: 0 = noise fully removed, 1 = noise carried through
                 * M3 oracle-mode separation: gauge-minimized joint distance between N0 outputs
                   conditioned on different families vs the distance between their references
  duplicates   candidate duplicate counts of an audited run set recomputed with the pre-fix
               (lab-frame conjugation) and the corrected gauge action; the pre-fix count must
               reproduce the audit's per_condition.csv
  collect      one table across checkpoints (training loss, teacher-forced approximation error,
               N0 / stochastic endpoint error, coverage, verified recovery, oracle comparison)
"""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import multimodal as mm
from . import multimodal_audit as ma
from . import train_multimodal as tm
from .flow import bound_offset, center, flow_step


def read_csv(path):
    with open(path, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Oracle(ma.Analytic):
    """Analytic marginal-optimal field for rollouts (strain mask dropped for arms without strain noise)."""

    def velocity(self, x, e, t, k):
        if self.arm == 'M2':
            return super().velocity(x, e, t, k)
        x, e = x.double(), e.double()
        logw = torch.where(self.pi > 0, torch.log(self.pi.clamp_min(1e-300)), torch.full_like(self.pi, -math.inf))
        d = (x[None] - t * self.U) @ self.L
        q = torch.einsum('fna,nm,fma->f', d, self.P, d)
        if self.arm == 'M3':
            same = torch.tensor([m == self.modes[k] for m in self.modes])
            logw = torch.where(same, logw, torch.full_like(logw, -math.inf))
        w = torch.softmax(logw - q / (2 * (1 - t) ** 2), 0)
        return (torch.einsum('f,fna->na', w, self.U - x[None]) / (1 - t),
                torch.einsum('f,fij->ij', w, self.E - e[None]) / (1 - t), w)


def oracle_rollout(c, sc, an, k, x0, e0, steps=64):
    rms, maximum = sc
    L = c['lattice'].double()
    caps = ((maximum + mm.FLOOR) * 5.).double()
    x, _ = bound_offset(x0.double(), L, caps)
    e = e0.double()

    def field(u, s, t):
        vx, ve, _ = an.velocity(u, s, t, k if k is not None else 0)
        return vx, ve
    for i in range(steps):
        (x, e), _, _, _ = flow_step(field, (x, e), i, steps, L, caps, .30)
    return x, e


def retention(x0, x1, ref_u, L):
    x0c = center(x0.double()) @ L
    r = (center(x1.double()) - ref_u.double()) @ L
    den = float(x0c.square().sum())
    return float((r * x0c).sum()) / den if den > 0 else None


def diagnostics(a):
    conds = {c['polar_condition_id']: c for c in tm.load_conditions(a.inputs)}
    ids = json.loads(a.conditions.read_text(encoding='utf-8'))
    est, _ = tm.load_estimator(a.estimator)
    with gzip.open(a.audit / 'raw_states.json.gz', 'rt', encoding='utf-8') as fh:
        raw = json.load(fh)
    cand = read_csv(a.audit / 'candidates.csv')
    sigma = {}
    for run in a.runs:
        ck = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
        sigma[ck['arm']] = ck['sigma_e']
    crystal = {cid: ma.Crystal(conds[cid]) for cid in ids}
    # ---- positive control (independent of the model)
    pos = []
    for cid in ids:
        for f in conds[cid]['families']:
            ev = crystal[cid].evaluate(f['u'], f['e'])
            pos.append(dict(condition=cid, family=f['family_id'], category=f['category'],
                            geometry_valid=ev['geometry_valid'], parent_sg_0p01=ev['parent_sg_0p01'],
                            reference_parent_sg=f['parent_sg'], nonpolar_0p01=ev.get('nonpolar_0p01'),
                            verified_embedding=ev['verified_embedding'], verify_failure=ev['verify_failure'],
                            recovered_families=';'.join(ev['recovered_families']),
                            recovers_itself=f['family_id'] in ev['recovered_families'],
                            recovers_other=bool(set(ev['recovered_families']) - {f['family_id']})))
    # ---- per candidate: oracle rollout + retention
    rows = []
    for r in cand:
        if r['finite'] != 'True':
            continue
        arm, cid, kind, j = r['arm'], r['condition'], r['kind'], int(r['draw'])
        c = conds[cid]
        L = c['lattice'].double()
        st = raw[f'{arm}|{cid}|{kind}|{j}']
        x0, e0 = torch.tensor(st['x0'], dtype=c['lattice'].dtype), torch.tensor(st['e0'], dtype=c['lattice'].dtype)
        x1, e1 = torch.tensor(st['history'][-1][1]), torch.tensor(st['history'][-1][2])
        with torch.no_grad():
            sc = est(c['z'], c['polar'], c['lattice'])
        an = Oracle(c, sc[0], arm, sigma[arm])
        fam_ids = [f['family_id'] for f in c['families']]
        k = fam_ids.index(r['conditioned_family']) if r['conditioned_family'] else None
        ox, oe = oracle_rollout(c, sc, an, k, x0, e0)
        per = [ma.endpoint_vs(c, ox.float(), oe.float(), f) for f in c['families']]
        kb = int(np.argmin([m['joint_distance'] for m in per]))
        kn = fam_ids.index(r['nearest_family'])
        rows.append(dict(arm=arm, condition=cid, kind=kind, draw=j, n_families=len(fam_ids),
                         conditioned_family=r['conditioned_family'] or None,
                         learned_nearest_family=r['nearest_family'], learned_joint_distance=fnum(r['nearest_joint_distance']),
                         learned_rmsd=fnum(r['nearest_rmsd']), learned_strain_error=fnum(r['nearest_strain_error']),
                         oracle_nearest_family=fam_ids[kb], oracle_joint_distance=per[kb]['joint_distance'],
                         oracle_rmsd=per[kb]['rmsd'], oracle_strain_error=per[kb]['strain_error'],
                         learned_minus_oracle_joint=fnum(r['nearest_joint_distance']) - per[kb]['joint_distance'],
                         initial_coordinate_rms=fnum(r['initial_coordinate_rms']),
                         learned_noise_retention=retention(x0, x1, c['families'][kn]['u'], L),
                         oracle_noise_retention=retention(x0, ox, c['families'][kb]['u'], L)))
    # ---- M3 oracle-mode separation (N0, one output per conditioned family)
    sep = []
    for cid in ids:
        c = conds[cid]
        n = len(c['families'])
        key = lambda j: f'M3|{cid}|N0|{j}'
        if n < 2 or key(0) not in raw:
            continue
        outs = [(torch.tensor(raw[key(j)]['history'][-1][1]), torch.tensor(raw[key(j)]['history'][-1][2])) for j in range(n)]
        for i in range(n):
            for j in range(i):
                fi, fj = c['families'][i], c['families'][j]
                d_out = crystal[cid].dist(outs[i], outs[j], gauge=True)['joint_gamma_1']
                d_ref = crystal[cid].dist((fi['u'], fi['e']), (fj['u'], fj['e']), gauge=True)['joint_gamma_1']
                sep.append(dict(condition=cid, family_i=fi['family_id'], family_j=fj['family_id'],
                                output_distance=d_out, reference_distance=d_ref,
                                separation_ratio=d_out / d_ref if d_ref > 0 else None))
    a.out.mkdir(parents=True, exist_ok=True)
    ma.write_csv(a.out / 'positive_control.csv', pos)
    ma.write_csv(a.out / 'oracle_rollout.csv', rows)
    if sep:
        ma.write_csv(a.out / 'm3_mode_separation.csv', sep)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None
    summ = dict(positive_control=dict(references=len(pos), geometry_valid=sum(bool(p['geometry_valid']) for p in pos),
                                      verified=sum(p['verified_embedding'] for p in pos),
                                      recovers_itself=sum(p['recovers_itself'] for p in pos),
                                      recovers_other=sum(p['recovers_other'] for p in pos),
                                      sg_matches_reference=sum(p['parent_sg_0p01'] == p['reference_parent_sg'] for p in pos)),
                by_arm_kind={})
    for arm in sorted({r['arm'] for r in rows}):
        for kind in ('N0', 'stochastic'):
            rs = [r for r in rows if r['arm'] == arm and r['kind'] == kind]
            if rs:
                summ['by_arm_kind'][f'{arm}|{kind}'] = dict(
                    n=len(rs), learned_joint=mean(r['learned_joint_distance'] for r in rs),
                    oracle_joint=mean(r['oracle_joint_distance'] for r in rs),
                    learned_rmsd=mean(r['learned_rmsd'] for r in rs), oracle_rmsd=mean(r['oracle_rmsd'] for r in rs),
                    learned_noise_retention=mean(r['learned_noise_retention'] for r in rs),
                    oracle_noise_retention=mean(r['oracle_noise_retention'] for r in rs),
                    same_nearest_family_as_oracle=sum(r['learned_nearest_family'] == r['oracle_nearest_family'] for r in rs))
    summ['m3_mode_separation'] = dict(pairs=len(sep), mean_ratio=mean(s['separation_ratio'] for s in sep),
                                      min_ratio=min((s['separation_ratio'] for s in sep if s['separation_ratio'] is not None),
                                                    default=None))
    ma.write_json(a.out / 'diagnostics_summary.json', summ)
    print(json.dumps(summ, indent=1, default=str))


def duplicates(a):
    from data_pipeline import parent_verifier as pv
    conds = {c['polar_condition_id']: c for c in tm.load_conditions(a.inputs)}
    with gzip.open(a.audit / 'raw_states.json.gz', 'rt', encoding='utf-8') as fh:
        raw = json.load(fh)
    audited = {(r['arm'], r['condition']): int(r['duplicate_candidates']) for r in read_csv(a.audit / 'per_condition.csv')}
    cand = read_csv(a.audit / 'candidates.csv')

    def legacy(cr):
        gauges = [(p, w, np.linalg.inv(cr.L) @ w.T @ cr.L) for p, w, _ in cr.gauges]

        def apply(u, e, perm, w, rot):
            new = np.empty_like(u)
            new[perm] = u @ w.T
            return new, rot.T @ e @ rot
        return gauges, apply
    out = []
    for (arm, cid), n_audit in sorted(audited.items()):
        cr = ma.Crystal(conds[cid])
        keys = [f"{arm}|{cid}|stochastic|{r['draw']}" for r in cand
                if r['arm'] == arm and r['condition'] == cid and r['kind'] == 'stochastic' and r['finite'] == 'True']
        st = [(np.asarray(raw[k]['history'][-1][1], float), np.asarray(raw[k]['history'][-1][2], float)) for k in keys]
        res = {}
        for name in ('legacy', 'corrected'):
            gauges, apply = legacy(cr) if name == 'legacy' else (cr.gauges, pv.apply_gauge)
            dup, pairs_close = 0, []
            for i in range(len(st)):
                for j in range(i):
                    d = min([pv.distances(st[i], st[j], cr.L)['joint_gamma_1']] +
                            [pv.distances(apply(*st[i], *g), st[j], cr.L)['joint_gamma_1'] for g in gauges])
                    pairs_close.append(d)
                hit = any(pairs_close[-k - 1] < ma.DUP_TOL for k in range(i)) if i else False
                dup += int(hit)
            res[name] = dict(duplicates=dup, min_pair_distance=min(pairs_close) if pairs_close else None)
        out.append(dict(arm=arm, condition=cid, candidates=len(st), audited_duplicates=n_audit,
                        legacy_duplicates=res['legacy']['duplicates'], corrected_duplicates=res['corrected']['duplicates'],
                        legacy_reproduces_audit=res['legacy']['duplicates'] == n_audit,
                        legacy_min_pair_distance=res['legacy']['min_pair_distance'],
                        corrected_min_pair_distance=res['corrected']['min_pair_distance']))
    a.out.mkdir(parents=True, exist_ok=True)
    ma.write_csv(a.out / 'duplicates_regauged.csv', out)
    s = dict(rows=len(out), legacy_reproduces_audit=all(r['legacy_reproduces_audit'] for r in out),
             changed=sum(r['legacy_duplicates'] != r['corrected_duplicates'] for r in out),
             increased=sum(r['corrected_duplicates'] > r['legacy_duplicates'] for r in out),
             decreased=sum(r['corrected_duplicates'] < r['legacy_duplicates'] for r in out),
             total_legacy=sum(r['legacy_duplicates'] for r in out), total_corrected=sum(r['corrected_duplicates'] for r in out))
    ma.write_json(a.out / 'duplicates_summary.json', s)
    print(json.dumps(s, indent=1))


def collect(a):
    rows = []
    for step_dir in sorted(a.root.glob('update_*')):
        step = int(step_dir.name.split('_')[1])
        summ = json.loads((step_dir / 'audit' / 'summary.json').read_text(encoding='utf-8'))
        diag = json.loads((step_dir / 'diagnostics' / 'diagnostics_summary.json').read_text(encoding='utf-8'))
        cand = read_csv(step_dir / 'audit' / 'candidates.csv')
        cond = read_csv(step_dir / 'audit' / 'per_condition.csv')
        for arm, info in sorted(summ['runs'].items()):
            hist = info['history']['last']
            tf = summ['teacher_forced_by_t'][arm]
            row = dict(update=step, arm=arm, train_loss_last_window=fnum(hist['loss']),
                       tf_approx_mean=float(np.mean([v['approx_coordinate'] + v['approx_strain'] for v in tf.values()])),
                       tf_irreducible_mean=float(np.mean([v['irreducible_coordinate'] + v['irreducible_strain'] for v in tf.values()])),
                       tf_approx_t095=tf['0.95']['approx_coordinate'] + tf['0.95']['approx_strain'],
                       tf_posterior_true_family_t095=tf['0.95']['posterior_true_family'])
            for kind in ('N0', 'stochastic'):
                cs = [r for r in cand if r['arm'] == arm and r['kind'] == kind and r['finite'] == 'True']
                row[f'{kind}_mean_joint_distance'] = float(np.mean([fnum(r['nearest_joint_distance']) for r in cs])) if cs else None
                row[f'{kind}_verified'] = sum(r.get('verified_embedding') == 'True' for r in cs)
                row[f'{kind}_nonpolar_0p01'] = sum(r.get('nonpolar_0p01') == 'True' for r in cs)
                d = diag['by_arm_kind'].get(f'{arm}|{kind}', {})
                row[f'{kind}_oracle_joint_distance'] = d.get('oracle_joint')
                row[f'{kind}_noise_retention'] = d.get('learned_noise_retention')
                row[f'{kind}_oracle_noise_retention'] = d.get('oracle_noise_retention')
            cr = [r for r in cond if r['arm'] == arm]
            row['stochastic_family_coverage_nearest'] = float(np.mean([fnum(r['family_coverage_nearest']) for r in cr]))
            row['stochastic_verified_family_recovered'] = sum(int(r['verified_family_recovered']) for r in cr)
            row['stochastic_duplicate_rate'] = float(np.mean([fnum(r['duplicate_rate']) for r in cr]))
            if arm == 'M3':
                row['m3_conditioned_is_nearest'] = sum(int(r['m3_conditioned_is_nearest']) for r in cr)
                row['m3_mode_separation_mean_ratio'] = diag['m3_mode_separation']['mean_ratio']
            rows.append(row)
    ma.write_csv(a.out / 'overfit_trajectory.csv', rows)
    ma.write_json(a.out / 'overfit_trajectory.json', rows)
    print(json.dumps(rows, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('diagnostics')
    d.add_argument('--inputs', type=Path, required=True)
    d.add_argument('--estimator', type=Path, required=True)
    d.add_argument('--conditions', type=Path, required=True)
    d.add_argument('--runs', type=Path, nargs='+', required=True)
    d.add_argument('--audit', type=Path, required=True, help='multimodal_audit flow output of the same runs')
    d.add_argument('--out', type=Path, required=True)
    u = sub.add_parser('duplicates')
    u.add_argument('--inputs', type=Path, required=True)
    u.add_argument('--audit', type=Path, required=True)
    u.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('collect')
    c.add_argument('--root', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    for s in (d, u, c):
        s.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dict(diagnostics=diagnostics, duplicates=duplicates, collect=collect)[a.cmd](a)


if __name__ == '__main__':
    main()
