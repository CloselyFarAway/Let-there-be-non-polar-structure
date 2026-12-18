"""Stage 1 multimodal: frozen magnitude estimator, arm fitting (smoke scale) and inference smoke.

  estimator  one per fold, seed 42, training-fold conditions only; checkpoint chosen on an
             internal grouped validation split (never the outer fold)
  flow       M0-M3 on a frozen estimator; uniform condition then family (M0: frozen reference)
  infer      K candidates per condition with common Gaussian draws across arms
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from . import multimodal as mm
from .train_flow import state_digest

VALID_MOD = 6   # internal validation: groups with sha256(group) % 6 == 0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_conditions(path, dtype=torch.float32):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))['conditions']
    out = []
    for r in rows:
        c = dict(r)
        c['z'] = torch.tensor(r['z'], dtype=torch.long)
        c['polar'] = torch.tensor(r['polar'], dtype=dtype)
        c['lattice'] = torch.tensor(r['lattice'], dtype=dtype)
        fams = []
        for f in r['families']:
            g = dict(f)
            g['u'] = torch.tensor(f['u'], dtype=dtype)
            g['e'] = torch.tensor(f['e'], dtype=dtype)
            g['mode'] = {'global': torch.tensor(f['mode']['global_'], dtype=dtype)[None],
                         'site': torch.tensor(f['mode']['site'], dtype=dtype)}
            fams.append(g)
        c['families'] = fams
        c['rms_target'], c['max_target'] = mm.magnitude_targets(c['z'], fams, c['lattice'])
        out.append(c)
    return out


def internal_split(train):
    val = [c for c in train if int(hashlib.sha256(c['group'].encode()).hexdigest(), 16) % VALID_MOD == 0]
    ids = {c['polar_condition_id'] for c in val}
    return [c for c in train if c['polar_condition_id'] not in ids], val


def fold_split(conds, fold):
    return [c for c in conds if c['fold'] != fold], [c for c in conds if c['fold'] == fold]


# ---------------------------------------------------------------- estimator

def train_estimator(a):
    torch.manual_seed(42)
    torch.set_num_threads(a.threads)
    conds = load_conditions(a.inputs)
    train, _ = fold_split(conds, a.fold)
    fit, val = internal_split(train)
    model = mm.MagnitudeEstimator(a.hidden, a.layers, a.frequencies)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    rng = random.Random(42)
    a.out.mkdir(parents=True, exist_ok=False)
    best = (math.inf, 0, None)
    hist, run = [], []
    start = time.time()

    def evaluate(rows):
        model.eval()
        with torch.no_grad():
            v = float(np.mean([float(model.loss(c)) for c in rows]))
        model.train()
        return v
    for step in range(1, a.max_updates + 1):
        c = rng.choice(fit)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(c)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        run.append(float(loss))
        if step % a.eval_every == 0:
            v = evaluate(val)
            hist.append(dict(update=step, train_loss_running=float(np.mean(run)), internal_val_loss=v,
                             wall_seconds=round(time.time() - start, 1)))
            run = []
            print(hist[-1], flush=True)
            if v < best[0]:
                best = (v, step, {k: t.clone() for k, t in model.state_dict().items()})
    model.load_state_dict(best[2])
    torch.save(dict(model=best[2], config=dict(hidden=a.hidden, layers=a.layers, frequencies=a.frequencies),
                    fold=a.fold, selected_update=best[1], internal_val_loss=best[0]), a.out / 'estimator.pt')
    with (a.out / 'history.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(hist)
    vals = [h['internal_val_loss'] for h in hist]
    report = dict(fold=a.fold, seed=42, inputs_sha256=sha(a.inputs), max_updates=a.max_updates,
                  eval_every=a.eval_every, lr=a.lr, fit_conditions=len(fit), internal_val_conditions=len(val),
                  internal_val_rule=f'sha256(group) % {VALID_MOD} == 0 among training-fold groups',
                  selected_update=best[1], selected_internal_val_loss=best[0],
                  final_internal_val_loss=vals[-1],
                  best_in_last_quarter=best[1] > .75 * a.max_updates,
                  outer_fold_used=False, checkpoint_sha256=sha(a.out / 'estimator.pt'),
                  targets='species RMS: sqrt(mean_f rms_f^2); species max: max_f max_f (one representative per family)')
    (a.out / 'report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


def load_estimator(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = mm.MagnitudeEstimator(**ck['config'])
    m.load_state_dict(ck['model'])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


@torch.no_grad()
def scales_for(estimator, conds):
    return {c['polar_condition_id']: estimator(c['z'], c['polar'], c['lattice']) for c in conds}


# ---------------------------------------------------------------- flow

def train_flow(a):
    torch.set_num_threads(a.threads)
    conds = load_conditions(a.inputs)
    train, outer = fold_split(conds, a.fold)
    if a.subset:
        ids = set(json.loads(a.subset.read_text(encoding='utf-8')))
        train = [c for c in train if c['polar_condition_id'] in ids]
        if not train:
            raise SystemExit('empty subset')
    estimator, eck = load_estimator(a.estimator)
    if eck['fold'] != a.fold:
        raise SystemExit('estimator fold mismatch')
    scales = scales_for(estimator, train)
    sigma_e = mm.strain_scale([dict(families=[dict(e=f['e'].numpy()) for f in c['families']])
                               for c in fold_split(conds, a.fold)[0]])
    d_g = len(train[0]['families'][0]['mode']['global'][0])
    d_s = train[0]['families'][0]['mode']['site'].shape[1]
    torch.manual_seed(a.seed)
    model = mm.build_flow(a.arm, d_g, d_s, hidden=a.hidden, layers=a.layers, frequencies=a.frequencies)
    init = state_digest(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    rng = random.Random(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=False)
    exposure, hist, run = {}, [], []
    marks = sorted(set(a.checkpoint_at or ()))
    if marks and (marks[0] < 1 or marks[-1] >= a.max_updates):
        raise SystemExit('--checkpoint-at must lie in [1, max_updates)')

    def write(out, step, extra=None):
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), arm=a.arm, config=dict(hidden=a.hidden, layers=a.layers,
                                                                          frequencies=a.frequencies, descriptor_dim=d_g,
                                                                          site_dim=d_s),
                        sigma_e=sigma_e, estimator_sha256=sha(a.estimator), seed=a.seed, fold=a.fold), out / 'last.pt')
        with (out / 'history.csv').open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(hist[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(hist)
        per_cond = {}
        for k, v in exposure.items():
            cid = k.split('|')[0]
            per_cond[cid] = per_cond.get(cid, 0) + v
        cfg = dict(arm=a.arm, fold=a.fold, seed=a.seed, max_updates=step, lr=a.lr, train_conditions=len(train),
                   train_families=sum(len(c['families']) for c in train), subset=str(a.subset) if a.subset else None,
                   estimator_sha256=sha(a.estimator), inputs_sha256=sha(a.inputs), sigma_e=sigma_e,
                   alpha=mm.ALPHA, floor=mm.FLOOR, initial_parameters_sha256=init,
                   objective='V1 velocity regression, uniform t, endpoint-linear, independent coupling; no extra losses',
                   sampling='uniform condition, then uniform family' if a.arm != 'M0' else 'uniform condition, frozen M0 reference',
                   outer_fold_used=False, **(extra or {}))
        (out / 'run_config.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
        (out / 'exposure.json').write_text(json.dumps(dict(per_condition=dict(sorted(per_cond.items())),
                                                           per_family=dict(sorted(exposure.items()))), indent=1),
                                           encoding='utf-8')
        return cfg
    start = time.time()
    for step in range(1, a.max_updates + 1):
        c = rng.choice(train)
        k = mm.sample_family(rng, c, a.arm)
        t = rng.random()
        fam = c['families'][k]
        key = f"{c['polar_condition_id']}|{fam['family_id']}"
        exposure[key] = exposure.get(key, 0) + 1
        opt.zero_grad(set_to_none=True)
        loss, parts = mm.flow_loss(model, a.arm, c, fam, t, scales[c['polar_condition_id']], sigma_e, gen)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite loss at update {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        run.append([float(loss), float(parts['coordinate']), float(parts['strain'])])
        if step % a.log_every == 0:
            m = np.mean(run, axis=0)
            hist.append(dict(update=step, loss=m[0], coordinate=m[1], strain=m[2], wall_seconds=round(time.time() - start, 1)))
            run = []
        if step in marks:
            # snapshot of the same run (no optimizer state; training continues unchanged)
            write(a.out / 'checkpoints' / f'update_{step:05d}', step,
                  dict(checkpoint_of_run=str(a.out), run_max_updates=a.max_updates))
    cfg = write(a.out, a.max_updates)
    print(json.dumps(dict(cfg, first=hist[0], last=hist[-1]), indent=1))


# ---------------------------------------------------------------- inference

def draw_seed(cid, j, part):
    return int(hashlib.sha256(f'{cid}|{j}|{part}'.encode()).hexdigest()[:15], 16)


def load_flow(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['config'])
    d_g, d_s = cfg.pop('descriptor_dim'), cfg.pop('site_dim')
    m = mm.build_flow(ck['arm'], d_g, d_s, **cfg)
    m.load_state_dict(ck['model'])
    m.eval()
    return m, ck


def infer(a):
    from models.stage1.crystal_validity import to_structure
    from models.stage1.validation import symmetry_info
    from models.stage1.lattice import deform
    torch.set_num_threads(a.threads)
    conds = {c['polar_condition_id']: c for c in load_conditions(a.inputs)}
    ids = json.loads(a.conditions.read_text(encoding='utf-8'))
    estimator, _ = load_estimator(a.estimator)
    rows = []
    for run in a.runs:
        model, ck = load_flow(run / 'last.pt')
        arm = ck['arm']
        for cid in ids:
            c = conds[cid]
            sc = estimator(c['z'], c['polar'], c['lattice'])
            n = len(c['families'])
            for j in range(a.k):
                gx = torch.Generator().manual_seed(draw_seed(cid, j, 'coordinate'))
                ge = torch.Generator().manual_seed(draw_seed(cid, j, 'strain'))
                x0 = mm.noise_draw(c['z'], c['lattice'], sc[0], mm.ALPHA, mm.FLOOR, gx)   # common across arms
                e0 = (mm.strain_noise(ck['sigma_e'], c['lattice'].dtype, 'cpu', ge) if arm == 'M2'
                      else c['lattice'].new_zeros(3, 3))
                fam_k = j % n if arm == 'M3' else None      # balanced oracle allocation (K divisible by 1..4)
                mode = c['families'][fam_k]['mode'] if arm == 'M3' else None
                out = mm.rollout(model, arm, c, sc, ck['sigma_e'], mode=mode, steps=a.steps, initial=(x0, e0))
                d = []
                for f in c['families']:
                    dc = float(((out['offset'] - f['u']) @ c['lattice']).norm(dim=-1).square().mean().sqrt())
                    ds = float((out['strain'] - f['e']).norm())
                    d.append(math.hypot(dc, ds))
                try:
                    s = to_structure(c['z'], (c['polar'] + out['offset']).numpy(),
                                     deform(c['lattice'], out['strain']).numpy())
                    sym = symmetry_info(s, .01)
                    nonpolar, sg = (not sym['polar']), sym['space_group']
                except Exception:
                    nonpolar, sg = None, None
                rows.append(dict(run=run.name, arm=arm, condition=cid, n_families=n, draw=j,
                                 conditioned_family=c['families'][fam_k]['family_id'] if fam_k is not None else None,
                                 nearest_family=c['families'][int(np.argmin(d))]['family_id'],
                                 nearest_joint_distance=min(d),
                                 conditioned_joint_distance=d[fam_k] if fam_k is not None else None,
                                 finite=bool(torch.isfinite(out['offset']).all()), cap_hits=out['cap_hits'],
                                 nonpolar_at_0p01=nonpolar, space_group_0p01=sg))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    for run in sorted({r['run'] for r in rows}):
        rs = [r for r in rows if r['run'] == run]
        by_c = {}
        for r in rs:
            by_c.setdefault(r['condition'], []).append(r)
        cov, collapse, ref2cand = [], [], []
        for cid, xs in by_c.items():
            fams = [f['family_id'] for f in conds[cid]['families']]
            hit = {x['nearest_family'] for x in xs}
            cov.append(len(hit & set(fams)) / len(fams))
            top = max(sum(x['nearest_family'] == f for x in xs) for f in fams)
            collapse.append(top / len(xs))
        summary[run] = dict(arm=rs[0]['arm'], candidates=len(rs), finite=sum(r['finite'] for r in rs),
                            mean_family_coverage=float(np.mean(cov)), mean_top_family_share=float(np.mean(collapse)),
                            mean_candidate_to_nearest_reference=float(np.mean([r['nearest_joint_distance'] for r in rs])),
                            nonpolar_at_0p01=sum(bool(r['nonpolar_at_0p01']) for r in rs),
                            m3_conditioned_is_nearest=(sum(r['conditioned_family'] == r['nearest_family'] for r in rs)
                                                       if rs[0]['arm'] == 'M3' else None))
    a.out.write_text(json.dumps(dict(k=a.k, steps=a.steps, conditions=ids, summary=summary, rows=rows,
                                     note='smoke test only; not a production ranking; M3 is oracle-conditioned'),
                                indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('estimator', 'flow', 'infer'):
        s = sub.add_parser(name)
        s.add_argument('--inputs', type=Path, required=True)
        s.add_argument('--threads', type=int, default=4)
        if name != 'infer':
            s.add_argument('--fold', required=True)
            s.add_argument('--out', type=Path, required=True)
            s.add_argument('--hidden', type=int, default=128)
            s.add_argument('--layers', type=int, default=4)
            s.add_argument('--frequencies', type=int, default=16)
            s.add_argument('--lr', type=float, default=1e-3)
            s.add_argument('--max-updates', type=int, required=True)
    sub.choices['estimator'].add_argument('--eval-every', type=int, default=250)
    f = sub.choices['flow']
    f.add_argument('--arm', choices=mm.ARMS, required=True)
    f.add_argument('--estimator', type=Path, required=True)
    f.add_argument('--seed', type=int, default=42)
    f.add_argument('--subset', type=Path)
    f.add_argument('--log-every', type=int, default=25)
    f.add_argument('--checkpoint-at', type=int, nargs='+',
                   help='opt-in: also write checkpoints/update_NNNNN/ snapshots at these updates (< max-updates)')
    i = sub.choices['infer']
    i.add_argument('--runs', type=Path, nargs='+', required=True)
    i.add_argument('--estimator', type=Path, required=True)
    i.add_argument('--conditions', type=Path, required=True)
    i.add_argument('--k', type=int, default=12)
    i.add_argument('--steps', type=int, default=64)
    i.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    dict(estimator=train_estimator, flow=train_flow, infer=infer)[a.cmd](a)


if __name__ == '__main__':
    main()
