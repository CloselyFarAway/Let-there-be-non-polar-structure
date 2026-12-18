"""Read-only training analysis of the Stage 1 Extension fitting campaign (54 fits).

Inputs are compact records copied from the calculation server (no checkpoints):
per-run run_config.json, split.json, history.csv, exposure.json and
training_summary.json, the scheduler logs/time files, `qstat -x -f -t` output,
and a server-side hash ledger (remote_hashes.json) that also holds the
checkpoint SHA256s and the C-2 seed 42 versus final-campaign Model D tensor
comparison. No model loading, fitting, generation, or checkpoint selection.
Training loss is reported as a training-objective record only.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil

ARMS = ('I1', 'I2', 'I3', 'I4', 'C1', 'C2')
ARM_SPEC = {  # data, path_kind, training alpha
    'I1': ('smidt', 'linear', 0.), 'I2': ('smidt+ricci', 'linear', 0.),
    'I3': ('smidt', 'linear', .25), 'I4': ('smidt+ricci', 'linear', .25),
    'C1': ('smidt', 'archive', 0.), 'C2': ('smidt', 'archive', .25)}
FOLDS = ('fold_1', 'fold_2', 'fold_3')
SEEDS = (42, 43, 44)
BUDGET = {'fold_1': 11800, 'fold_2': 11900, 'fold_3': 11900}
SMIDT_TRAIN = {'fold_1': 118, 'fold_2': 119, 'fold_3': 119}
EXPANDED_TRAIN = {'fold_1': 282, 'fold_2': 283, 'fold_3': 283}
OUTER_TOTAL, OUTER_GROUPS, HISTORICAL = 178, 125, 22
EXPECTED_SHA = {
    'paths': 'e8bb8e5dbe67bf2539828fe426242aefd3b508ce009c2935d2bfaee3858654e1',
    'fold_manifest': '6ca45db6328b312b316520ea63cfd751566b12c0b89cb0cda0b4dfdf0697747b',
    'expansion_membership': '7f3b7384dc2ce028c6705f67282be210130b2f0a4c44ca031245715ee0c420a4',
    'expansion_paths': 'ffb610cbf68f382dcd5066800cd3e754c2381b8cc4ebd90eb4b9347f30359da0'}
COMPONENTS = ('train_loss', 'train_coordinate', 'train_strain', 'train_magnitude')
RECORD_FILES = ('run_config.json', 'split.json', 'history.csv', 'exposure.json', 'training_summary.json')
TAIL_EPOCHS = 10


def run_name(arm, fold, seed):
    return f'{arm}_{fold}_s{seed}'


def array_index(arm, fold, seed):
    """fit.pbs: index-1 = arm*9 + fold*3 + seed."""
    return ARMS.index(arm) * 9 + FOLDS.index(fold) * 3 + SEEDS.index(seed) + 1


def matrix():
    return [(a, f, s) for a in ARMS for f in FOLDS for s in SEEDS]


def band(dmax):
    return 'low' if dmax < .1 else 'medium' if dmax < .3 else 'high'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def expected_config(arm, fold, seed):
    data, kind, alpha = ARM_SPEC[arm]
    ricci = data == 'smidt+ricci'
    return {
        'provenance.paths_sha256': EXPECTED_SHA['paths'],
        'provenance.fold_manifest_sha256': EXPECTED_SHA['fold_manifest'],
        'provenance.split_sha256': None, 'provenance.fold': fold, 'provenance.fold_model': 'D',
        'provenance.mode': 'fixed_budget', 'provenance.seed': seed, 'provenance.lr': .001,
        'provenance.time_sampling': 'uniform', 'provenance.time_samples': 1,
        'provenance.train_paths': (EXPANDED_TRAIN if ricci else SMIDT_TRAIN)[fold],
        'provenance.validation_paths': 0, 'provenance.test_paths': 0,
        'provenance.max_updates': BUDGET[fold], 'provenance.path_kind': kind,
        'provenance.base_train_paths': SMIDT_TRAIN[fold],
        'provenance.expansion_train_paths': 164 if ricci else 0,
        'provenance.expansion_membership_sha256': EXPECTED_SHA['expansion_membership'] if ricci else None,
        'provenance.expansion_paths_sha256': EXPECTED_SHA['expansion_paths'] if ricci else None,
        'model.hidden': 128, 'model.layers': 4, 'model.frequencies': 16,
        'settings.noise_scale': alpha, 'settings.floor': .01, 'settings.lattice_weight': 1.,
        # archive runs keep the legacy settings block (no path_kind key); provenance.path_kind is recorded for all
        'settings.magnitude_weight': 1., 'settings.path_kind': kind if kind == 'linear' else None,
        'generation_selection': None,
        'optimizer.name': 'AdamW', 'optimizer.lr': .001, 'optimizer.grad_clip_norm': 1.}


def lookup(cfg, dotted):
    node = cfg
    for key in dotted.split('.'):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def config_mismatches(cfg, arm, fold, seed):
    out = {}
    for key, want in expected_config(arm, fold, seed).items():
        got = lookup(cfg, key)
        same = (got == want if not isinstance(want, float) or got is None
                else isinstance(got, (int, float)) and math.isclose(got, want, abs_tol=1e-12))
        if not same:
            out[key] = dict(expected=want, recorded=got)
    return out


def read_history(path):
    with open(path, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    return [{k: (int(v) if k in ('epoch', 'optimizer_updates', 'epoch_updates') else float(v)) for k, v in r.items()}
            for r in rows]


def history_checks(rows, budget, n_paths, lattice_weight=1., magnitude_weight=1.):
    """Bookkeeping consistency of a fixed-budget history; returns a list of problems."""
    bad = []
    if not rows:
        return ['empty history']
    total = 0
    for i, r in enumerate(rows, 1):
        total += r['epoch_updates']
        if r['epoch'] != i or r['optimizer_updates'] != total:
            bad.append(f'epoch/update counter mismatch at row {i}')
        if r['epoch_updates'] > n_paths or r['epoch_updates'] < 1:
            bad.append(f'epoch_updates out of range at epoch {i}')
        if i < len(rows) and r['epoch_updates'] != n_paths:
            bad.append(f'non-final epoch {i} is partial')
        if not all(math.isfinite(r[c]) for c in COMPONENTS):
            bad.append(f'nonfinite loss at epoch {i}')
        recon = r['train_coordinate'] + lattice_weight * r['train_strain'] + magnitude_weight * r['train_magnitude']
        # epoch means of float32 per-update losses: allow float32-level rounding
        if not math.isclose(recon, r['train_loss'], rel_tol=1e-6, abs_tol=1e-9):
            bad.append(f'loss components do not sum at epoch {i}')
    if total != budget:
        bad.append(f'history updates {total} != budget {budget}')
    return bad


def history_summary(rows):
    complete = [r for r in rows if r['epoch_updates'] == rows[0]['epoch_updates']]
    tail = complete[-TAIL_EPOCHS:]
    out = {'history_epochs': len(rows), 'last_epoch_updates': rows[-1]['epoch_updates']}
    for c in COMPONENTS:
        out[f'last_epoch_{c}'] = rows[-1][c]
        out[f'last_complete_epoch_{c}'] = complete[-1][c]
        out[f'tail{TAIL_EPOCHS}_mean_{c}'] = sum(r[c] for r in tail) / len(tail)
        out[f'first_epoch_{c}'] = rows[0][c]
    return out


def exposure_checks(exposure, train_ids, expansion_ids, budget):
    bad = []
    per = exposure['updates_per_path']
    if set(per) != set(train_ids) | set(expansion_ids):
        bad.append('exposure paths differ from split train + expansion')
    if exposure.get('paths_never_used'):
        bad.append('paths never used: ' + ','.join(exposure['paths_never_used']))
    if sum(per.values()) != budget:
        bad.append('per-path updates do not sum to the budget')
    by = exposure['updates_by_source']
    if by.get('base') != sum(per.get(i, 0) for i in train_ids) or \
       by.get('expansion', 0) != sum(per.get(i, 0) for i in expansion_ids):
        bad.append('updates_by_source inconsistent with per-path counts')
    n = len(per)
    lo, hi = budget // n, -(-budget // n)
    if per and (min(per.values()) < lo or max(per.values()) > hi):
        bad.append(f'per-path updates outside epoch-shuffle range [{lo},{hi}]')
    return bad


def parse_qstat(text):
    """`qstat -x -f -t` output -> {array index or 'parent': dict(state, exit)}."""
    out = {}
    for block in re.split(r'\n(?=Job Id: )', text.replace('\n\t', '')):
        m = re.match(r'Job Id: (\d+)\[(\d*)\]', block)
        if not m:
            continue
        key = int(m.group(2)) if m.group(2) else 'parent'
        st = re.search(r'job_state = (\S+)', block)
        ex = re.search(r'Exit_status = (-?\d+)', block)
        out[key] = dict(job=m.group(1), state=st.group(1) if st else None, exit=int(ex.group(1)) if ex else None)
    return out


def parse_time(text):
    def grab(pattern):
        m = re.search(pattern, text)
        return m.group(1).strip() if m else None
    elapsed = grab(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)')
    seconds = None
    if elapsed:
        seconds = 0.
        for part in elapsed.split(':'):
            seconds = seconds * 60 + float(part)
    rss = grab(r'Maximum resident set size \(kbytes\): (\d+)')
    code = grab(r'Exit status: (-?\d+)')
    return dict(elapsed_seconds=seconds, max_rss_kb=int(rss) if rss else None,
                exit_status=int(code) if code is not None else None)


LOG_PROBLEM = re.compile(r'Traceback|Error|Exception|\bnan\b|\binf\b|refusing', re.IGNORECASE)


def check(report, name, ok, **detail):
    report['checks'].append(dict(check=name, passed=bool(ok), **detail))


def write_csv(path, rows, gz=False):
    fields = list(rows[0])
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, 'wb') as fb:
        if gz:  # mtime=0, no file name: byte-reproducible
            with gzip.GzipFile(filename='', mode='wb', fileobj=fb, mtime=0) as raw, \
                    io.TextIOWrapper(raw, encoding='utf-8', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=fields, lineterminator='\n')
                w.writeheader(); w.writerows(rows)
        else:
            with io.TextIOWrapper(fb, encoding='utf-8', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=fields, lineterminator='\n')
                w.writeheader(); w.writerows(rows)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, sort_keys=False) + '\n', encoding='utf-8', newline='\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collected', type=Path, required=True,
                   help='server copy: runs/fits/, qstat_1611.txt, remote_hashes.json, modelD/, environment.txt')
    p.add_argument('--repo', type=Path, default=Path('.'))
    p.add_argument('--code-commit', required=True)
    p.add_argument('--local-code-tar-sha256', required=True, help='SHA256 of git archive rebuilt locally')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('output directory must be new')
    import sys
    sys.path.insert(0, str(a.repo.resolve()))
    from data_pipeline.audit_source_overlap import canonical_formula

    C, R = a.collected, a.repo
    remote = json.loads((C / 'remote_hashes.json').read_text(encoding='utf-8'))
    rfiles = remote['files']
    fm_path = R / 'trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json'
    manifest = json.loads(fm_path.read_text(encoding='utf-8'))
    membership_path = R / 'stage1_extension_results/ricci_membership_2026-12-12/membership.json'
    membership = json.loads(membership_path.read_text(encoding='utf-8'))
    ledger = json.loads((R / 'stage1_extension_results/ricci_verify_2026-12-12/verification_ledger.json')
                        .read_text(encoding='utf-8'))
    with open(R / 'trajectory_audit_results/path_table.csv', newline='', encoding='utf-8') as fh:
        table = {r['path_id']: r for r in csv.DictReader(fh)}
    ricci = {}
    for pr in ledger['pairs']:
        if pr.get('kind') == 'relaxed' and pr.get('status') == 'verified':
            ricci[f"ricci_{pr['contribution_id']}_relaxed"] = dict(
                formula=pr['formula'], dmax=float(pr['endpoint_dmax_angstrom']))

    report = dict(schema='stage1_extension_training_integrity/v1', checks=[],
                  scope='training campaign only; no generation or held-out evaluation was run or read')
    # ---- frozen population
    hist = set(manifest['historical_test'])
    outer = {f: manifest['folds'][f]['outer_evaluation'] for f in FOLDS}
    all_outer = [i for f in FOLDS for i in outer[f]]
    groups = {table[i]['group'] for i in all_outer}
    check(report, 'outer population: 178 unique Smidt paths, disjoint folds', len(all_outer) == len(set(all_outer)) == OUTER_TOTAL,
          per_fold={f: len(outer[f]) for f in FOLDS})
    check(report, 'outer population: 125 composition/alias groups', len(groups) == OUTER_GROUPS, groups=len(groups))
    check(report, 'historical test: 22 paths, disjoint from outer population',
          len(hist) == HISTORICAL and not hist & set(all_outer), historical=len(hist))
    check(report, 'fold manifest SHA256 (server copy)',
          rfiles['code/trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json']['sha256'] == EXPECTED_SHA['fold_manifest']
          == sha256(fm_path))
    check(report, 'Smidt trajectories SHA256 (server copy)',
          rfiles['code/data/generated/stage1/smidt_full/trajectories.json']['sha256'] == EXPECTED_SHA['paths'])
    check(report, 'Ricci membership / paths SHA256 (server inputs = published)',
          rfiles['inputs/membership.json']['sha256'] == EXPECTED_SHA['expansion_membership'] == sha256(membership_path)
          and rfiles['inputs/relaxed_reference_paths.json']['sha256'] == EXPECTED_SHA['expansion_paths'])
    smidt_comp = {canonical_formula(table[i]['formula']) for i in table}
    ricci_ids = membership['folds']['fold_1']['train']
    check(report, 'Ricci expansion: same 164 verified relaxed paths in every fold, none excluded',
          all(sorted(membership['folds'][f]['train']) == sorted(ricci_ids) and not membership['folds'][f]['excluded']
              for f in FOLDS) and len(set(ricci_ids)) == 164 and set(ricci_ids) <= set(ricci))
    check(report, 'Ricci expansion: no composition shared with any Smidt path (outer, train or historical)',
          not {canonical_formula(ricci[i]['formula']) for i in ricci_ids} & smidt_comp,
          note='alias-ID screening is in ricci_membership_2026-12-12/audit_report.json')

    # ---- code / scheduler provenance
    check(report, 'server code tarball equals git archive of the recorded commit',
          rfiles['code_42693861.tar.gz']['sha256'] == a.local_code_tar_sha256,
          commit=a.code_commit, sha256=a.local_code_tar_sha256)
    qstat = parse_qstat((C / 'qstat_1611.txt').read_text(encoding='utf-8'))
    check(report, 'scheduler: array 1611 finished, parent exit 0, 54 subjobs',
          qstat.get('parent', {}).get('exit') == 0 and sorted(k for k in qstat if k != 'parent') == list(range(1, 55)))

    inventory, mat_rows, expo_rows, path_rows, long_rows = [], [], [], [], []
    init_by = defaultdict(set)
    ckpt_shas = []
    for arm, fold, seed in matrix():
        name = run_name(arm, fold, seed)
        d = C / 'runs/fits' / name
        problems = []
        missing = [f for f in RECORD_FILES if not (d / f).is_file()]
        if missing:
            problems.append('missing ' + ','.join(missing))
            inventory.append(dict(run=name, problems=problems)); continue
        cfg = json.loads((d / 'run_config.json').read_text(encoding='utf-8'))
        split = json.loads((d / 'split.json').read_text(encoding='utf-8'))
        expo = json.loads((d / 'exposure.json').read_text(encoding='utf-8'))
        summ = json.loads((d / 'training_summary.json').read_text(encoding='utf-8'))
        rows = read_history(d / 'history.csv')
        mism = config_mismatches(cfg, arm, fold, seed)
        if mism:
            problems.append(dict(config_mismatch=mism))
        data = ARM_SPEC[arm][0]
        train, expansion = split['train'], split.get('train_expansion', [])
        cohort = manifest['folds'][fold]['cohorts']['D']['train']
        if sorted(train) != sorted(cohort):
            problems.append('Smidt train membership != frozen fold manifest')
        if sorted(split['outer_evaluation_not_used_in_training']) != sorted(outer[fold]):
            problems.append('outer membership != frozen fold manifest')
        if sorted(split['historical_test_not_used']) != sorted(hist):
            problems.append('historical test record != frozen fold manifest')
        if set(train) & (set(outer[fold]) | hist):
            problems.append('training path in outer/historical set')
        if sorted(expansion) != (sorted(membership['folds'][fold]['train']) if data == 'smidt+ricci' else []):
            problems.append('expansion membership mismatch')
        n_paths = len(train) + len(expansion)
        if summ['optimizer_updates'] != BUDGET[fold] or summ['train_paths'] != n_paths:
            problems.append('summary budget/paths mismatch')
        if summ['complete_epochs'] * n_paths + (summ['final_epoch_updates'] if summ['final_epoch_updates'] != n_paths else 0) \
                != BUDGET[fold]:
            problems.append('complete epochs x paths + partial != budget')
        if summ['checkpoint'] != 'last.pt' or any(summ['evaluated'].values()):
            problems.append('checkpoint not last.pt or an evaluation flag is set')
        problems += history_checks(rows, BUDGET[fold], n_paths)
        problems += exposure_checks(expo, train, expansion, BUDGET[fold])
        rel = f'runs/fits/{name}/'
        for f in RECORD_FILES:
            if rfiles.get(rel + f, {}).get('sha256') != sha256(d / f):
                problems.append(f'{f} differs from server hash ledger')
        ck = rfiles.get(rel + 'last.pt')
        if not ck:
            problems.append('last.pt missing on server')
        idx = array_index(arm, fold, seed)
        q = qstat.get(idx, {})
        tinfo = parse_time((C / f'runs/fits/logs/{name}.time').read_text(encoding='utf-8'))
        log_hits = [ln.strip() for ln in (C / f'runs/fits/logs/{name}.log').read_text(encoding='utf-8').splitlines()
                    if LOG_PROBLEM.search(ln)]
        if q.get('exit') != 0 or q.get('state') != 'F' or tinfo['exit_status'] != 0:
            problems.append('nonzero/unknown exit status')
        if log_hits:
            problems.append(dict(log_lines=log_hits[:5]))
        init = cfg['provenance']['initial_parameters_sha256']
        init_by[(fold, seed)].add(init)
        ckpt_shas.append(ck['sha256'] if ck else None)
        hs = history_summary(rows)
        per = expo['updates_per_path']
        base_counts = [per[i] for i in train]
        exp_counts = [per[i] for i in expansion]
        inventory.append(dict(
            run=name, arm=arm, fold=fold, seed=seed, pbs_array_index=idx, pbs_job=f"1611[{idx}]",
            pbs_state=q.get('state'), pbs_exit_status=q.get('exit'), time_exit_status=tinfo['exit_status'],
            elapsed_seconds=tinfo['elapsed_seconds'], max_rss_kb=tinfo['max_rss_kb'],
            checkpoint='last.pt', checkpoint_sha256=ck['sha256'] if ck else None, checkpoint_bytes=ck['bytes'] if ck else None,
            initial_parameters_sha256=init, records={f: sha256(d / f) for f in RECORD_FILES},
            problems=problems))
        mat_rows.append(dict(
            run=name, arm=arm, data=data, path_kind=ARM_SPEC[arm][1], training_alpha=ARM_SPEC[arm][2], fold=fold,
            seed=seed, smidt_train_paths=len(train), ricci_train_paths=len(expansion), train_paths=n_paths,
            optimizer_updates=summ['optimizer_updates'], complete_epochs=summ['complete_epochs'],
            final_epoch_updates=summ['final_epoch_updates'],
            smidt_updates=expo['updates_by_source']['base'], ricci_updates=expo['updates_by_source'].get('expansion', 0),
            smidt_update_fraction=expo['updates_by_source']['base'] / summ['optimizer_updates'],
            smidt_updates_per_path_mean=sum(base_counts) / len(base_counts),
            ricci_updates_per_path_mean=(sum(exp_counts) / len(exp_counts)) if exp_counts else '',
            wall_seconds=round(summ['wall_seconds'], 1),
            initial_parameters_sha256=init[:16], checkpoint_sha256=(ck['sha256'][:16] if ck else ''),
            ok=not problems, **hs))
        for r in rows:
            long_rows.append(dict(run=name, arm=arm, fold=fold, seed=seed, **r))
        bands = defaultdict(list)
        for pid in train:
            t = table[pid]
            bands[('smidt', band(float(t['endpoint_dmax'])))].append(per[pid])
            path_rows.append(dict(run=name, arm=arm, fold=fold, seed=seed, source='smidt', path_id=pid,
                                  group=t['group'], formula=t['formula'], endpoint_dmax=t['endpoint_dmax'],
                                  band=band(float(t['endpoint_dmax'])), updates=per[pid]))
        for pid in expansion:
            rr = ricci[pid]
            bands[('ricci', band(rr['dmax']))].append(per[pid])
            path_rows.append(dict(run=name, arm=arm, fold=fold, seed=seed, source='ricci', path_id=pid,
                                  group='ricci:' + rr['formula'], formula=rr['formula'],
                                  endpoint_dmax=rr['dmax'], band=band(rr['dmax']), updates=per[pid]))
        for src in ('smidt', 'ricci'):
            for b in ('all', 'low', 'medium', 'high'):
                vals = [v for (s, bb), vs in bands.items() if s == src and (b == 'all' or bb == b) for v in vs]
                if not vals and src == 'ricci' and not expansion:
                    continue
                expo_rows.append(dict(run=name, arm=arm, fold=fold, seed=seed, source=src, band=b, paths=len(vals),
                                      updates=sum(vals), update_fraction=sum(vals) / BUDGET[fold],
                                      updates_per_path_mean=(sum(vals) / len(vals)) if vals else '',
                                      updates_per_path_min=min(vals) if vals else '',
                                      updates_per_path_max=max(vals) if vals else ''))

    bad_runs = [r['run'] for r in inventory if r['problems']]
    check(report, '54 run records present and internally consistent', len(inventory) == 54 and not bad_runs,
          failed_runs=bad_runs)
    check(report, 'Smidt training counts 118/119/119 and expanded 282/283/283',
          all(r['smidt_train_paths'] == SMIDT_TRAIN[r['fold']] and r['train_paths'] ==
              (EXPANDED_TRAIN if r['data'] == 'smidt+ricci' else SMIDT_TRAIN)[r['fold']] for r in mat_rows))
    check(report, 'exact optimizer updates 11800/11900/11900', all(r['optimizer_updates'] == BUDGET[r['fold']] for r in mat_rows))
    check(report, 'initial parameters identical across the 6 arms for each fold/seed',
          all(len(v) == 1 for v in init_by.values()) and len(init_by) == 9)
    per_seed = defaultdict(set)
    for (f, s), v in init_by.items():
        per_seed[s] |= v
    check(report, 'initial parameters differ between seeds',
          len({next(iter(v)) for v in per_seed.values()}) == 3 if all(len(v) == 1 for v in per_seed.values()) else True,
          identical_across_folds_within_seed={str(s): len(v) == 1 for s, v in per_seed.items()})
    check(report, 'all 54 checkpoints distinct files', len(set(ckpt_shas)) == 54 and None not in ckpt_shas)
    check(report, 'no outer-fold, validation or historical evaluation during training; last.pt only',
          not any('evaluation flag' in str(r['problems']) for r in inventory))

    # ---- C-2 seed 42 vs final-campaign Model D
    cmpD = remote['c2_s42_vs_final_model_D']
    repro = {}
    for f in FOLDS:
        new = read_history(C / f'runs/fits/C2_{f}_s42/history.csv')
        old = read_history(C / f'modelD/{f}/history.csv')
        cols = [c for c in COMPONENTS + ('optimizer_updates',) if c in old[0]]
        diff = max(abs(x[c] - y[c]) for x, y in zip(new, old) for c in cols) if len(new) == len(old) else None
        cfg_new = json.loads((C / f'runs/fits/C2_{f}_s42/run_config.json').read_text(encoding='utf-8'))
        cfg_old = json.loads((C / f'modelD/{f}/run_config.json').read_text(encoding='utf-8'))
        shared_diff = {k: [lookup(cfg_old, k), lookup(cfg_new, k)] for k in expected_config('C2', f, 42)
                       if lookup(cfg_old, k) is not None and lookup(cfg_old, k) != lookup(cfg_new, k)}
        repro[f] = dict(
            checkpoint_file_sha256_new=cmpD[f]['new_sha256'], checkpoint_file_sha256_modelD=cmpD[f]['modelD_sha256'],
            checkpoint_files_byte_identical=cmpD[f]['new_sha256'] == cmpD[f]['modelD_sha256'],
            model_state_dict_tensor_equal=cmpD[f]['model_state_tensor_equal'], n_tensors=cmpD[f]['n_tensors'],
            history_rows=[len(new), len(old)], history_max_abs_diff=diff, history_columns_compared=cols,
            run_config_shared_keys_that_differ=shared_diff,
            new_config_keys_absent_in_modelD=sorted(k for k in expected_config('C2', f, 42)
                                                     if lookup(cfg_old, k) is None and lookup(cfg_new, k) is not None))
    check(report, 'C-2 seed 42 model parameters tensor-equal to final-campaign Model D (all folds)',
          all(v['model_state_dict_tensor_equal'] for v in repro.values()))
    check(report, 'C-2 seed 42 training history numerically identical to Model D (all folds)',
          all(v['history_max_abs_diff'] == 0 for v in repro.values()),
          max_abs_diff={f: v['history_max_abs_diff'] for f, v in repro.items()})
    report['passed'] = all(c['passed'] for c in report['checks'])
    report['limitations'] = [
        'Equal optimizer updates do not imply equal convergence or equal per-material exposure: in Smidt+Ricci arms '
        'about 58% of updates go to Ricci paths, so each Smidt path is seen ~42 times versus 100 in Smidt-only arms.',
        'Training loss in Smidt+Ricci arms averages over Smidt and Ricci paths; it is not a Smidt-only objective and '
        'is not comparable across data arms. Linear and archive arms have different targets; alpha=0.25 arms include '
        'training noise. Training loss is not used to infer generation accuracy or to select checkpoints.',
        'Ricci is training-only; no Ricci held-out evaluation exists in this campaign.',
        'Checkpoints, optimizer state and raw trajectories stay on the calculation server; only their SHA256 are recorded. '
        'Checkpoints contain model parameters only (no optimizer state).']

    a.out.mkdir(parents=True)
    dump(a.out / 'INTEGRITY_REPORT.json', report)
    dump(a.out / 'run_inventory.json', dict(schema='stage1_extension_run_inventory/v1', runs=inventory))
    dump(a.out / 'c2_seed42_vs_final_model_D.json', repro)
    write_csv(a.out / 'training_matrix.csv', mat_rows)
    write_csv(a.out / 'exposure_summary.csv', expo_rows)
    write_csv(a.out / 'exposure_per_path.csv.gz', path_rows, gz=True)
    write_csv(a.out / 'training_histories.csv.gz', long_rows, gz=True)
    # arm x fold seed summaries of the tail objective (descriptive only)
    agg = []
    for arm in ARMS:
        for f in FOLDS + ('all',):
            rs = [r for r in mat_rows if r['arm'] == arm and (f == 'all' or r['fold'] == f)]
            row = dict(arm=arm, data=ARM_SPEC[arm][0], path_kind=ARM_SPEC[arm][1], training_alpha=ARM_SPEC[arm][2],
                       fold=f, runs=len(rs))
            for c in COMPONENTS:
                v = [r[f'tail{TAIL_EPOCHS}_mean_{c}'] for r in rs]
                m = sum(v) / len(v)
                row[f'tail{TAIL_EPOCHS}_{c}_mean'] = m
                # fold rows: sd over the 3 training seeds; 'all' rows: sd over 9 fold/seed runs
                row[f'tail{TAIL_EPOCHS}_{c}_sd_across_runs'] = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5
                row[f'tail{TAIL_EPOCHS}_{c}_min'] = min(v)
                row[f'tail{TAIL_EPOCHS}_{c}_max'] = max(v)
            agg.append(row)
    write_csv(a.out / 'training_objective_summary.csv', agg)
    rec = a.out / 'records'
    for name in (r['run'] for r in inventory):
        (rec / 'runs' / name).mkdir(parents=True)
        for f in RECORD_FILES:
            shutil.copyfile(C / 'runs/fits' / name / f, rec / 'runs' / name / f)
    shutil.copytree(C / 'runs/fits/logs', rec / 'scheduler_logs')
    shutil.copytree(C / 'modelD', rec / 'final_campaign_model_D')
    print(json.dumps(dict(passed=report['passed'], failed=[c['check'] for c in report['checks'] if not c['passed']]),
                     indent=1))


if __name__ == '__main__':
    main()
