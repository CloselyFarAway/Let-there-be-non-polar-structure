"""Derived comparisons from the recomputed tables (no new model evaluation).

- previous-ChatGPT figures vs recomputed values (exact decimals)
- pair distance at t=63/64 and t=1 from summary contraction curves
- seed 42 vs seed 43 paired path differences
- identity-relative error: clean_rmsd / ref_disp_rms (zero-displacement prediction has ratio 1)
- D (train) vs A (validation) within common support of reference displacement magnitude
Run from the repository root:  python audit_stage1_verified/scripts/derived_tables.py
Writes audit_stage1_verified/derived_tables.json
"""
import csv, json, math, pathlib, statistics as st, random

OUT = pathlib.Path('audit_stage1_verified')
SA = pathlib.Path('outputs/stage1/server_audit')
runs = {r['run']: r for r in csv.DictReader(open(OUT / 'campaign_macro_verified.csv'))}
paths = {}
for r in csv.DictReader(open(OUT / 'material_level_metrics.csv')):
    paths.setdefault(r['run'], {})[r['path_id']] = r
f = lambda x: None if x in ('', None) else float(x)
res = {}

# pair distance at step 63 and 64 (joint, path-macro)
pd = {}
for name in runs:
    if name.startswith('thread'):
        continue
    s = json.load(open(SA / name / 'summary.json'))
    c = [p['contraction'] for p in s['paths']]
    m = lambda j: sum(x[j]['joint']['mean_distance'] for x in c) / len(c)
    pd[name] = dict(t0=m(0), t63=m(63), t64=m(64),
                    increase_paths_t63=sum(x[63]['joint']['mean_distance'] > x[0]['joint']['mean_distance'] for x in c),
                    increase_paths_t64=sum(x[64]['joint']['mean_distance'] > x[0]['joint']['mean_distance'] for x in c),
                    paths=len(c))
res['pair_distance'] = pd

# previous ChatGPT figures
prev = {
    'A': {('v1', 'total'): (47, .262814, .375389), ('v1', 'generation'): (70, .259076, .441590),
          ('v2', 'total'): (37, .261068, .329942), ('v2', 'generation'): (65, .259538, .329851),
          ('v3', 'total'): (22, .266420, .304735), ('v3', 'generation'): (100, .260362, .305868)},
    'E_numerical_rmsd_generation': {'v1': .0002423, 'v2': .0004013, 'v3': .0005754},
    'D_generation': {'v1': (.058754, .681105), 'v2': (.050489, .706233), 'v3': (.046649, .756819)},
    'longitudinal_share_generation': {'v1': .9719, 'v2': .9489, 'v3': .9278},
    'teacher_projection_t0_generation': {'v1': .2096, 'v2': .3558, 'v3': .4772},
    'pair_distance_generation': {'v1': (.04732, .04120, 8), 'v2': (.04921, .04307, 8), 'v3': (.06228, .04652, 7)},
    'step1_step2': {'clean_rmsd': (.437064, .436491), 'conditional_cosine': (.072279, .075070)},
}
cmp = []
def add(item, prev_value, new_value, tol):
    ok = None if new_value is None else abs(prev_value - new_value) <= tol
    cmp.append(dict(item=item, previous=prev_value, recomputed=new_value, tolerance=tol,
                    verdict='match' if ok else ('mismatch' if ok is False else 'unavailable')))
for (v, k), (ep, rm, cs) in prev['A'].items():
    r = runs[f'A_{v}_{k}']
    add(f'A {v} {k} epoch', ep, int(r['epoch']), 0)
    add(f'A {v} {k} clean_rmsd', rm, f(r['clean_rmsd_recomputed']), 5e-7)
    add(f'A {v} {k} conditional_cosine', cs, f(r['conditional_cosine_recomputed']), 5e-7)
for v, x in prev['E_numerical_rmsd_generation'].items():
    add(f'E_projected {v} generation numerical_rmsd', x, f(runs[f'E_projected_{v}_generation']['numerical_rmsd_recomputed']), 5e-8)
for v, (rm, cs) in prev['D_generation'].items():
    add(f'D {v} generation clean_rmsd', rm, f(runs[f'D_{v}_generation']['clean_rmsd_recomputed']), 5e-7)
    add(f'D {v} generation conditional_cosine', cs, f(runs[f'D_{v}_generation']['conditional_cosine_recomputed']), 5e-7)
for v, x in prev['longitudinal_share_generation'].items():
    add(f'A {v} generation longitudinal2/(l2+t2) (ratio of macros)', x, f(runs[f'A_{v}_generation']['longitudinal_share']), 5e-5)
for v, x in prev['teacher_projection_t0_generation'].items():
    add(f'A {v} generation teacher joint projection ratio t0 (macro_time)', x, f(runs[f'A_{v}_generation']['teacher_joint_projection_ratio_t0_macro_time']), 5e-5)
for v, (a, b, n) in prev['pair_distance_generation'].items():
    p = pd[f'A_{v}_generation']
    add(f'A {v} generation pair distance t0', a, p['t0'], 5e-6)
    add(f'A {v} generation pair distance t=63/64', b, p['t63'], 5e-6)
    add(f'A {v} generation paths with pair-distance increase (t63 vs t0)', n, p['increase_paths_t63'], 0)
c_best = {}
for v in (1, 2, 3):
    cs = [(e, f(runs[f'C_v{v}_e{e:04d}']['conditional_cosine_recomputed']), f(runs[f'C_v{v}_e{e:04d}']['clean_rmsd_recomputed'])) for e in range(5, 101, 5)]
    c_best[f'v{v}'] = dict(max_conditional_cosine_epoch=max(cs, key=lambda x: x[1])[0], min_clean_rmsd_epoch=min(cs, key=lambda x: x[2])[0])
for v, (a, b) in zip((1, 2, 3), ((100, 90), (90, 40), (30, 80))):
    add(f'C v{v} epoch of max conditional_cosine', a, c_best[f'v{v}']['max_conditional_cosine_epoch'], 0)
    add(f'C v{v} epoch of min clean_rmsd', b, c_best[f'v{v}']['min_clean_rmsd_epoch'], 0)
add('Step1 (thread_bench) clean_rmsd', .437064, f(runs['thread_bench/t04']['clean_rmsd_recomputed']), 5e-7)
add('Step2 (thread_bench_path) clean_rmsd', .436491, f(runs['thread_bench_path/t06']['clean_rmsd_recomputed']), 5e-7)
add('Step1 conditional_cosine', .072279, f(runs['thread_bench/t04']['conditional_cosine_recomputed']), 5e-7)
add('Step2 conditional_cosine', .075070, f(runs['thread_bench_path/t06']['conditional_cosine_recomputed']), 5e-7)
res['previous_comparison'] = cmp

# seed 42 vs 43 paired by path
def boot(diffs, n=10000, seed=0):
    rng = random.Random(seed); m = len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in range(m)) / m for _ in range(n))
    return bs[int(.025 * n)], bs[int(.975 * n)]
seed = {}
for v in (1, 2, 3):
    for k in ('total', 'generation'):
        a, b = paths[f'A_v{v}_{k}'], paths[f'seed43_v{v}_{k}']
        out = {}
        for key in ('clean_rmsd', 'conditional_cosine', 'direction_score'):
            d = [f(b[p][key]) - f(a[p][key]) for p in a if f(a[p][key]) is not None and f(b[p][key]) is not None]
            out[key] = dict(paths=len(d), mean_diff_43_minus_42=sum(d) / len(d), path_bootstrap95=boot(d),
                            max_abs_diff=max(map(abs, d)))
        seed[f'v{v}_{k}'] = out
res['seed43_vs_seed42'] = seed

# identity-relative error and amplitude, per run (macro over paths)
rel = {}
for name, pr in paths.items():
    x = [f(p['clean_rmsd']) / f(p['ref_disp_rms']) for p in pr.values() if f(p['ref_disp_rms'])]
    rel[name] = dict(macro_relative_rmsd=sum(x) / len(x), median=st.median(x),
                     paths_worse_than_identity=sum(v > 1 for v in x), paths=len(x),
                     ref_disp_rms_min=min(f(p['ref_disp_rms']) for p in pr.values()),
                     ref_disp_rms_max=max(f(p['ref_disp_rms']) for p in pr.values()))
res['identity_relative'] = rel

# D vs A within common support of ref_disp_rms
cs = {}
for v in (1, 2, 3):
    for k in ('total', 'generation'):
        tr, va = paths[f'D_v{v}_{k}'], paths[f'A_v{v}_{k}']
        lo = max(min(f(p['ref_disp_rms']) for p in tr.values()), min(f(p['ref_disp_rms']) for p in va.values()))
        hi = min(max(f(p['ref_disp_rms']) for p in tr.values()), max(f(p['ref_disp_rms']) for p in va.values()))
        sel = lambda d: [p for p in d.values() if lo <= f(p['ref_disp_rms']) <= hi]
        st_ = lambda d, key: (lambda xs: sum(xs) / len(xs) if xs else None)([f(p[key]) for p in sel(d)])
        relm = lambda d: (lambda xs: sum(xs) / len(xs) if xs else None)([f(p['clean_rmsd']) / f(p['ref_disp_rms']) for p in sel(d)])
        cs[f'v{v}_{k}'] = dict(common_ref_disp_rms_range=[lo, hi], train_paths_in=len(sel(tr)), train_paths=len(tr),
                              validation_paths_in=len(sel(va)), validation_paths=len(va),
                              train_clean_rmsd=st_(tr, 'clean_rmsd'), validation_clean_rmsd=st_(va, 'clean_rmsd'),
                              train_relative_rmsd=relm(tr), validation_relative_rmsd=relm(va),
                              train_conditional_cosine=st_(tr, 'conditional_cosine'), validation_conditional_cosine=st_(va, 'conditional_cosine'),
                              train_direction_score=st_(tr, 'direction_score'), validation_direction_score=st_(va, 'direction_score'))
res['D_vs_A_common_support'] = cs
(OUT / 'derived_tables.json').write_text(json.dumps(res, indent=1))
for c in cmp:
    print(f"{c['verdict']:>8}  {c['item']}: prev {c['previous']} new {c['recomputed']}")
print(json.dumps(seed, indent=0)[:3000])
print(json.dumps({k: v for k, v in rel.items() if k[:2] in ('A_', 'D_')}, indent=0))
print(json.dumps(cs, indent=0))
