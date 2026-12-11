"""Build experiment_matrix.csv: intended protocol vs actual protocol vs observed outputs per run.

Intended protocol = docs/STAGE1_FAILURE_ANALYSIS.md section 5 and docs/STAGE1_SERVER_CAMPAIGN.md
(as encoded in campaign_manifest.txt line order). Run from the repository root.
"""
import csv, json, pathlib

OUT = pathlib.Path('audit_stage1_verified')
SA = pathlib.Path('outputs/stage1/server_audit')
runs = {r['run']: r for r in csv.DictReader(open(OUT / 'campaign_macro_verified.csv'))}
jobs = {r['run']: r for r in csv.DictReader(open(OUT / 'job_exit_status.csv'))}
integ = json.load(open(OUT / 'INTEGRITY_REPORT.json'))
bad_files = {r['file'].split('/')[1] for r in integ['server_audit']['nonmatching']}

QUESTION = {
    'A': 'Population audit: velocity fidelity, bias/spread, contraction, signed attribution of 6 fixed checkpoints on validation',
    'C': 'Checkpoint evolution over saved 5-epoch snapshots (validation)',
    'D': 'Fitting vs generalization: same checkpoints on the 59 training paths',
    'seed43': 'Independent latent bank (sampling seed 43, not training seed) on validation',
    'E_projected': 'Numerical control with projection: Heun refinement reference + matched-NFE solver sweep',
    'E_unprojected': 'Numerical control without cap/strain projection (--unprojected)',
}
EXPECT = dict(A=('validation', 42, 22, 0, False, False), C=('validation', 42, 22, 0, False, False),
              D=('train', 42, 59, 0, False, False), seed43=('validation', 43, 22, 0, False, False),
              E_projected=('validation', 42, 22, 2, True, False), E_unprojected=('validation', 42, 22, 2, True, True))
rows = []
for name, r in runs.items():
    if name.startswith('thread'):
        arm = 'Step1' if name.startswith('thread_bench/') else 'Step2'
        exp = None
    else:
        arm = next(k for k in ('E_projected', 'E_unprojected', 'seed43', 'A', 'C', 'D') if name.startswith(k + '_'))
        exp = EXPECT[arm]
    prot = json.load(open(SA / name / 'protocol.json'))
    o = prot['options']
    actual = dict(partition=prot['partition'], seed=o['seed'], paths=len(prot['selected_path_ids']),
                  numerical_refinement=o['numerical_refinement'], solver_sweep=o['solver_sweep'], unprojected=o['unprojected'])
    checks = []
    if exp:
        for k, e in zip(('partition', 'seed', 'paths', 'numerical_refinement', 'solver_sweep', 'unprojected'), exp):
            if actual[k] != e:
                checks.append(f'{k}: expected {e} got {actual[k]}')
        for k, e in (('candidates', 10), ('steps', 64), ('windows', 8), ('cap_factor', 5.0), ('strain_limit', .3), ('solver', 'euler'), ('cohort', 'dmax_030')):
            if o[k] != e:
                checks.append(f'{k}: expected {e} got {o[k]}')
    expected_attempts = actual['paths'] * o['candidates']
    files = sorted(p.name for p in (SA / name).iterdir())
    full = (int(r['attempts']) == int(r['generated']) == int(r['finite']) == expected_attempts)
    job = jobs.get(name.split('/')[-1]) if not name.startswith('thread') else None
    exit_ok = (job is None) or job['exit_status'] == '0'
    verdict = 'PASS' if (not checks and full and exit_ok and files == ['contraction.jsonl', 'draws.jsonl', 'protocol.json', 'summary.json']
                         and name.split('/')[0] not in bad_files) else 'FAIL'
    rows.append(dict(run=name, arm=arm, intended_question=QUESTION.get(arm, 'CPU thread benchmark on one validation path (not a research result)'),
                     checkpoint=o['checkpoint'], epoch=prot['epoch'], checkpoint_sha256=prot['checkpoint_sha256'][:16],
                     selection_criterion=(prot.get('checkpoint_selection') or {}).get('criterion'),
                     actual_partition=actual['partition'], actual_seed=actual['seed'], actual_paths=actual['paths'],
                     candidates=o['candidates'], steps=o['steps'], windows=o['windows'], cap_factor=o['cap_factor'],
                     strain_limit=o['strain_limit'], unprojected=o['unprojected'], numerical_refinement=o['numerical_refinement'],
                     solver_sweep=o['solver_sweep'], threads=o['threads'],
                     expected_outputs='protocol.json, summary.json, draws.jsonl, contraction.jsonl; attempts=' + str(expected_attempts),
                     observed_outputs=', '.join(files) + f"; attempts/generated/finite={r['attempts']}/{r['generated']}/{r['finite']}",
                     protocol_deviations='; '.join(checks) or 'none',
                     job_exit=job['exit_status'] if job else 'n/a (benchmark PBS job)', wall_s=job['wall_s'] if job else '',
                     sha256_vs_delta='match' if name.split('/')[0] not in bad_files else 'MISMATCH',
                     verdict=verdict, evidence=f'outputs/stage1/server_audit/{name}/protocol.json; summary.json; logs/{name.split("/")[-1]}.time')
                )
with open(OUT / 'experiment_matrix.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'rows;', sum(r['verdict'] == 'PASS' for r in rows), 'PASS;', [r['run'] for r in rows if r['verdict'] != 'PASS'])
