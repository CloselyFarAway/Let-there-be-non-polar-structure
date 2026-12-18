"""After the campaign: completeness + C-2 seed 42 vs final-campaign Model D (Job B) parameters."""
import json, sys
from pathlib import Path
import torch
base = Path.home()/'AI_TOMS/gnn_try/stage1_extension/runs/fits'
old = Path.home()/'AI_TOMS/gnn_try/stage1_final/runs/job_b/train'
arms, budget = ('I1', 'I2', 'I3', 'I4', 'C1', 'C2'), dict(fold_1=11800, fold_2=11900, fold_3=11900)
rows, bad = [], []
for a in arms:
    for f in budget:
        for s in (42, 43, 44):
            d = base/f'{a}_{f}_s{s}'
            try:
                sm = json.loads((d/'training_summary.json').read_text()); ex = json.loads((d/'exposure.json').read_text())
                cfg = json.loads((d/'run_config.json').read_text())
                ok = sm['optimizer_updates'] == budget[f] and (d/'last.pt').exists()
                rows.append(dict(run=d.name, ok=ok, paths=sm['train_paths'], updates=sm['optimizer_updates'],
                                 complete_epochs=sm['complete_epochs'], final_epoch_updates=sm['final_epoch_updates'],
                                 base_updates=ex['updates_by_source']['base'], ricci_updates=ex['updates_by_source']['expansion'],
                                 path_kind=cfg['settings'].get('path_kind', 'archive'), alpha=cfg['settings']['noise_scale'],
                                 init=cfg['provenance']['initial_parameters_sha256'][:12], wall_s=round(sm['wall_seconds'])))
                if not ok: bad.append(d.name)
            except Exception as e:
                bad.append(f'{d.name}: {e!r}')
print(json.dumps(rows, indent=0)); print('incomplete:', bad)
init = {}
for r in rows:
    init.setdefault((r['run'].split('_s')[1], r['run'].split('_')[1]+'_'+r['run'].split('_')[2]), set()).add(r['init'])
print('initial parameters identical across arms per (seed, fold):', all(len(v) == 1 for v in init.values()))
for f in budget:
    new = torch.load(base/f'C2_{f}_s42'/'last.pt', weights_only=True)['model']
    ref = torch.load(old/f'{f}_D'/'last.pt', weights_only=True)['model']
    same = new.keys() == ref.keys() and all(torch.equal(new[k], ref[k]) for k in ref)
    print(f'C2 {f} seed42 parameters identical to final-campaign Model D: {same}')