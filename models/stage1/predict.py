"""Predict an approximate nonpolar parent from one polar CIF with a Stage 1 checkpoint.

The input cell is used as given (no standardization), matching prepare_stage1,
which keeps the MP polar cell. A different cell choice of the same crystal can
give a different prediction.
"""
import argparse
import json
from pathlib import Path

import torch

from .model import Stage1

POLAR = {'1', '2', 'm', 'mm2', '4', '4mm', '3', '3m', '6', '6mm'}


def predict(checkpoint, structure, device='cpu'):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = Stage1(**saved['config']).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    z = torch.tensor([s.specie.Z for s in structure], dtype=torch.long, device=device)
    f = torch.tensor(structure.frac_coords, dtype=torch.float32, device=device)
    l = torch.tensor(structure.lattice.matrix, dtype=torch.float32, device=device)
    with torch.no_grad():
        return model(z, f, l)


def main():
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--cif', type=Path, required=True, help='Polar input structure')
    p.add_argument('--out', type=Path, required=True, help='Output CIF path')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    s = Structure.from_file(str(a.cif))
    if not s.is_ordered:
        p.error('Disordered structures are not supported')
    if len(s) > 100:
        print('Warning: more than 100 atoms; the model was not trained on such cells')
    pred = predict(a.checkpoint, s, a.device)
    out = Structure(pred['lattice'].cpu().numpy(), s.species, pred['frac'].cpu().numpy())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to(filename=str(a.out), fmt='cif')
    disp = (pred['delta'].cpu().double() @ torch.tensor(s.lattice.matrix)).norm(dim=-1)
    report = {'input': str(a.cif), 'output': str(a.out), 'atoms': len(s),
              'rms_displacement_angstrom': float(disp.square().mean().sqrt()),
              'max_displacement_angstrom': float(disp.max()),
              'strain_frobenius': float(pred['strain'].norm()), 'symmetry': {}}
    for name, struct in (('input', s), ('output', out)):
        for tol in (0.01, 0.05, 0.1):
            try:
                g = SpacegroupAnalyzer(struct, symprec=tol)
                pg = g.get_point_group_symbol()
                report['symmetry'][f'{name}_{tol}'] = f'{g.get_space_group_symbol()} ({pg}, {"polar" if pg in POLAR else "nonpolar"})'
            except Exception as exc:
                report['symmetry'][f'{name}_{tol}'] = 'error: ' + type(exc).__name__
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
