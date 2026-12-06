"""Generate multiple approximate nonpolar parents from a polar CIF.

Input cell convention is unchanged from prepare_stage1; cell invariance remains
a separate task requiring matched training and inference preprocessing.
"""
import argparse
import json
from pathlib import Path

import torch

from .model import Stage1
from .validation import DEFAULT_MIN_DISTANCE, DEFAULT_SYMPREC, validate_generation


def predict_candidates(checkpoint, structure, device='cpu'):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = Stage1(**saved['config']).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    z = torch.tensor([s.specie.Z for s in structure], dtype=torch.long, device=device)
    f = torch.tensor(structure.frac_coords, dtype=torch.float32, device=device)
    l = torch.tensor(structure.lattice.matrix, dtype=torch.float32, device=device)
    with torch.no_grad():
        return model.candidates(z, f, l), saved


def predict(checkpoint, structure, device='cpu'):
    """Legacy single-output interface (first head). Use predict_candidates for all."""
    return predict_candidates(checkpoint, structure, device)[0][0]


def main():
    from pymatgen.core import Structure
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--cif', type=Path, required=True, help='Polar input structure')
    p.add_argument('--out', type=Path, required=True, help='Output CIF path (numbered for multiple heads)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--symprec', type=float, default=None, help='Override provisional checkpoint tolerance')
    p.add_argument('--min-distance', type=float, default=None)
    a = p.parse_args()
    s = Structure.from_file(str(a.cif))
    if not s.is_ordered:
        p.error('Disordered structures are not supported')
    if len(s) > 100:
        print('Warning: more than 100 atoms; check training cell limits')
    predictions, saved = predict_candidates(a.checkpoint, s, a.device)
    symprec = a.symprec if a.symprec is not None else saved.get('symprec', DEFAULT_SYMPREC)
    min_distance = a.min_distance if a.min_distance is not None else saved.get('min_distance', DEFAULT_MIN_DISTANCE)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for i, pred in enumerate(predictions, 1):
        path = a.out if len(predictions)==1 else a.out.with_name(f'{a.out.stem}__candidate_{i:02d}{a.out.suffix or ".cif"}')
        out = Structure(pred['lattice'].cpu().numpy(), s.species, pred['frac'].cpu().numpy())
        out.to(filename=str(path), fmt='cif')
        disp = (pred['delta'].cpu().double() @ torch.tensor(s.lattice.matrix)).norm(dim=-1)
        records.append(dict(candidate=i,output=str(path),
                            rms_displacement_angstrom=float(disp.square().mean().sqrt()),
                            max_displacement_angstrom=float(disp.max()),
                            strain_frobenius=float(pred['strain'].norm()),
                            validation=validate_generation(s, Structure.from_file(str(path)),symprec,min_distance)))
    report=dict(input=str(a.cif),atoms=len(s),symprec=symprec,
                n_candidates=len(records),successful_candidates=sum(r['validation']['success'] for r in records),
                success=any(r['validation']['success'] for r in records),candidates=records)
    a.out.with_suffix('.metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__=='__main__':
    main()
