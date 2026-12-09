"""Sample multiple conditional flow parents and validate exported CIFs."""
import argparse
import json
from pathlib import Path

import torch

from .flow import PolarFlow, sample
from .validation import DEFAULT_SYMPREC, DEFAULT_MIN_DISTANCE, validate_generation


def main():
    from pymatgen.core import Structure
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--cif',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='new output directory')
    p.add_argument('--candidates',type=int,default=8)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu')
    p.add_argument('--cap-factor',type=float,default=1.5,help='0 disables magnitude projection')
    p.add_argument('--strain-limit',type=float,default=.30)
    p.add_argument('--symprec',type=float,default=DEFAULT_SYMPREC)
    p.add_argument('--min-distance',type=float,default=DEFAULT_MIN_DISTANCE)
    p.add_argument('--save-path',action='store_true')
    a=p.parse_args()
    if a.candidates<1 or a.steps<1:
        p.error('positive candidate and step count required')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output directory is not empty')
    s=Structure.from_file(str(a.cif))
    if not s.is_ordered:
        p.error('disordered structures are not supported')
    print('Input cell is used as supplied; common cell standardization is pending.',flush=True)
    saved=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
    model=PolarFlow(**saved['config']).to(a.device).eval()
    model.load_state_dict(saved['model'])
    z=torch.tensor([site.specie.Z for site in s],dtype=torch.long,device=a.device)
    f=torch.tensor(s.frac_coords,dtype=torch.float32,device=a.device)
    l=torch.tensor(s.lattice.matrix,dtype=torch.float32,device=a.device)
    generator=torch.Generator(device=a.device).manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for i in range(1,a.candidates+1):
        pred=sample(model,z,f,l,steps=a.steps,noise_scale=saved['settings']['noise_scale'],
                    floor=saved['settings']['floor'],cap_factor=a.cap_factor,
                    strain_limit=a.strain_limit,generator=generator,save_path=a.save_path,
                    prior_kind=saved['settings'].get('prior_kind','species'))
        path=a.out/f'candidate_{i:03d}.cif'
        out=Structure(pred['lattice'].cpu().numpy(),s.species,pred['frac'].cpu().numpy())
        out.to(filename=str(path),fmt='cif')
        disp=(pred['offset']@l).norm(dim=-1)
        species={}
        for e in z.unique():
            mask=z==e
            species[str(int(e))]=dict(predicted_rms_angstrom=float(pred['rms'][mask][0]),
                                     predicted_max_angstrom=float(pred['maximum'][mask][0]),
                                     applied_cap_angstrom=float(pred['caps'][mask][0]) if a.cap_factor else None,
                                     generated_rms_angstrom=float(disp[mask].square().mean().sqrt()),
                                     generated_max_angstrom=float(disp[mask].max()))
        r=dict(candidate=i,output=str(path),species=species,cap_hits=pred['cap_hits'],
               strain_cap_hits=pred['strain_cap_hits'],strain_norm=float(pred['strain'].norm()),
               offset_frac_unwrapped=pred['offset'].cpu().tolist(),relative_log_strain=pred['strain'].cpu().tolist(),
               validation=validate_generation(s,Structure.from_file(str(path)),a.symprec,a.min_distance))
        if a.save_path:
            trajectory=a.out/f'candidate_{i:03d}_path.json'
            trajectory.write_text(json.dumps([dict(t=j/a.steps,frac=x['frac'].cpu().tolist(),
                lattice=x['lattice'].cpu().tolist()) for j,x in enumerate(pred['frames'])]))
            r['generated_path']=str(trajectory)
        records.append(r)
    result=dict(input=str(a.cif),checkpoint=str(a.checkpoint),training_settings=saved['settings'],
                atomic_numbers=z.cpu().tolist(),polar_frac=f.cpu().tolist(),polar_lattice=l.cpu().tolist(),
                seed=a.seed,steps=a.steps,cap_factor=a.cap_factor,
                strain_limit=a.strain_limit,symprec=a.symprec,n_candidates=len(records),
                successful_candidates=sum(r['validation']['success'] for r in records),
                candidates=records)
    (a.out/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
