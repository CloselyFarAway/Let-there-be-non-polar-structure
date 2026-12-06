"""Rebuild BCS candidates offline; retain all original responses and result.json files."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .bcs_geometry import reconstruct, write_cif

POLAR = {'1','2','m','mm2','4','4mm','3','3m','6','6mm'}


def audit(root, out, symprec=0.01):
    import gemmi
    import numpy as np
    try:
        from pymatgen.core import Structure
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    except ImportError:
        Structure = SpacegroupAnalyzer = None
    counts = Counter()
    records = []
    for path in sorted(root.glob('mp-*/bcs/tol_2.0_symprec_0.01/result.json')):
        raw = json.loads(path.read_text(encoding='utf-8'))
        mpid = path.parents[2].name
        source = json.loads((path.parents[2]/'polar.json').read_text(encoding='utf-8'))
        composition = Counter()
        for site in source['sites']:
            for species in site['species']:
                composition[species['element']] += species['occu']
        dest = out/mpid
        dest.mkdir(parents=True, exist_ok=True)
        for i,c in enumerate(raw['candidates'],1):
            name=f'candidate_{i:03d}_sg{c["sg"]:03d}'
            entry={'mpid':mpid,'candidate':name,'original_status':c['status'],'requested_sg':c['sg'], 'training_eligible':False}
            txt=path.parent/(name+'.txt')
            if not txt.exists():
                entry['status']='over_tolerance' if c['status']=='over_tolerance' else 'missing_coordinates'
            else:
                entry['source_sha256']=hashlib.sha256(txt.read_bytes()).hexdigest()
                try:
                    q=reconstruct(txt.read_text(encoding='utf-8'))
                    entry.update({k:v for k,v in q.items() if k not in ('species','frac_coords')})
                    ratio=sum(q['counts'].values())/sum(composition.values())
                    same=set(q['counts'])==set(composition) and all(abs(q['counts'][k]-ratio*composition[k])<1e-7 for k in composition)
                    entry['same_reduced_composition']=same
                    entry['max_principal_strain']=max(abs(x-1) for x in q['principal_stretches'])
                    entry['reported_point_group']=gemmi.find_spacegroup_by_number(q['reported_sg']).point_group_hm()
                    entry['reported_nonpolar']=entry['reported_point_group'] not in POLAR
                    cell=gemmi.UnitCell(*q['corrected_cell'])
                    positions=[gemmi.Fractional(*x) for x in q['frac_coords']]
                    min_dist=min((cell.find_nearest_pbc_image(x,y,0).dist() for j,x in enumerate(positions) for y in positions[:j]),default=None)
                    entry['min_pair_distance_angstrom']=min_dist
                    if not same:
                        entry['status']='composition_mismatch'
                    elif min_dist is not None and min_dist<0.1:
                        entry['status']='near_overlap'
                    elif entry['reported_sg']!=c['sg']:
                        entry['status']='reported_sg_mismatch'
                    else:
                        entry['status']='geometry_reconstructed'
                    if entry['status']=='geometry_reconstructed':
                        cif=dest/(name+'.cif')
                        write_cif(q,cif)
                        entry['structure']=cif.relative_to(out).as_posix()
                        if Structure is not None:
                            try:
                                a=SpacegroupAnalyzer(Structure.from_file(str(cif)),symprec=symprec)
                                entry['measured_sg']=a.get_space_group_number()
                                entry['measured_point_group']=a.get_point_group_symbol()
                                entry['measured_nonpolar']=entry['measured_point_group'] not in POLAR
                                entry['symmetry_check']='match' if entry['measured_sg']==q['reported_sg'] else 'different_sg'
                            except Exception as e:
                                entry['symmetry_check']='error: '+type(e).__name__
                        else:
                            entry['symmetry_check']='not_run_pymatgen_unavailable'
                except (ValueError, StopIteration, IndexError, np.linalg.LinAlgError) as e:
                    entry.update(status='geometry_error',error=str(e))
            counts[entry['status']]+=1
            records.append(entry)
        print(mpid,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    result={'counts':dict(counts),'symprec':symprec,'independent_symmetry_available':Structure is not None,'records':records}
    (out/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(dict(counts))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/raw/development/ricci'))
    p.add_argument('--out',type=Path,default=Path('data/bcs_reconstructed'))
    p.add_argument('--symprec',type=float,default=0.01)
    a=p.parse_args()
    audit(a.root,a.out,a.symprec)

if __name__=='__main__':
    main()
