"""Reconstruct BCS idealized orbits with compatible metric and exact site symmetry."""
from fractions import Fraction
from collections import Counter
import re
import numpy as np
import gemmi


def reconstruct(text, snap_limit=0.01):
    lines = [s.split('#',1)[0].strip() for s in text.splitlines()]
    lines = [s for s in lines if s]
    sg, n = int(lines[0]), int(lines[2])
    cell = [float(Fraction(s)) for s in lines[1].split()]
    if len(cell)!=6 or len(lines)!=n+3 or not 1<=sg<=230:
        raise ValueError('Invalid BCS structure header')
    group = next(g for g in gemmi.spacegroup_table() if g.number==sg and g.is_reference_setting())
    ops = list(group.operations())
    rotations = np.array([op.rot for op in ops],float)/24
    translations = np.array([op.tran for op in ops],float)/24
    old = gemmi.UnitCell(*cell)
    basis = np.array(old.orth.mat.tolist())
    metric = basis.T @ basis
    ideal_metric = np.mean(rotations.transpose(0,2,1) @ metric @ rotations,axis=0)
    lengths = np.sqrt(np.diag(ideal_metric))
    angles = [np.degrees(np.arccos(np.clip(ideal_metric[i,j]/(lengths[i]*lengths[j]),-1,1))) for i,j in [(1,2),(0,2),(0,1)]]
    corrected = [*map(float,lengths),*map(float,angles)]
    lattice = np.linalg.cholesky(ideal_metric) # rows
    stretches = np.sqrt(np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(metric),ideal_metric) @ np.linalg.inv(np.linalg.cholesky(metric).T)))
    identity = np.eye(3)
    species, coords, counts, orbits = [], [], Counter(), []
    for line in lines[3:]:
        el, label, wyckoff, *xyz = line.split()
        if len(xyz)!=3 or not re.fullmatch(r'\d+[a-zA-Z]',wyckoff):
            raise ValueError('Unrecognized Wyckoff row: '+line)
        mult=int(re.match(r'\d+',wyckoff)[0]); x=np.array([float(Fraction(s)) for s in xyz]); x%=1
        # Stabilizer operations are identity on a special position modulo lattice translations.
        delta = rotations @ x + translations-x
        nearest = np.rint(delta)
        residual=(delta-nearest)@lattice
        mask=np.linalg.norm(residual,axis=1)<=snap_limit
        if mask.sum()*mult != len(ops):
            raise ValueError(f'Wyckoff multiplicity {wyckoff} inconsistent with reference setting/stabilizer ({mask.sum()} of {len(ops)})')
        A=(rotations[mask]-identity).reshape(-1,3)
        b=(nearest[mask]-translations[mask]).reshape(-1)
        # Minimize Cartesian displacement subject to affine symmetry constraints.
        transform=np.linalg.inv(lattice.T)
        correction=transform @ np.linalg.lstsq(A @ transform,b-A@x,rcond=None)[0]
        y=x+correction
        shift=float(np.linalg.norm(correction@lattice))
        if shift>snap_limit or np.max(np.abs(A@y-b))>1e-8:
            raise ValueError('Inconsistent site symmetry projection')
        images=(rotations@y+translations)%1
        unique=[]
        for pos in images:
            if not any(np.max(np.abs((pos-q)-np.rint(pos-q)))<1e-7 for q in unique):
                unique.append(pos)
        if len(unique)!=mult:
            raise ValueError(f'Orbit has {len(unique)} sites, expected {mult}')
        for pos in unique:
            if any(np.max(np.abs((pos-q)-np.rint(pos-q)))<1e-7 for q in coords):
                raise ValueError('Overlapping Wyckoff orbits')
            coords.append(pos);species.append(el)
        counts[el]+=mult
        orbits.append({'element':el,'label':label,'wyckoff':wyckoff,'snap_angstrom':shift})
    return {'reported_sg':sg,'setting':group.xhm(),'original_cell':cell,'corrected_cell':corrected,'principal_stretches':stretches.tolist(),'species':species,'frac_coords':np.array(coords).tolist(),'counts':dict(counts),'orbits':orbits}


def write_cif(result, path):
    # P1 expanded CIF avoids downstream implicit re-expansion in another origin choice.
    a,b,c,alpha,beta,gamma=result['corrected_cell']
    lines=['data_bcs_reconstructed',f'_cell_length_a {a:.10f}',f'_cell_length_b {b:.10f}',f'_cell_length_c {c:.10f}',f'_cell_angle_alpha {alpha:.10f}',f'_cell_angle_beta {beta:.10f}',f'_cell_angle_gamma {gamma:.10f}',"_space_group_name_H-M_alt 'P 1'",'_space_group_IT_number 1','loop_','_atom_site_label','_atom_site_type_symbol','_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z','_atom_site_occupancy']
    for i,(el,pos) in enumerate(zip(result['species'],result['frac_coords']),1):
        lines.append(f'{el}{i} {el} '+' '.join(f'{x:.10f}' for x in pos)+' 1')
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
