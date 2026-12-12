"""Offline verification of Ricci polar -> nonpolar endpoint pairs (no ISODISTORT).

Source roles come only from the exact MPContribs component names (as in
prepare_ricci_benchmark); records without them are held, never inferred.
For each role-resolved record the published relaxed nonpolar structure is the
reference; the unrelaxed nonpolar structure is verified separately as a
distinct candidate type and is never a training reference here.

Checks (all reported per record, predeclared acceptance below):
  composition / order, endpoint polarity and reported space groups over a
  symprec grid, common-cell correspondence (polar cell; reference supercell if
  needed) with the matcher's supercell matrix and origin translation, Cartesian
  handedness, species-preserving site assignment (unique optimum) and periodic
  unwrapping, relative log-strain within the model's Frobenius cap,
  parent-subgroup embedding (every polar space-group operation, in the polar
  basis and origin, maps the aligned reference onto itself; the reference has a
  strictly larger operation set in that same cell), and exact endpoint
  reconstruction from (U, E).
No irreps or symmetry-mode amplitudes are computed or claimed.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

from .audit_source_overlap import canonical_formula, spacegroup_number
from .prepare_ricci_benchmark import DEFAULT_NAME_MAP, orient_metric, source_named_review, band
from .prepare_trajectories import align_frames
from models.stage1.validation import symmetry_info

SYMPRECS = (0.001, 0.01, 0.05, 0.1)
PRIMARY = 0.01                       # Angstrom, project primary symprec
STRAIN_CAP = math.log1p(0.30)        # Frobenius cap of models.stage1.lattice.bounded_strain at limit 0.30
METRIC_TOL = 1e-3                    # relative Gram residual for an operation to be a lattice isometry
RECON_TOL = 1e-8
POLICY = 'information == "Candidate FE" and overlap status == metadata_screen_clear'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_structure(path):
    from pymatgen.core import Structure
    return Structure.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


def strain_from_lattices(lattice, target):
    """Relative log-strain in the polar cell (same convention as lattice.target_strain)."""
    c = np.linalg.cholesky(lattice @ lattice.T)
    x = np.linalg.solve(c, target)
    values, vectors = np.linalg.eigh(x @ x.T)
    if not np.all(values > 0):
        raise ValueError('nonpositive_stretch')
    return (vectors * (.5 * np.log(values))) @ vectors.T


def lattice_from_strain(lattice, strain):
    c = np.linalg.cholesky(lattice @ lattice.T)
    values, vectors = np.linalg.eigh((strain + strain.T) / 2)
    return c @ ((vectors * np.exp(values)) @ vectors.T) @ np.linalg.solve(c, lattice)


def operations(structure, symprec):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ops = SpacegroupAnalyzer(structure, symprec=symprec, angle_tolerance=5.0).get_symmetry_operations(cartesian=False)
    return [(np.rint(o.rotation_matrix).astype(int), np.asarray(o.translation_vector, float)) for o in ops]


def embedding(polar_ops, species, frac, lattice):
    """Max site / relative metric residual of the polar operations on a structure.

    frac rows are fractional coordinates in the polar basis; each operation is
    x -> W x + w (column convention). Sites must map to same-species sites.
    """
    from scipy.optimize import linear_sum_assignment
    g = lattice @ lattice.T
    site, metric = 0., 0.
    groups = {e: np.array([i for i, s in enumerate(species) if s == e]) for e in set(species)}
    for w_rot, w_tr in polar_ops:
        metric = max(metric, float(np.linalg.norm(w_rot.T @ g @ w_rot - g) / np.linalg.norm(g)))
        image = frac @ w_rot.T + w_tr
        for idx in groups.values():
            d = image[idx][:, None, :] - frac[idx][None, :, :]
            d -= np.round(d)
            dist = np.linalg.norm(d @ lattice, axis=-1)
            i, j = linear_sum_assignment(dist)
            site = max(site, float(dist[i, j].max()))
    return site, metric


def verify(raw, review, cache, kind, rec, symprecs=SYMPRECS):
    """One polar -> nonpolar endpoint pair; kind is 'relaxed' or 'unrelaxed'.

    Fills rec in place (so diagnostics survive a failed check) and raises
    ValueError with the first failed acceptance criterion.
    """
    from pymatgen.core import Structure, Lattice
    from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
    p_id = review['polar_structure_id']
    n_id = review['relaxed_nonpolar_structure_id' if kind == 'relaxed' else 'pseudo_structure_id']
    rec.update(contribution_id=raw['id'], mpid=raw['identifier'], kind=kind,
               polar_structure_id=p_id, nonpolar_structure_id=n_id,
               source_sha256={p_id: sha(cache[p_id]), n_id: sha(cache[n_id])}, checks={})
    c = rec['checks']
    ps, ns = load_structure(cache[p_id]), load_structure(cache[n_id])
    rec.update(formula=ps.composition.reduced_formula, n_polar_sites=len(ps), n_nonpolar_sites=len(ns))
    if not ps.is_ordered or not ns.is_ordered:
        raise ValueError('disordered_endpoint')
    if (canonical_formula(ps.composition.reduced_formula) != canonical_formula(raw['formula'])
            or ps.composition.reduced_composition != ns.composition.reduced_composition):
        raise ValueError('composition_mismatch')
    # Endpoint symmetry over the grid; acceptance at the primary symprec.
    data = raw['data']
    rep_p = spacegroup_number(data['Polar']['spacegroup'])
    rep_n = spacegroup_number(data['Nonpolar']['spacegroup' if kind == 'relaxed' else 'spacegroup|pseudo'])
    sweep = {}
    for s in symprecs:
        try:
            pi, ni = symmetry_info(ps, s), symmetry_info(ns, s)
            sweep[str(s)] = dict(polar_sg=pi['space_group'], nonpolar_sg=ni['space_group'],
                                 polarity_ok=pi['polar'] and not ni['polar'],
                                 reported_sg_ok=pi['space_group'] == rep_p and ni['space_group'] == rep_n)
        except Exception as exc:
            sweep[str(s)] = dict(error=f'{type(exc).__name__}: {exc}')
    c['symmetry_sweep'] = sweep
    c['reported_sg'] = [rep_p, rep_n]
    prim = sweep[str(PRIMARY)]
    if not prim.get('polarity_ok'):
        raise ValueError('endpoint_polarity_mismatch')
    if not prim.get('reported_sg_ok'):
        raise ValueError('reported_space_group_mismatch')
    # Common cell: the reference (or a supercell of it) expressed in the polar cell.
    if len(ns) > len(ps):
        raise ValueError('reference_cell_larger_than_polar_cell')
    matcher = StructureMatcher(ltol=.3, stol=1., angle_tol=15, primitive_cell=False, scale=False,
                               attempt_supercell=True, comparator=ElementComparator())
    trans = matcher.get_transformation(ps, ns)
    aligned = matcher.get_s2_like_s1(ps, ns, include_ignored_species=False)
    if trans is None or aligned is None or len(aligned) != len(ps):
        raise ValueError('common_cell_correspondence_unresolved')
    sc, t, _ = trans
    rec['common_cell'] = dict(reference_supercell_matrix=np.asarray(sc).astype(int).tolist(),
                              reference_supercell_multiplicity=int(round(abs(np.linalg.det(sc)))),
                              origin_translation_frac=np.asarray(t, float).tolist())
    flipped = np.linalg.det(aligned.lattice.matrix) * np.linalg.det(ps.lattice.matrix) < 0
    if flipped:
        aligned = Structure(Lattice(orient_metric(aligned.lattice.matrix, ps.lattice.matrix)),
                            aligned.species, aligned.frac_coords)
        ai = symmetry_info(aligned, PRIMARY)
        if ai['space_group'] != prim['nonpolar_sg'] or ai['polar']:
            raise ValueError('orientation_changes_reference_symmetry')
    rec['common_cell']['handedness_corrected'] = bool(flipped)
    if [s.specie.symbol for s in aligned] != [s.specie.symbol for s in ps]:
        raise ValueError('aligned_site_species_mismatch')
    # Species-preserving unique assignment and periodic unwrapping (shared with Smidt preparation).
    z, frac, lat, steps = align_frames([ps, aligned])
    raw_u = frac[1] - frac[0]
    u = raw_u - raw_u.mean(axis=0)
    e = strain_from_lattices(lat[0], lat[1])
    mag = np.linalg.norm(u @ lat[0], axis=1)
    rec.update(z=z, frac=frac.tolist(), lattice=lat.tolist(),
               endpoint_dmax_angstrom=float(mag.max()), endpoint_rms_angstrom=float(np.sqrt((mag ** 2).mean())),
               max_mapping_step_angstrom=steps[0], strain_frobenius=float(np.linalg.norm(e)),
               principal_log_strains=np.linalg.eigvalsh(e).tolist(),
               polarization=data['Polarization']['value'], polarization_bin=band(data['Polarization']['value']))
    if rec['strain_frobenius'] > STRAIN_CAP:
        raise ValueError('strain_exceeds_model_cap')
    # Parent-subgroup embedding in the polar basis and origin.
    species = [s.specie.symbol for s in ps]
    p_ops = operations(ps, PRIMARY)
    site, metric = embedding(p_ops, species, frac[1], lat[1])
    ref_struct = Structure(Lattice(lat[1]), species, frac[1])
    n_ref_ops = len(operations(ref_struct, PRIMARY))
    index = n_ref_ops / len(p_ops)
    c['embedding'] = dict(polar_operations=len(p_ops), reference_operations_same_cell=n_ref_ops,
                          operation_ratio=index, site_residual_angstrom=site, metric_residual=metric,
                          passes_at={str(s): bool(site <= s and metric <= METRIC_TOL) for s in symprecs})
    if not (site <= PRIMARY and metric <= METRIC_TOL):
        raise ValueError('polar_group_not_embedded_in_reference')
    if not (index >= 2 and abs(index - round(index)) < 1e-9):
        raise ValueError('reference_not_proper_supergroup_in_common_cell')
    # Endpoint reconstruction from the training representation (U uncentered, E).
    rec_lat = lattice_from_strain(lat[0], e)
    gram = float(np.abs(rec_lat @ rec_lat.T - lat[1] @ lat[1].T).max() / np.abs(lat[1] @ lat[1].T).max())
    pos = float(np.abs((frac[0] + raw_u) - frac[1]).max())
    rec_struct = Structure(Lattice(rec_lat), species, frac[0] + u)   # centered U: rigid translation only
    rsym = symmetry_info(rec_struct, PRIMARY)
    c['reconstruction'] = dict(gram_relative_residual=gram, frac_residual=pos,
                               centered_reconstruction_sg=rsym['space_group'])
    if gram > RECON_TOL or pos > RECON_TOL or rsym['space_group'] != prim['nonpolar_sg']:
        raise ValueError('endpoint_reconstruction_failed')
    rec['reference_sg'] = prim['nonpolar_sg']
    rec['polar_sg'] = prim['polar_sg']
    return rec


def trajectory(rec):
    """Two-frame endpoint record readable by models.stage1.train_flow.load_paths (linear path)."""
    return dict(path_id=f"ricci_{rec['contribution_id']}_{rec['kind']}", mpid=rec['mpid'], formula=rec['formula'],
                frame_ids=[rec['polar_structure_id'], rec['nonpolar_structure_id']], times=[0., 1.],
                z=rec['z'], frac=rec['frac'], lattice=rec['lattice'], source='ricci',
                reference_kind=rec['kind'], contribution_id=rec['contribution_id'],
                path_construction='endpoint_linear_geometric (not a minimum energy or physical switching path)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metadata', type=Path, default=Path('data/source_archives/ricci_mpcontribs_full.json'))
    ap.add_argument('--overlap', type=Path, default=Path('data/generated/audit/source_overlap/overlap_audit.json'))
    ap.add_argument('--names', type=Path, default=Path('data/source_archives/ricci_structure_names.json'))
    ap.add_argument('--raw', type=Path, default=Path('data/raw'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit', type=int, help='smoke test: first N role-resolved records')
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        ap.error('output directory is not empty')
    metadata = json.loads(a.metadata.read_text(encoding='utf-8-sig'))
    overlap = json.loads(a.overlap.read_text(encoding='utf-8'))
    names = json.loads(a.names.read_text(encoding='utf-8'))
    status = {r['contribution_id']: r['status'] for r in overlap['ricci_records']}
    cache = {}
    for p in sorted(a.raw.glob('development/ricci/*/references/archive_*.json')):
        sid = p.stem.removeprefix('archive_')
        if sid in cache and p.read_bytes() != cache[sid].read_bytes():
            raise ValueError('conflicting cached structure: ' + sid)
        cache[sid] = p
    seeds = {}
    for p in sorted(a.raw.glob('development/ricci/*/seed_*.json')):
        s = json.loads(p.read_text(encoding='utf-8'))
        for cobj in s['contributions']:
            seeds[cobj['id']] = s['seed_id']
    ledger, verified, held, n_done = [], [], [], 0
    for raw in sorted(metadata, key=lambda r: r['id']):
        cid = raw['id']
        info = raw.get('data', {}).get('Information')
        entry = dict(contribution_id=cid, mpid=raw.get('identifier'), formula=raw.get('formula'),
                     information=info, overlap_status=status.get(cid), curated_seed=seeds.get(cid),
                     cached=all(x['id'] in cache for x in raw['structures']))
        review = source_named_review(raw, names, DEFAULT_NAME_MAP)
        entry['roles_resolved'] = review is not None
        entry['policy_eligible'] = info == 'Candidate FE' and status.get(cid) == 'metadata_screen_clear'
        results = {}
        if not entry['cached']:
            entry['reason'] = 'structures_not_cached'
        elif review is None:
            entry['reason'] = 'source_roles_unresolved'
        elif a.limit is None or n_done < a.limit:
            n_done += 1
            for kind in ('relaxed', 'unrelaxed'):
                r = {}
                try:
                    verify(raw, review, cache, kind, r)
                    r['status'] = 'verified'
                    verified.append(r)
                except Exception as exc:
                    r = {k: v for k, v in r.items() if k not in ('frac', 'lattice', 'z')}
                    r.update(contribution_id=cid, kind=kind, status='held', reason=f'{type(exc).__name__}: {exc}')
                    held.append(r)
                results[kind] = r
            rel = results['relaxed']
            entry['relaxed_status'] = rel['status']
            entry['unrelaxed_status'] = results['unrelaxed']['status']
            entry['training_eligible'] = entry['policy_eligible'] and rel['status'] == 'verified'
            entry['reason'] = (None if entry['training_eligible'] else
                               rel.get('reason') if rel['status'] != 'verified' else 'outside_population_policy')
            entry['unrelaxed_reason'] = results['unrelaxed'].get('reason')
        else:
            entry['reason'] = 'not_run_limit'
        entry.setdefault('training_eligible', False)
        ledger.append(entry)
        print(cid, entry.get('relaxed_status', '-'), entry['reason'] or '', flush=True)
    eligible = {e['contribution_id'] for e in ledger if e['training_eligible']}
    a.out.mkdir(parents=True, exist_ok=True)
    provenance = dict(metadata_sha256=sha(a.metadata), overlap_sha256=sha(a.overlap), names_sha256=sha(a.names),
                      code_sha256=sha(__file__), versions={n: version(n) for n in ('pymatgen', 'spglib', 'numpy', 'scipy')},
                      symprecs=SYMPRECS, primary_symprec=PRIMARY, angle_tolerance_deg=5.0,
                      strain_cap_frobenius=STRAIN_CAP, metric_tolerance=METRIC_TOL, reconstruction_tolerance=RECON_TOL,
                      matcher=dict(ltol=.3, stol=1., angle_tol=15, primitive_cell=False, scale=False, attempt_supercell=True,
                                   note='correspondence search only; acceptance is the explicit checks'),
                      population_policy=POLICY, name_map=DEFAULT_NAME_MAP, limit=a.limit,
                      scope='endpoint verification; no irreps / symmetry-mode amplitudes computed (ISODISTORT deferred)')
    rel = [r for r in verified if r['kind'] == 'relaxed']
    unrel = [r for r in verified if r['kind'] == 'unrelaxed']
    summary = dict(metadata_records=len(metadata), curated_seeds=len(seeds),
                   roles_resolved=sum(e['roles_resolved'] for e in ledger),
                   policy_eligible_roles_resolved=sum(e['roles_resolved'] and e['policy_eligible'] for e in ledger),
                   relaxed_verified=len(rel), unrelaxed_verified=len(unrel), training_eligible=len(eligible),
                   training_eligible_bins=dict(Counter(r['polarization_bin'] for r in rel if r['contribution_id'] in eligible)),
                   reasons=dict(Counter(e['reason'] for e in ledger if not e['training_eligible'])),
                   unrelaxed_reasons=dict(Counter(e.get('unrelaxed_reason') for e in ledger
                                                  if e.get('unrelaxed_status') == 'held')))
    (a.out / 'verification_ledger.json').write_text(json.dumps(dict(provenance=provenance, summary=summary, records=ledger,
        pairs=[{k: v for k, v in r.items() if k not in ('frac', 'lattice', 'z')} for r in verified],
        held_pairs=held),
        indent=1, allow_nan=False), encoding='utf-8')
    for name, rows in (('relaxed_reference_paths.json', [r for r in rel if r['contribution_id'] in eligible]),
                       ('unrelaxed_candidate_paths.json', unrel)):
        (a.out / name).write_text(json.dumps(dict(provenance=provenance, trajectories=[trajectory(r) for r in rows]),
                                             indent=1, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
