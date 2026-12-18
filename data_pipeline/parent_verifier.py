"""Common polar -> parent pair verifier and parent-family / gauge utilities.

One verifier for every source (Smidt reference, Ricci relaxed / unrelaxed,
BCS-generated candidate). It generalizes verify_ricci_pairs.verify (same
matcher, tolerances, embedding and reconstruction tests) to arbitrary input
structures and leaves source-specific acceptance (reported space groups,
population policy) to the caller.

Gauge / family conventions (all in the fixed polar chart of one polar input):
  * U is the centered fractional displacement in the polar basis, E the
    relative log-strain (Cartesian, symmetric); translation gauge removed.
  * Valid gauge transformations of a parent geometry are the polar input's own
    space-group operations g (they fix the polar input), with the site
    permutation they induce on the polar input.  g acts as U_pi(i) = W U_i,
    E -> R E R^T (R the Cartesian rotation of W).
  * A parent family is the parent operation set H (polar basis, centered
    parent) up to conjugation by g and a shift along the polar-invariant
    directions (the centering convention fixes the parent origin only up to
    this subspace).  Space-group number alone is never used as a family key.
No irreps / symmetry-mode amplitudes are computed (ISODISTORT deferred).
"""
from collections import Counter, defaultdict
import copy
import hashlib
from itertools import product
import json

import numpy as np

from .verify_ricci_pairs import (SYMPRECS, PRIMARY, STRAIN_CAP, METRIC_TOL, RECON_TOL,
                                 strain_from_lattices, lattice_from_strain, operations, embedding)
from .prepare_ricci_benchmark import orient_metric
from .prepare_trajectories import align_frames
from models.stage1.validation import symmetry_info

MATCHER = dict(ltol=.3, stol=1., angle_tol=15, primitive_cell=False, scale=False, attempt_supercell=True)
ANGLE_TOL = 5.0
OP_TOL = 1e-3            # fractional tolerance when comparing operation translations
PERM_TOL = 2 * PRIMARY   # Angstrom, site matching under a polar operation
# Reasons that put a candidate on hold for review (possibly valid); everything else rejects.
HELD_REASONS = frozenset({'common_cell_correspondence_unresolved', 'alternate_site_assignment_requires_review',
                          'polar_group_not_embedded_in_reference', 'orientation_changes_reference_symmetry',
                          'symmetry_analysis_failed', 'reported_measured_sg_disagreement',
                          'parent_cell_larger_than_polar_cell', 'endpoint_reconstruction_failed'})
# Failures of the matcher's min-RMS correspondence that a polar-consistent re-basing can resolve.
RETRY_REASONS = frozenset({'polar_group_not_embedded_in_reference', 'orientation_changes_reference_symmetry'})


class PairFailure(ValueError):
    pass


def structure_hash(s):
    """Content hash of an ordered structure (lattice, species order, wrapped coordinates; 1e-8 rounding)."""
    frac = np.round(np.asarray(s.frac_coords, float), 8) % 1.0
    frac = np.round(frac, 8) % 1.0
    payload = dict(lattice=np.round(s.lattice.matrix, 8).tolist(),
                   species=[x.specie.symbol for x in s], frac=frac.tolist())
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()


def unique_operations(structure, symprec):
    """Space-group operations modulo lattice translations.

    pymatgen can list the same operation twice with translations differing by a
    lattice vector (e.g. 0 and 1), which inflates operation counts / indices.
    """
    out = []
    for w_rot, w_tr in operations(structure, symprec):
        t = w_tr % 1.0
        if not any((w_rot == r).all() and np.abs(_wrap(t - s)).max() <= OP_TOL for r, s in out):
            out.append((w_rot, t))
    return out


def cell_operations(structure, symprec):
    """All space-group operations as right cosets of the cell's basis lattice.

    spglib lists only operations whose rotation maps the given cell basis onto
    itself, so a parent described in a polar supercell / conventional cell can
    lose operations (e.g. P-43m in a hexagonal R3m cell). Here the operations
    are taken from the structure's primitive cell (same Cartesian frame),
    combined with the cell's pure translations and expressed in the cell's
    fractional basis; rotations may then be non-integer. Each element is
    (W, w mod 1) with x -> W x + w (column convention).
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    cell_ops = unique_operations(structure, symprec)
    pure = [t for w_rot, t in cell_ops if (w_rot == np.eye(3, dtype=int)).all()]
    try:
        prim = structure.get_primitive_structure(tolerance=max(5 * symprec, .05), use_site_props=False)
    except Exception:
        return cell_ops
    if len(prim) * len(pure) != len(structure):
        return cell_ops
    lt = structure.lattice.matrix.T
    lt_inv = np.linalg.inv(lt)
    out = []
    for op in SpacegroupAnalyzer(prim, symprec=symprec, angle_tolerance=ANGLE_TOL).get_symmetry_operations(cartesian=True):
        w_rot = lt_inv @ op.rotation_matrix @ lt
        w_rot = np.where(np.abs(w_rot - np.rint(w_rot)) < 1e-6, np.rint(w_rot), w_rot)
        w_tr = lt_inv @ op.translation_vector
        for t in pure:
            cand = (w_tr + t) % 1.0
            if not any(np.abs(w_rot - r).max() < 1e-6 and np.abs(_wrap(cand - s)).max() <= OP_TOL for r, s in out):
                out.append((w_rot, cand))
    if len(out) < len(cell_ops):
        return cell_ops
    return out


def species_stats(species, cart):
    mag = np.linalg.norm(cart, axis=1)
    out = {}
    for el in sorted(set(species)):
        m = mag[[i for i, s in enumerate(species) if s == el]]
        out[el] = dict(n=int(len(m)), rms_angstrom=float(np.sqrt((m ** 2).mean())), max_angstrom=float(m.max()))
    return out


def verify_pair(ps, ns, rec, reported_polar_sg=None, reported_parent_sg=None, symprecs=SYMPRECS,
                source_correspondence=False):
    """Verify one (polar input, parent) pair in the polar input's chart.

    source_correspondence=True uses the source's own site order and unwrapped
    coordinates (Smidt path endpoints) instead of a matcher correspondence.

    Fills rec in place (diagnostics survive a failure) and raises PairFailure
    with the first failed criterion. Returns arrays for the aligned pair.
    """
    from pymatgen.core import Structure, Lattice
    from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from models.stage1.crystal_validity import geometry
    c = rec.setdefault('checks', {})
    rec.update(formula=ps.composition.reduced_formula, n_polar_sites=len(ps), n_parent_sites_source=len(ns),
               polar_structure_hash=structure_hash(ps), parent_structure_hash=structure_hash(ns))
    if not ps.is_ordered or not ns.is_ordered:
        raise PairFailure('disordered_endpoint')
    if ps.composition.reduced_composition != ns.composition.reduced_composition:
        raise PairFailure('composition_mismatch')
    sweep = {}
    for s in symprecs:
        try:
            pi, ni = symmetry_info(ps, s), symmetry_info(ns, s)
            sweep[str(s)] = dict(polar_sg=pi['space_group'], parent_sg=ni['space_group'],
                                 polar_point_group=pi['point_group'], parent_point_group=ni['point_group'],
                                 polarity_ok=pi['polar'] and not ni['polar'])
        except Exception as exc:
            sweep[str(s)] = dict(error=f'{type(exc).__name__}: {exc}')
    c['symmetry_sweep'] = sweep
    prim = sweep[str(PRIMARY)]
    if 'error' in prim:
        raise PairFailure('symmetry_analysis_failed')
    rec.update(polar_sg=prim['polar_sg'], parent_sg_measured=prim['parent_sg'])
    if not symmetry_info(ps, PRIMARY)['polar']:
        raise PairFailure('polar_input_not_polar')
    if not prim['polarity_ok']:
        raise PairFailure('parent_is_polar')
    c['reported_sg'] = [reported_polar_sg, reported_parent_sg]
    c['reported_sg_agreement'] = dict(
        polar=None if reported_polar_sg is None else reported_polar_sg == prim['polar_sg'],
        parent=None if reported_parent_sg is None else reported_parent_sg == prim['parent_sg'])
    rec['parent_reduced_to_primitive'] = False
    if source_correspondence:
        # The source supplies the correspondence (same cell, site order and path-unwrapped coordinates).
        if len(ns) != len(ps) or [s.specie.symbol for s in ns] != [s.specie.symbol for s in ps]:
            raise PairFailure('source_correspondence_species_order_mismatch')
        rec['common_cell'] = dict(parent_supercell_matrix=np.eye(3, dtype=int).tolist(),
                                  parent_supercell_multiplicity=1, origin_translation_frac=[0., 0., 0.],
                                  correspondence='source_frame_order')
        return _complete(ps, ns, rec, prim, symprecs, source_frames=True)
    if len(ns) > len(ps):
        prim_ns = SpacegroupAnalyzer(ns, symprec=PRIMARY, angle_tolerance=ANGLE_TOL).find_primitive()
        if prim_ns is None or len(prim_ns) > len(ps):
            raise PairFailure('parent_cell_larger_than_polar_cell')
        ns = prim_ns
        rec['parent_reduced_to_primitive'] = True
    if len(ps) % len(ns):
        raise PairFailure('site_multiplicity_incompatible')
    matcher = StructureMatcher(comparator=ElementComparator(), **MATCHER)
    trans = matcher.get_transformation(ps, ns)
    aligned = matcher.get_s2_like_s1(ps, ns, include_ignored_species=False)
    if trans is None or aligned is None or len(aligned) != len(ps):
        raise PairFailure('common_cell_correspondence_unresolved')
    sc, t, _ = trans
    rec['common_cell'] = dict(parent_supercell_matrix=np.asarray(sc).astype(int).tolist(),
                              parent_supercell_multiplicity=int(round(abs(np.linalg.det(sc)))),
                              origin_translation_frac=np.asarray(t, float).tolist(),
                              correspondence='structure_matcher_min_rms')
    try:
        return _complete(ps, aligned, rec, prim, symprecs)
    except PairFailure as first:
        if str(first) not in RETRY_REASONS:
            raise
        rec['checks']['matcher_correspondence_failure'] = str(first)
        failures = Counter()
        for k, (cost, alt, m) in enumerate(alternative_correspondences(ps, aligned)):
            trial = copy.deepcopy(rec)
            trial['common_cell'].update(correspondence='polar_consistent_alternative', alternative_rank=k,
                                        alternative_rebasing=m.tolist(), alternative_rms_angstrom=cost)
            try:
                out = _complete(ps, alt, trial, prim, symprecs)
            except PairFailure as exc:
                failures[str(exc)] += 1
                continue
            rec.clear()
            rec.update(trial)
            return out
        rec['checks']['alternative_correspondence_failures'] = dict(failures)
        raise first


def alternative_correspondences(ps, aligned):
    """Equal-volume re-basings of the matcher-aligned parent onto the polar metric.

    StructureMatcher returns the minimum-RMS correspondence, which can place a
    parent axis on a polar-inequivalent axis. Each integer re-basing m
    (|det m| = 1) with lattice parameters close to the polar cell gets its own
    origin (anchor-site translations) and species-preserving optimal assignment.
    Sorted by RMS; acceptance is still the full set of checks in _complete.
    """
    from scipy.optimize import linear_sum_assignment
    from pymatgen.core import Structure, Lattice
    species = [s.specie.symbol for s in ps]
    a_species = [s.specie.symbol for s in aligned]
    pf, lat_p = ps.frac_coords, ps.lattice.matrix
    counts = Counter(species)
    anchor = min(counts, key=lambda el: (counts[el], el))
    i0 = species.index(anchor)
    idx_p = {el: np.array([k for k, s in enumerate(species) if s == el]) for el in counts}
    idx_a = {el: np.array([k for k, s in enumerate(a_species) if s == el]) for el in counts}
    out, seen = [], set()
    for _, _, scale in aligned.lattice.find_all_mappings(ps.lattice, ltol=MATCHER['ltol'], atol=MATCHER['angle_tol']):
        m = np.rint(scale).astype(int)
        if abs(round(np.linalg.det(m))) != 1 or m.tobytes() in seen:
            continue
        seen.add(m.tobytes())
        b = m @ aligned.lattice.matrix
        f = aligned.frac_coords @ np.linalg.inv(m)
        best = None
        for j in idx_a[anchor]:
            g = f + (pf[i0] - f[j])
            perm, cost = np.empty(len(pf), int), 0.
            for el in counts:
                d = _wrap(g[idx_a[el]][None, :, :] - pf[idx_p[el]][:, None, :]) @ lat_p
                dist = (d ** 2).sum(-1)
                r, c = linear_sum_assignment(dist)
                perm[idx_p[el][r]] = idx_a[el][c]
                cost += float(dist[r, c].sum())
            if best is None or cost < best[0]:
                best = (cost, perm, pf[i0] - f[j])
        cost, perm, t = best
        g = f[perm] + t
        g = pf + _wrap(g - pf)
        out.append((float(np.sqrt(cost / len(pf))), Structure(Lattice(b), species, g), m))
    out.sort(key=lambda x: x[0])
    return out


def _complete(ps, aligned, rec, prim, symprecs, source_frames=False):
    from pymatgen.core import Structure, Lattice, Element
    from models.stage1.crystal_validity import geometry
    c = rec['checks']
    flipped = np.linalg.det(aligned.lattice.matrix) * np.linalg.det(ps.lattice.matrix) < 0
    if flipped:
        aligned = Structure(Lattice(orient_metric(aligned.lattice.matrix, ps.lattice.matrix)),
                            aligned.species, aligned.frac_coords)
        ai = symmetry_info(aligned, PRIMARY)
        if ai['space_group'] != prim['parent_sg'] or ai['polar']:
            raise PairFailure('orientation_changes_reference_symmetry')
    rec['common_cell']['handedness_corrected'] = bool(flipped)
    species = [s.specie.symbol for s in ps]
    if [s.specie.symbol for s in aligned] != species:
        raise PairFailure('aligned_site_species_mismatch')
    if source_frames:
        z = [Element(s).Z for s in species]
        frac = np.asarray([ps.frac_coords, aligned.frac_coords], float)
        lat = np.asarray([ps.lattice.matrix, aligned.lattice.matrix], float)
        steps = [float(np.linalg.norm((frac[1] - frac[0]) @ lat[1], axis=1).max())]
    else:
        try:
            z, frac, lat, steps = align_frames([ps, aligned])
        except ValueError as exc:
            raise PairFailure(str(exc)) from None
    raw_u = frac[1] - frac[0]
    shift = raw_u.mean(axis=0)
    u = raw_u - shift
    e = strain_from_lattices(lat[0], lat[1])
    cart = u @ lat[0]
    mag = np.linalg.norm(cart, axis=1)
    rec['common_cell']['centering_shift_frac'] = shift.tolist()
    rec.update(dmax_angstrom=float(mag.max()), rms_angstrom=float(np.sqrt((mag ** 2).mean())),
               max_mapping_step_angstrom=steps[0], strain_frobenius=float(np.linalg.norm(e)),
               principal_log_strains=np.linalg.eigvalsh(e).tolist(),
               species_displacement=species_stats(species, cart),
               exceeds_model_strain_cap=bool(np.linalg.norm(e) > STRAIN_CAP))
    # Parent-subgroup embedding in the polar basis and origin (as verify_ricci_pairs).
    p_ops = cell_operations(ps, PRIMARY)
    site, metric = embedding(p_ops, species, frac[1], lat[1])
    centered = Structure(Lattice(lat[1]), species, frac[0] + u)
    h_ops = cell_operations(centered, PRIMARY)
    index = len(h_ops) / len(p_ops)
    c['embedding'] = dict(polar_operations=len(p_ops), parent_operations_same_cell=len(h_ops),
                          operation_ratio=index, site_residual_angstrom=site, metric_residual=metric,
                          passes_at={str(s): bool(site <= s and metric <= METRIC_TOL) for s in symprecs})
    if not (site <= PRIMARY and metric <= METRIC_TOL):
        raise PairFailure('polar_group_not_embedded_in_reference')
    if not (index >= 2 and abs(index - round(index)) < 1e-9):
        raise PairFailure('reference_not_proper_supergroup_in_common_cell')
    rec_lat = lattice_from_strain(lat[0], e)
    gram = float(np.abs(rec_lat @ rec_lat.T - lat[1] @ lat[1].T).max() / np.abs(lat[1] @ lat[1].T).max())
    pos = float(np.abs((frac[0] + raw_u) - frac[1]).max())
    rsym = symmetry_info(Structure(Lattice(rec_lat), species, frac[0] + u), PRIMARY)
    c['reconstruction'] = dict(gram_relative_residual=gram, frac_residual=pos,
                               centered_reconstruction_sg=rsym['space_group'])
    if gram > RECON_TOL or pos > RECON_TOL or rsym['space_group'] != prim['parent_sg']:
        raise PairFailure('endpoint_reconstruction_failed')
    geo = geometry(centered, ps)
    rec['geometry'] = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in geo.items()}
    rec['parent_sg'] = prim['parent_sg']
    return dict(z=z, species=species, frac=frac, lattice=lat, u=u, e=e, polar_ops=p_ops, parent_ops=h_ops)


# ---------------------------------------------------------------- gauge / families

def _wrap(x):
    return x - np.round(x)


def _key(w_rot):
    return (np.round(np.asarray(w_rot, float), 6) + 0.).tobytes()


def conjugate(g, op):
    """g h g^-1 for affine ops (W, w): x -> W x + w."""
    r, rt = g
    w_rot, w_tr = op
    new_rot = r @ w_rot @ np.linalg.inv(r)
    new_rot = np.where(np.abs(new_rot - np.rint(new_rot)) < 1e-6, np.rint(new_rot), new_rot)
    return new_rot, (r @ w_tr + rt - new_rot @ rt) % 1.0


def shifted(op, t):
    w_rot, w_tr = op
    return w_rot, (w_tr + t - w_rot @ t) % 1.0


def contains(big, small, tol=OP_TOL):
    """Every op of small is in big (rotation equal, translation equal mod lattice)."""
    index = defaultdict(list)
    for w_rot, w_tr in big:
        index[_key(w_rot)].append(w_tr)
    for w_rot, w_tr in small:
        if not any(np.abs(_wrap(w_tr - b)).max() <= tol for b in index.get(_key(w_rot), ())):
            return False
    return True


def invariant_basis(polar_ops):
    """Fractional basis (3 x k) of directions fixed by every polar rotation (polar axis / plane)."""
    a = np.vstack([w_rot - np.eye(3) for w_rot, _ in polar_ops])
    _, s, vt = np.linalg.svd(a)
    rank = int((s > 1e-8).sum())
    return vt[rank:].T


def _shift_candidates(hc, h2, basis):
    k = basis.shape[1]
    if k == 0:
        yield np.zeros(3)
        return
    by_rot = defaultdict(list)
    for w_rot, w_tr in h2:
        by_rot[_key(w_rot)].append(w_tr)
    chosen, rank = [], 0
    for w_rot, w_tr in hc:
        m = (np.eye(3) - w_rot) @ basis
        new = np.linalg.matrix_rank(np.vstack([x[0] for x in chosen] + [m]), tol=1e-8)
        if new > rank:
            chosen.append((m, w_rot, w_tr))
            rank = new
        if rank == k:
            break
    if not chosen:
        yield np.zeros(3)
        return
    options = [[(m, _wrap(b - w_tr) + np.array(n)) for b in by_rot.get(_key(w_rot), ())
                for n in product((-1, 0, 1), repeat=3)] for m, w_rot, w_tr in chosen]
    for combo in product(*options):
        a = np.vstack([x[0] for x in combo])
        y = np.concatenate([x[1] for x in combo])
        s = np.linalg.lstsq(a, y, rcond=None)[0]
        if np.abs(a @ s - y).max() <= OP_TOL:
            yield basis @ s


def relate(h1, h2, polar_ops, relation='equal'):
    """Is H1 (or a subgroup relation) gauge-equivalent to H2?

    relation 'equal': g H1 g^-1 shifted == H2;  'sub': g H1 g^-1 shifted subset of H2.
    Returns (g index, shift) of the first witness or None.
    """
    if relation == 'equal' and len(h1) != len(h2):
        return None
    if relation == 'sub' and (len(h2) % len(h1) or len(h1) >= len(h2)):
        return None
    basis = invariant_basis(polar_ops)
    rot2 = sorted(_key(w) for w, _ in h2)
    for gi, g in enumerate(polar_ops):
        hc = [conjugate(g, h) for h in h1]
        rots = sorted(_key(w) for w, _ in hc)
        if relation == 'equal' and rots != rot2:
            continue
        if relation == 'sub' and not set(rots) <= set(rot2):
            continue
        for t in _shift_candidates(hc, h2, basis):
            moved = [shifted(h, t) for h in hc]
            if contains(h2, moved) and (relation == 'sub' or contains(moved, h2)):
                return gi, t.tolist()
    return None


def polar_permutations(polar_ops, species, frac0, lat0, tol=PERM_TOL):
    """Site permutation and strain-frame rotation induced by each polar op on the polar input.

    The third element is the rotation in the Cholesky frame of the polar metric, the frame
    in which strain E is defined (lattice.deform: L = c Q, deformed = c expm(E) Q). With
    c = chol(L L^T) it is R_c = c^-1 W^T c = Q (L^-1 W^T L) Q^T, Q = c^-1 L; before the
    2026-12-15 fix this was the lab-frame rotation L^-1 W^T L (wrong for Q != I, audit D7).
    """
    out = []
    chol = np.linalg.cholesky(lat0 @ lat0.T)
    for w_rot, w_tr in polar_ops:
        image = frac0 @ w_rot.T + w_tr
        perm = np.full(len(frac0), -1)
        for i, x in enumerate(image):
            d = _wrap(frac0 - x) @ lat0
            dist = np.linalg.norm(d, axis=1)
            dist[[j for j, s in enumerate(species) if s != species[i]]] = np.inf
            j = int(np.argmin(dist))
            if dist[j] > tol:
                perm = None
                break
            perm[i] = j
        if perm is None or len(set(perm.tolist())) != len(perm):
            continue
        rot = np.linalg.solve(chol, w_rot.T @ chol)   # row-vector rotation in the Cholesky (strain) frame
        out.append((perm, w_rot, rot))
    return out


def _sym_fn(m, fn):
    values, vectors = np.linalg.eigh((m + m.T) / 2)
    return (vectors * fn(values)) @ vectors.T


def apply_gauge(u, e, perm, w_rot, rot):
    """Gauge image of (u, e) under a polar operation (W, w) with strain-frame rot = c^-1 W^T c.

    Coordinates: U_perm(i) = W U_i (fractional, row vectors). Strain: the relabelled parent
    metric W^-T G1 W^-1 expressed as a log strain of the polar Cholesky frame,
    E' = 1/2 log(rot^-1 exp(2E) rot^-T). This is exact for any W (also when the polar input
    is only approximately W-symmetric) and equals rot^T E rot when rot is orthogonal.
    """
    new = np.empty_like(u)
    new[perm] = u @ w_rot.T
    a = np.linalg.inv(rot)
    return new, _sym_fn(a @ _sym_fn(2 * e, np.exp) @ a.T, np.log) / 2


def distances(a, b, lat0, gammas=(.1, 1., 10.), ell=1.):
    """Coordinate RMS (Angstrom), log-strain Frobenius and joint distances in the fixed chart."""
    d = (a[0] - b[0]) @ lat0
    coord = float(np.sqrt((d ** 2).sum(axis=1).mean()))
    strain = float(np.linalg.norm(a[1] - b[1]))
    out = dict(coordinate_rms_angstrom=coord, strain_frobenius=strain)
    for g in gammas:
        out[f'joint_gamma_{g:g}'] = float(np.sqrt((coord / ell) ** 2 + g * strain ** 2))
    return out


def gauge_min_distances(a, b, gauges, lat0, gammas=(.1, 1., 10.)):
    """Raw (identity) distances plus the minimum over polar-gauge images of a, per component."""
    raw = distances(a, b, lat0, gammas)
    best = {k: (v, None) for k, v in raw.items()}
    for gi, (perm, w_rot, rot) in enumerate(gauges):
        d = distances(apply_gauge(*a, perm, w_rot, rot), b, lat0, gammas)
        for k, v in d.items():
            if v < best[k][0] - 1e-12:
                best[k] = (v, gi)
    return raw, {k: v[0] for k, v in best.items()}, {k: v[1] for k, v in best.items()}


def noise_rms_centered(site_scales):
    """Expected per-atom Cartesian RMS of centered isotropic noise with per-site sigma
    (trace of models.stage1.deformation_metric.centered_covariance / N)."""
    s = np.asarray(site_scales, float)
    n = len(s)
    return float(np.sqrt(3 * (s ** 2).sum() * (1 - 1 / n) / n))
