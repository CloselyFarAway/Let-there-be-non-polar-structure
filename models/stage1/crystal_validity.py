"""Crystallographic and geometric validity of generated Stage 1 structures.

Reuses validation.py (polar/nonpolar point-group sets, angle tolerance 5 deg,
0.5 Å gross-overlap screen). Nonpolar (point group outside the 10 polar
classes) and centrosymmetric (point group in the 11 Laue classes) are separate
properties: e.g. 222 or -4 are nonpolar but not centrosymmetric.
The 0.5 Å distance and the lattice screen are minimal geometry safeguards, not
chemical or dynamical stability tests.
"""
import numpy as np

from .validation import ANGLE_TOLERANCE, DEFAULT_MIN_DISTANCE, NONPOLAR, POLAR, symmetry_info

SYMPRECS = (.001, .01, .05, .1)   # Å
PRIMARY_SYMPREC = .01
LAUE = frozenset({'-1', '2/m', 'mmm', '4/m', '4/mmm', '-3', '-3m', '6/m', '6/mmm', 'm-3', 'm-3m'})
LATTICE_SCREEN = dict(min_angle_deg=20., max_angle_deg=160., min_volume_ratio=.5, max_volume_ratio=2.)
# pymatgen StructureMatcher defaults made explicit; `scale` is varied.
MATCHER = dict(ltol=.2, stol=.3, angle_tol=5., primitive_cell=True, attempt_supercell=False,
               allow_subset=False)
assert POLAR.isdisjoint(LAUE) and LAUE <= NONPOLAR


def tag(symprec):
    return f'{symprec:g}'.replace('.', 'p')


def to_structure(z, frac, lattice):
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice(np.asarray(lattice, dtype=float)), [int(x) for x in z],
                     np.asarray(frac, dtype=float))


def matchers():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    return {'scaled': StructureMatcher(scale=True, **MATCHER),
            'unscaled': StructureMatcher(scale=False, **MATCHER)}


def symmetry(structure, symprec):
    """Space group, point group, polar and centrosymmetric flags at one tolerance."""
    try:
        info = symmetry_info(structure, symprec)
        return dict(space_group=info['space_group'], space_group_symbol=info['space_group_symbol'],
                    point_group=info['point_group'], polar=info['polar'],
                    centrosymmetric=info['point_group'] in LAUE, error=None)
    except Exception as exc:  # noqa: BLE001 - recorded, never counted as success
        return dict(space_group=None, space_group_symbol=None, point_group=None, polar=None,
                    centrosymmetric=None, error=f'{type(exc).__name__}: {exc}')


def geometry(candidate, source, min_distance=DEFAULT_MIN_DISTANCE):
    """Finite/nondegenerate cell, composition, periodic overlap, lattice screen."""
    m = candidate.lattice.matrix
    out = dict(structure_finite=bool(np.isfinite(candidate.frac_coords).all() and np.isfinite(m).all()),
               volume=None, volume_ratio=None, min_angle_deg=None, max_angle_deg=None,
               min_pair_distance=None, overlap=None, composition_preserved=None,
               abnormal_lattice=None, geometry_error=None, geometry_valid=False)
    if not out['structure_finite']:
        return out
    try:
        out['volume'] = float(candidate.volume)
        out['volume_ratio'] = float(candidate.volume/source.volume)
        angles = candidate.lattice.angles
        out['min_angle_deg'], out['max_angle_deg'] = float(min(angles)), float(max(angles))
        out['composition_preserved'] = (len(candidate) == len(source)
                                        and candidate.composition == source.composition
                                        and [s.specie for s in candidate] == [s.specie for s in source])
        if len(candidate) > 1:
            d = candidate.distance_matrix.copy()
            np.fill_diagonal(d, np.inf)
            out['min_pair_distance'] = float(d.min())
        # Neighbor list includes periodic self-images, which the distance matrix omits.
        _, _, _, dist = candidate.get_neighbor_list(min_distance, exclude_self=True)
        out['overlap'] = bool(len(dist) and (dist < min_distance).any()) or (
            out['min_pair_distance'] is not None and out['min_pair_distance'] < min_distance)
        s = LATTICE_SCREEN
        out['abnormal_lattice'] = not (out['volume'] > 1e-8
                                       and s['min_volume_ratio'] <= out['volume_ratio'] <= s['max_volume_ratio']
                                       and s['min_angle_deg'] <= out['min_angle_deg']
                                       and out['max_angle_deg'] <= s['max_angle_deg'])
        out['geometry_valid'] = bool(out['composition_preserved'] and not out['overlap']
                                     and not out['abnormal_lattice'])
    except Exception as exc:  # noqa: BLE001
        out['geometry_error'] = f'{type(exc).__name__}: {exc}'
        out['geometry_valid'] = False
    return out


def reference_symmetry(source, reference, symprecs=SYMPRECS):
    """Polar input and reference parent symmetry at every tolerance."""
    return {s: dict(input=symmetry(source, s), reference=symmetry(reference, s)) for s in symprecs}


def evaluate(candidate, source, reference, refsym, match, symprecs=SYMPRECS):
    """Flat record for one generated structure.

    StructureMatcher tolerances (stol 0.3 of the per-atom free length) can be
    larger than a polar distortion, so a matcher hit alone is not recovery:
    full recovery = matcher hit AND the reference space group at that symprec.
    Reference-distinct nonpolar = valid nonpolar AND not full recovery.
    """
    g = geometry(candidate, source)
    rec = dict(g)
    for name, matcher in match.items():
        key = 'matches_reference_'+name
        try:
            rec[key] = bool(matcher.fit(reference, candidate)) if g['structure_finite'] and g['geometry_error'] is None else None
        except Exception:  # noqa: BLE001
            rec[key] = None
    for s in symprecs:
        t = tag(s)
        sym = symmetry(candidate, s) if g['structure_finite'] else symmetry_failed('nonfinite structure')
        ref, inp = refsym[s]['reference'], refsym[s]['input']
        nonpolar = sym['polar'] is False
        valid = bool(g['geometry_valid'] and nonpolar and inp['polar'] is True)
        same = (sym['space_group'] == ref['space_group']
                if None not in (sym['space_group'], ref['space_group']) else None)
        recovered = bool(g['geometry_valid'] and same is True and rec['matches_reference_scaled'] is True)
        rec.update({f'sg_{t}': sym['space_group'], f'pg_{t}': sym['point_group'],
                    f'polar_{t}': sym['polar'], f'centrosymmetric_{t}': sym['centrosymmetric'],
                    f'symmetry_error_{t}': sym['error'], f'same_sg_as_reference_{t}': same,
                    f'full_recovery_{t}': recovered, f'valid_nonpolar_{t}': valid,
                    f'reference_distinct_nonpolar_{t}': bool(valid and not recovered)})
    return rec


def symmetry_failed(reason):
    return dict(space_group=None, space_group_symbol=None, point_group=None, polar=None,
                centrosymmetric=None, error=reason)


def failed(symprecs=SYMPRECS):
    """Same keys as evaluate() for a draw without a generated structure."""
    rec = dict(structure_finite=False, volume=None, volume_ratio=None, min_angle_deg=None, max_angle_deg=None,
               min_pair_distance=None, overlap=None, composition_preserved=None, abnormal_lattice=None,
               geometry_error='no generated structure', geometry_valid=False,
               matches_reference_scaled=None, matches_reference_unscaled=None)
    for s in symprecs:
        t = tag(s)
        rec.update({f'sg_{t}': None, f'pg_{t}': None, f'polar_{t}': None, f'centrosymmetric_{t}': None,
                    f'symmetry_error_{t}': 'no generated structure', f'same_sg_as_reference_{t}': None,
                    f'full_recovery_{t}': False, f'valid_nonpolar_{t}': False,
                    f'reference_distinct_nonpolar_{t}': False})
    return rec


def input_match_control(source, reference, match):
    """Does the unchanged polar input already 'match' the reference? If so the
    matcher cannot discriminate recovery on that path."""
    out = {}
    for name, matcher in match.items():
        try:
            out['input_matches_reference_'+name] = bool(matcher.fit(reference, source))
        except Exception:  # noqa: BLE001
            out['input_matches_reference_'+name] = None
    return out


def unique_count(structures, groups, matcher):
    """Greedy clusters: same space group (`groups`) and matcher.fit -> duplicate."""
    reps = []
    for s, g in zip(structures, groups):
        if not any(g == rg and matcher.fit(rs, s) for rs, rg in reps):
            reps.append((s, g))
    return len(reps)
