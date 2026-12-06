"""Shared, provisional symmetry and geometry checks for Stage 1."""
import math

POLAR = frozenset({'1','2','m','mm2','4','4mm','3','3m','6','6mm'})
NONPOLAR = frozenset({'-1','2/m','222','mmm','-4','4/m','422','-42m','-4m2',
                      '4/mmm','-3','32','-3m','-6','6/m','622','-6m2','-62m',
                      '6/mmm','23','m-3','432','-43m','m-3m'})
DEFAULT_SYMPREC = 0.01  # provisional; benchmark before freezing
ANGLE_TOLERANCE = 5.0
DEFAULT_MIN_DISTANCE = 0.5  # Angstrom; gross-overlap screen


def symmetry_info(structure, symprec, angle_tolerance=ANGLE_TOLERANCE):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    if not math.isfinite(symprec) or symprec <= 0:
        raise ValueError('symprec must be finite and positive')
    a = SpacegroupAnalyzer(structure, symprec=symprec, angle_tolerance=angle_tolerance)
    pg = a.get_point_group_symbol()
    if pg not in POLAR | NONPOLAR:
        raise ValueError('unrecognized_point_group: ' + str(pg))
    return dict(space_group=a.get_space_group_number(),
                space_group_symbol=a.get_space_group_symbol(),
                point_group=pg, polar=pg in POLAR)


def validate_generation(source, candidate, symprec, min_distance=DEFAULT_MIN_DISTANCE):
    """Success = polar input, nonpolar output, conserved composition, basic geometry."""
    import numpy as np
    if not math.isfinite(min_distance) or min_distance <= 0:
        raise ValueError('min_distance must be finite and positive')
    report = dict(symprec=symprec, angle_tolerance=ANGLE_TOLERANCE,
                  min_distance_threshold_angstrom=min_distance,
                  input_symmetry=None, output_symmetry=None, reasons=[])
    reasons = report['reasons']
    if (not source.is_ordered or not candidate.is_ordered or
            len(source) != len(candidate) or source.composition != candidate.composition):
        reasons.append('composition_or_atom_count_mismatch')
    geometry_ok = (len(candidate) > 0 and np.isfinite(candidate.frac_coords).all()
                   and np.isfinite(candidate.lattice.matrix).all()
                   and math.isfinite(candidate.volume) and candidate.volume > 1e-8)
    if not geometry_ok:
        reasons.append('invalid_geometry')
    else:
        try:
            _, _, _, distances = candidate.get_neighbor_list(min_distance, exclude_self=True)
            # Also catch coincident distinct atoms (some neighbor implementations omit zero).
            d = candidate.distance_matrix.copy()
            np.fill_diagonal(d, np.inf)
            if (d < min_distance).any() or (distances < min_distance).any():
                reasons.append('atomic_overlap')
        except Exception as exc:
            reasons.append('geometry_check_failed: ' + str(exc))
    for key, structure in [('input_symmetry', source), ('output_symmetry', candidate)]:
        try:
            report[key] = symmetry_info(structure, symprec)
        except Exception as exc:
            reasons.append(key + '_failed: ' + str(exc))
    if report['input_symmetry'] is not None and not report['input_symmetry']['polar']:
        reasons.append('input_not_polar')
    if report['output_symmetry'] is not None and report['output_symmetry']['polar']:
        reasons.append('output_still_polar')
    report['success'] = not reasons
    return report
