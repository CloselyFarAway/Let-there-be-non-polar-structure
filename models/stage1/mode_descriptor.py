"""Oracle parent-mode descriptor from the polar input and a supplied parent-group embedding.

Inputs: polar structure (species, fractional coordinates, lattice) and the oracle
parent operation set H (right cosets of the polar cell lattice, polar basis, as
data_pipeline.parent_verifier.cell_operations). Never uses reference atomic
correspondence, displacement, strain, geometry or symmetrized parent coordinates.

Global features (fixed order, see GLOBAL_NAMES):
  polar / parent point group one-hot (32 + 32), parent space group one-hot (230),
  parent centering letter one-hot (7), log2 point-group index, log2 translation index,
  polar-invariant subspace dimension one-hot (k = 1, 2, 3), action of the additional
  (H \\ G rotation) operations on the polar-invariant subspace (fractions: fixes it
  pointwise / reverses it / maps it otherwise), additional operation types
  (fractions: inversion, mirror, 2/3/4/6-fold rotation, -3/-4/-6 rotoinversion).
Site features: log2(|H-orbit| / |G-orbit|) and |H-orbit| / N, with orbits from the
permutation each operation induces on the *polar* sites (species-preserving optimal
assignment of the operation's image of the polar input).
"""
from collections import Counter
import math

import numpy as np

POINT_GROUPS = ('1', '-1', '2', 'm', '2/m', '222', 'mm2', 'mmm', '4', '-4', '4/m', '422', '4mm', '-42m',
                '4/mmm', '3', '-3', '32', '3m', '-3m', '6', '-6', '6/m', '622', '6mm', '-6m2', '6/mmm',
                '23', 'm-3', '432', '-43m', 'm-3m')
CENTERING = ('P', 'A', 'B', 'C', 'I', 'F', 'R')
OP_TYPES = ('inversion', 'mirror', 'rot2', 'rot3', 'rot4', 'rot6', 'roto3', 'roto4', 'roto6')
GLOBAL_NAMES = (tuple(f'polar_pg_{p}' for p in POINT_GROUPS) + tuple(f'parent_pg_{p}' for p in POINT_GROUPS)
                + tuple(f'parent_sg_{n}' for n in range(1, 231)) + tuple(f'centering_{c}' for c in CENTERING)
                + ('log2_point_index', 'log2_translation_index', 'invariant_dim_1', 'invariant_dim_2',
                   'invariant_dim_3', 'extra_fix_invariant', 'extra_reverse_invariant', 'extra_other_invariant')
                + tuple(f'extra_{t}' for t in OP_TYPES))
SITE_NAMES = ('log2_orbit_merge', 'orbit_fraction')
ORBIT_TOL = 2.0        # Angstrom: max image-to-site distance accepted for an orbit assignment (BCS maxdelta)
AMBIGUITY_GAP = 0.05   # Angstrom: nearest vs second-nearest same-species site closer than this -> ambiguous


def _wrap(x):
    return x - np.round(x)


def sg_info(number):
    from pymatgen.symmetry.groups import SpaceGroup
    g = SpaceGroup.from_int_number(int(number))
    return dict(point_group=g.point_group, centering=g.symbol[0], crystal_system=g.crystal_system)


def cartesian_rotation(w_rot, lattice):
    """Nearest orthogonal Cartesian matrix of a fractional rotation (row lattice)."""
    r = lattice.T @ w_rot @ np.linalg.inv(lattice.T)
    u, _, vt = np.linalg.svd(r)
    return u @ vt


def op_type(r):
    det, tr = np.linalg.det(r), np.trace(r)
    if det > 0:
        n = {-1: 2, 0: 3, 1: 4, 2: 6}.get(int(round(tr)))
        return f'rot{n}' if n else None
    if round(tr) == -3:
        return 'inversion'
    if round(tr) == 1:
        return 'mirror'
    n = {0: 3, -1: 4, -2: 6}.get(int(round(tr)))     # -3: tr 0, -4: tr -1, -6: tr -2
    return f'roto{n}' if n else None


def invariant_basis(rotations):
    a = np.vstack([w - np.eye(3) for w in rotations])
    _, s, vt = np.linalg.svd(a)
    return vt[int((s > 1e-8).sum()):].T


def site_permutations(ops, species, frac, lattice):
    """Permutation of polar sites induced by each op; returns (perms, max_dist, ambiguous)."""
    from scipy.optimize import linear_sum_assignment
    idx = {e: np.array([i for i, s in enumerate(species) if s == e]) for e in set(species)}
    perms, worst, ambiguous = [], 0., False
    for w_rot, w_tr in ops:
        image = frac @ np.asarray(w_rot).T + w_tr
        perm = np.empty(len(frac), int)
        for e, ii in idx.items():
            d = np.linalg.norm(_wrap(image[ii][:, None, :] - frac[ii][None, :, :]) @ lattice, axis=-1)
            r, c = linear_sum_assignment(d)
            perm[ii[r]] = ii[c]
            worst = max(worst, float(d[r, c].max()))
            if len(ii) > 1:
                s = np.sort(d, axis=1)
                if np.any((s[:, 1] - s[:, 0]) < AMBIGUITY_GAP):
                    ambiguous = True
        perms.append(perm)
    return perms, worst, ambiguous


def orbits(perms, n):
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for p in perms:
        for i, j in enumerate(p):
            a, b = root(i), root(int(j))
            if a != b:
                parent[b] = a
    roots = np.array([root(i) for i in range(n)])
    size = Counter(roots.tolist())
    return np.array([size[r] for r in roots]), roots


def _homomorphic(ops, perms, pairs=24):
    rng = np.random.default_rng(0)
    rots = [np.asarray(w, float) for w, _ in ops]
    for _ in range(min(pairs, len(ops) ** 2)):
        i, j = rng.integers(len(ops), size=2)
        w = rots[i] @ rots[j]
        tr = rots[i] @ ops[j][1] + ops[i][1]
        k = next((m for m, (r, s) in enumerate(ops) if np.allclose(np.asarray(r, float), w, atol=1e-6)
                  and np.abs(_wrap(tr - s)).max() < 1e-3), None)
        if k is None or not np.array_equal(perms[k], perms[i][perms[j]]):
            return False
    return True


def descriptor(species, frac, lattice, polar_ops, parent_ops, polar_sg, parent_sg):
    """Returns dict(global=list, site=list[list], key=tuple, flags=list, audit=dict)."""
    frac, lattice = np.asarray(frac, float), np.asarray(lattice, float)
    n = len(species)
    pp, hp = sg_info(polar_sg), sg_info(parent_sg)
    g = np.zeros(len(GLOBAL_NAMES))
    g[POINT_GROUPS.index(pp['point_group'])] = 1
    g[32 + POINT_GROUPS.index(hp['point_group'])] = 1
    g[64 + parent_sg - 1] = 1
    g[294 + CENTERING.index(hp['centering'])] = 1
    eye = np.eye(3)
    pure = lambda ops: sum(np.allclose(w, eye) for w, _ in ops)
    t_index = pure(parent_ops) / pure(polar_ops)
    p_index = (len(parent_ops) / pure(parent_ops)) / (len(polar_ops) / pure(polar_ops))
    g[301], g[302] = math.log2(p_index), math.log2(t_index)
    basis = invariant_basis([np.asarray(w, float) for w, _ in polar_ops])
    k = basis.shape[1]
    if k:
        g[303 + k - 1] = 1
    g_rots = {(np.round(np.asarray(w, float), 6) + 0.).tobytes() for w, _ in polar_ops}
    extra = {}
    for w, _ in parent_ops:
        key = (np.round(np.asarray(w, float), 6) + 0.).tobytes()
        if key not in g_rots:
            extra[key] = np.asarray(w, float)
    act, types = Counter(), Counter()
    for w in extra.values():
        if k:
            img = w @ basis
            if np.allclose(img, basis, atol=1e-6):
                act['fix'] += 1
            elif np.allclose(img, -basis, atol=1e-6):
                act['reverse'] += 1
            else:
                act['other'] += 1
        types[op_type(cartesian_rotation(w, lattice))] += 1
    m = max(len(extra), 1)
    g[306], g[307], g[308] = act['fix'] / m, act['reverse'] / m, act['other'] / m
    for j, t in enumerate(OP_TYPES):
        g[309 + j] = types[t] / m
    flags = []
    if types.get(None):
        flags.append('unclassified_operation_type')
    perm_g, _, _ = site_permutations(polar_ops, species, frac, lattice)
    perm_h, worst, ambiguous = site_permutations(parent_ops, species, frac, lattice)
    (og, rg), (oh, rh) = orbits(perm_g, n), orbits(perm_h, n)
    if worst > ORBIT_TOL:
        flags.append('orbit_assignment_distance_exceeds_tolerance')
    if ambiguous:
        flags.append('orbit_assignment_near_degenerate')
    # orbit-stabilizer: each H-orbit size divides |H / T_cell|
    if np.any(len(parent_ops) % oh):
        flags.append('orbit_size_not_dividing_group_order')
    # induced site map must be a group action: perm(h1 h2) == perm(h1) o perm(h2)
    if not _homomorphic(parent_ops, perm_h):
        flags.append('orbit_assignment_not_homomorphic')
    site = np.stack([np.log2(oh / og), oh / n], axis=1)
    merge = Counter((species[i], round(float(oh[i] / og[i]), 4)) for i in range(n))
    key = (int(polar_sg), int(parent_sg), round(p_index, 6), round(t_index, 6),
           tuple(np.round(g[306:], 4).tolist()), tuple(sorted(merge.items())))
    ratios = Counter(round(float(oh[i] / og[i]), 4) for i in range(n))
    transferable = key[:5] + (tuple(sorted((r, round(c / n, 4)) for r, c in ratios.items())),)
    return dict(global_=g.tolist(), site=site.tolist(), key=key, transferable_key=transferable, flags=flags,
                audit=dict(point_index=p_index, translation_index=t_index, invariant_dim=k,
                           extra_rotations=len(extra), max_orbit_assignment_distance_angstrom=worst,
                           orbit_merge=dict(Counter(f'{s}x{r}' for (s, r), c in merge.items() for _ in range(c)))))
