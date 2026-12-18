"""Reconstruction skill relative to the identity (no-motion) predictor.

For path m with reference displacement RMS r_m and candidate coordinate
RMSD e_mk (k = finite candidates of that path):

  draw skill        s_mk = 1 - e_mk^2 / r_m^2
  path skill        S_m  = 1 - E_k[e_mk^2] / r_m^2       (= E_k[s_mk])
  ratio of sums     S_b  = 1 - sum_m E_k[e_mk^2] / sum_m r_m^2
                         = sum_m r_m^2 S_m / sum_m r_m^2  (r^2-weighted path skill)

S = 0 is the identity predictor (e = r), S = 1 exact reconstruction, S < 0
worse than not moving. Draw-level and ratio-of-sums skill are different
statistics: the path macro mean weights every path equally, so near-zero r_m
paths can dominate it; ratio of sums weights paths by r_m^2.

Policy: paths with r_m < REFERENCE_FLOOR (Å) are excluded from every skill
and counted separately; a population whose sum of r_m^2 is 0 has undefined
skill (None). Only finite candidates enter E_k; finite coverage is reported
separately, never folded into skill.
"""
from collections import defaultdict
import random

REFERENCE_FLOOR = .01


def path_terms(rows):
    """rows: dicts with path_id, reference_rms, rmsd (None if failed) and optional keys.

    Returns {path_id: dict(r2, mean_e2, attempts, finite, eligible, **first-row labels)}.
    """
    by = defaultdict(list)
    for r in rows:
        by[r['path_id']].append(r)
    out = {}
    for pid, rs in by.items():
        r = float(rs[0]['reference_rms'])
        if any(float(x['reference_rms']) != r for x in rs):
            raise ValueError('inconsistent reference RMS within path '+pid)
        e2 = [float(x['rmsd'])**2 for x in rs if x['rmsd'] not in (None, '')]  # '' = failed (CSV)
        out[pid] = dict(rs[0], r2=r*r, mean_e2=sum(e2)/len(e2) if e2 else None,
                        attempts=len(rs), finite=len(e2), eligible=r >= REFERENCE_FLOOR and bool(e2))
    return out


def path_skill(t):
    return 1-t['mean_e2']/t['r2'] if t['eligible'] else None


def ratio_of_sums(terms):
    ts = [t for t in terms if t['eligible']]
    den = sum(t['r2'] for t in ts)
    return 1-sum(t['mean_e2'] for t in ts)/den if ts and den > 0 else None


def macro(values):
    xs = [x for x in values if x is not None]
    return sum(xs)/len(xs) if xs else None


def summarize(terms, group_key='group', band_key='band'):
    """Path macro, composition-group macro, ratio of sums and distortion-balanced skill."""
    terms = list(terms)
    eligible = [t for t in terms if t['eligible']]
    groups = defaultdict(list)
    for t in eligible:
        groups[t[group_key]].append(t)
    bands = defaultdict(list)
    for t in terms:
        bands[t[band_key]].append(t)
    band_ros = {b: ratio_of_sums(v) for b, v in bands.items()}
    return dict(paths=len(terms), eligible_paths=len(eligible),
                excluded_near_zero=sum(t['r2'] < REFERENCE_FLOOR**2 for t in terms),
                attempts=sum(t['attempts'] for t in terms), finite=sum(t['finite'] for t in terms),
                ratio_of_sums=ratio_of_sums(terms), path_macro=macro(path_skill(t) for t in terms),
                group_macro=macro(ratio_of_sums(v) for v in groups.values()), groups=len(groups),
                band_ratio_of_sums=band_ros,
                distortion_balanced=macro(band_ros.values()))


def cluster_bootstrap(terms, statistic, group_key='group', draws=2000, seed=0, level=.95):
    """Percentile CI resampling composition groups with replacement."""
    groups = defaultdict(list)
    for t in terms:
        groups[t[group_key]].append(t)
    keys = sorted(groups)
    if len(keys) < 2:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        sample = [t for k in (rng.choice(keys) for _ in keys) for t in groups[k]]
        v = statistic(sample)
        if v is not None:
            stats.append(v)
    if not stats:
        return None
    stats.sort()
    lo, hi = stats[int((1-level)/2*len(stats))], stats[min(len(stats)-1, int((1+level)/2*len(stats)))]
    return dict(low=lo, high=hi, draws=len(stats), groups=len(keys), level=level)
