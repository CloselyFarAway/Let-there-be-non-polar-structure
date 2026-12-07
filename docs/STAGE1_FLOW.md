# Stage 1 research model: trajectory-conditioned polar-to-parent flow

Status: initial implementation, not yet executed on real Smidt paths. Keep the
existing multi-head endpoint reconstruction as a separate baseline. Do not
claim that increasing prepare pass rate validates a learning architecture.

## Method

CrystalFlow (Luo et al., 2025, Fig. 1) learns time-dependent vector fields and
integrates them from a prior. DiffCSP (Jiao et al., 2023) provides periodic
equivariant denoising architecture inspiration. Our task differs: fixed species,
given polar crystal, multiple plausible nonpolar endpoints, element-dependent
displacement/noise scales and no artificial lattice noise. The CSPNet message
passing backbone is shared; an additive node context from the original polar
structure, current offset and time conditions the current-state pass. No GAN,
explicit space-group projection or force supervision is used in Stage 1.

Smidt et al. (2020), Methods p. 6 and Fig. 2: relaxed polar and nonpolar
endpoints with linearly interpolated structures evaluated by DFT. These are
not MD or NEB paths. All available verified frames enter training; sample
continuous positions between adjacent frames, not a new straight path built
from modern MP endpoint IDs. Time is a normalized path parameter, not physical
time. No energy, polarization or forces are used as flow labels at this stage.

Use centered, unwrapped fractional offsets x(t) relative to the polar input
and symmetric relative log strain E(t), in a common site order and cell basis.
Interpolate adjacent archive frames piecewise in (x,E). Element-wise RMS
endpoint displacement and maximum internal displacement over the complete
path, in the polar lattice metric, supervise a positive magnitude head.
At inference the head sees only the polar crystal. Same element gets the same
predicted scale within a given crystal; local environment enters via CSPNet.
For multiple paths, scale supervision is path-wise; it does not establish a
guaranteed physical upper bound across all possible parents.

Draw independent Cartesian Gaussian noise once per sample, with sigma_e =
noise_scale * (predicted_RMS_e + floor); convert to the fixed polar reference
fractional metric, remove the global translation gauge. Use the learned
polar-conditioned scale in both train and inference (detach in noise sampling
and train the magnitude head explicitly). Thus target displacement statistics
do not leak into inference or select a target-dependent prior. The centered
noise draws share only the translation-gauge correction, not a prescribed
symmetry mode. Do not noise the lattice. For fixed xi, the noisy state and
exact target velocity are

    x_noisy(t) = x(t) + (1-t) xi
    u_x(t) = dx/dt - xi
    u_E(t) = dE/dt

The loss combines Cartesian-metric coordinate velocity MSE, strain velocity
MSE and element-level magnitude regression. This is a project-specific
conditional flow matching formulation, not the original CrystalFlow objective
or DiffCSP score matching. The default linear schedule is chosen so its
derivative is exact. No separate noise predictor is required for this version.

Generation starts at the supplied polar geometry plus sampled weighted noise
and zero log strain, integrates to t=1 using Euler steps, and repeats with
independent initial noise for multiple candidates. Same conditional prior can
be coupled with different validated paths in training. Diversity is not
guaranteed. Cap internal displacement (not total Cartesian displacement
including homogeneous strain) relative to original polar cell, at each step,
using the learned maximum plus floor times a provisional factor of 1.5. A
common scaling factor preserves the centered field and directions, but one
outlier may shrink every atom. Set cap-factor=0 for unprojected-coordinate
ablation. Strain projection is separate (default limit 0.30); all limits are
sampling heuristics pending calibration and may alter the learned flow.
No explicit correlation/symmetry restrictions on movement direction are
imposed. Future conditional GAN/refinement should learn or enforce physically
plausible collective modes, with independent symmetry validation.

## Verified trajectory JSON contract

A file with top-level trajectories array. Each record:

| Field | Meaning |
| --- | --- |
| path_id | Unique source contribution/path identifier, not just polar MP ID |
| mpid | Current polar ID for grouping/provenance |
| formula | Canonical reduced formula for split grouping |
| frame_ids | Ordered source structure identifiers, one per frame |
| z | N atomic numbers, identical site identities for all frames |
| times | K strictly increasing values, 0 (polar) to 1 (nonpolar) |
| frac | K x N x 3 aligned, consistently unwrapped fractional coordinates |
| lattice | K x 3 x 3 aligned row-vector lattice matrices (Å) |

Verify original roles, provenance, composition, mapping, cell and polarity
before supplying records. All frames of one path share site correspondence;
independent primitive reductions or independent sorting are not permitted.
Preserve original source structures, calculation provenance and transformations
separately. Multiple paths can share one mpid; keep them all. Formula-group
split occurs before sampling/noise; prototype screening remains pending.
The loader validates tensor shape, finite values, timestamps and IDs, not
crystallographic identity or archive roles. No automatic role inference or
silent fallback to synthetic endpoint-only paths. No assumption that all 203
records have ten downloaded frames. The data adapter must inventory and verify
actual available archive structures and path metadata before writing this file.

## Commands

    python -m unittest discover -s tests -p test_stage1_flow.py -v
    python -m models.stage1.train_flow --paths data/generated/stage1/smidt/trajectories.json --overfit 1 --epochs 200 --out outputs/stage1/flow_overfit
    python -m models.stage1.train_flow --paths data/generated/stage1/smidt/trajectories.json --epochs 100 --out outputs/stage1/flow
    python -m models.stage1.predict_flow --checkpoint outputs/stage1/flow/best.pt --cif polar.cif --out outputs/stage1/flow_candidates --candidates 8 --save-path

Generate the required original trajectory artifact using the adapter in [SMIDT_TRAJECTORIES.md](SMIDT_TRAJECTORIES.md), and review its audit before fitting. Training reports vector-field and magnitude
loss, not a generative success rate. Prediction emits numbered CIFs, optional
unwrapped generated paths, per-element scales/actual movement, cap hits and
shared provisional generation validation. Generated paths are model integration
paths, not physical MEPs. All defaults are pilot choices. Compare weighted-noise
flow with noise-scale=0, cap-factor=0, and existing endpoint baseline after
data verification. Use held-out candidate validity, unique parent coverage,
structure reconstruction and lattice/magnitude errors. Cell standardization,
formal symprec, real-data fit and symmetry-aware GAN remain pending.

## Stage 2 decision and formal analysis
Do not add an endpoint reconstruction loss to this primary Stage 1 objective yet. Evaluate generated endpoints and reference coverage first; use those observations to decide whether Stage 2 uses reconstruction at all and at what weight. Retain one-to-many generation. Formal mathematical analysis of the complete model is deferred until the GAN design is implemented; the equations above document a provisional implementation, not a completed proof.

## Three-cohort comparison

Use [STAGE1_PILOT.md](STAGE1_PILOT.md) for the fixed-split training options
and common Ricci endpoint evaluation. The three independently fitted
checkpoints use identical model and loss settings; the evaluator reports
reconstruction errors without adding them to the flow loss. Do not tune
GAN objectives on independent final test data.
