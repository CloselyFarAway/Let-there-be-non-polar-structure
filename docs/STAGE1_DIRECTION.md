# Stage 1.5 — Direction-aware Flow Matching

## Objective and scope

Keep the baseline CSPNet, trajectory loss, strain and species magnitude heads.
Add endpoint supervision using a differentiable Euler rollout from the same
polar-only noise draw used by local CFM training. No symmetry loss, space
group conditioning or symmetry projection. The GAN will study residual
correction and symmetry restoration; correct direction does not guarantee
perfect reconstruction or physical switching.

For centered fractional offsets x, polar lattice L, Cartesian d = x L and
reference q = x_ref L, use:

- L_rec = mean_i ||d_i - q_i||^2 (Å^2).
- L_end_strain = ||E_pred - E_ref||_F^2.
- L_dir = 0.5 (1 - collective cosine) + 0.5 magnitude-weighted mean site
  (1 - cosine). Both use the reference-active sites (||q_i|| >= 0.01 Å).
  Predicted site norms use a 0.01 Å floor; the collective prediction norm
  uses 0.01 sqrt(n_active) Å. Near-zero references are masked; stationary
  predictions are penalized, all-inactive targets contribute zero.
- L_total = L_original + w_rec L_rec + w_end L_end_strain + w_dir L_dir.

Rollout starts at t=0 with the learned species-weighted noise, not an
intermediate reference state. Caps are detached during training to avoid
directly optimizing the magnitude head to manipulate the cap. Its existing
supervised loss remains. Train with 8 Euler steps initially (memory/time
tradeoff), evaluate at 64; check solver-step sensitivity later.
No extra network parameters; all new weights default to zero and preserve
the old objective/checkpoint format. The inference CLI keeps its legacy cap
default 1.5: pass 5 explicitly. Direction loss is dimensionless; proposed
weights are starting values, not optimized. Single-reference supervision
may reduce sample diversity, so evaluate multiple draws and diversity.

## Controlled Model B experiment (PowerShell)

Run tests first:

    python -m unittest discover -s tests -p "test_direction_flow.py" -v
    python -m unittest discover -s tests -p "test_stage1_flow.py" -v

V1: re-evaluate the original checkpoint at cap 5 to obtain new direction
diagnostics (new output directory).

    python -m models.stage1.evaluate_flow --benchmark data/generated/stage1/ricci_benchmark/benchmark.json --dmax-030 outputs/stage1/dmax_030/best.pt --out outputs/stage1/ricci_B_v1_direction_metrics --candidates 20 --cap-factor 5

V2: reconstruction + endpoint strain only, same seed, data, architecture,
epochs and optimizer as the original B.

    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030_v2 --reconstruction-weight 1 --endpoint-strain-weight 1 --rollout-steps 8 --rollout-cap-factor 5

V3: add direction (only difference from V2).

    python -m models.stage1.train_flow --paths data/generated/stage1/smidt_full/trajectories.json --split data/generated/stage1/cohorts/splits.json --cohort dmax_030 --out outputs/stage1/dmax_030_v3 --reconstruction-weight 1 --endpoint-strain-weight 1 --direction-weight 0.1 --rollout-steps 8 --rollout-cap-factor 5

Use the same evaluation as V1, replacing checkpoint and output path for
V2/V3. Train from scratch, not warm-started. New settings and loss
components are recorded. Best checkpoint uses each variant's validation
objective; total loss is not comparable across variants. Select further
settings on Smidt validation, not the Ricci development set or Smidt test.
Repeat promising settings across seeds, control optimizer updates for
cohort comparison. Run A/C after the Model B objective comparison.

## Direction diagnostics

evaluate_flow accepts one or more cohort checkpoints (same training settings
required for simultaneous multi-cohort comparison). Per candidate:
collective cosine on all centered sites, angle, magnitude ratio, positive
site rate on active reference sites, species-resolved direction, and
nonnegative least-squares scalar alpha and residual RMSD. Undefined cosines
are null with coverage counts; stationary predictions count as nonpositive.
Oracle alpha uses the true parent and is only a diagnostic, not a generator
or a deployable selection rule. Mean/best metrics are macro-averaged by
input pair; best RMSD and best direction may be different draws.
Candidate JSON preserves unwrapped fractional offsets and relative
log-strain, so GAN training can later use aligned residuals without CIF
rounding/reordering. Reference-dependent fields must never be GAN inputs at
inference. For arbitrary input CIF, predict_flow exports polar cell and
ordered input atoms along with these generated states.

## Evidence and limitations

The two cap runs have matching benchmark/checkpoint hashes, seed 42,
20 draws, 64 steps, symprec 0.01 Å and all other recorded settings.
900 candidate keys match. At cap 5: A 148/300, B 145/300, C 10/300
candidates beat identity RMSD. Relative to cap 1.5, RMSD changed
(>1e-7 Å) for A 141 (26 better/115 worse), B 13 (1/12),
C 242 (3/239). All outputs P1; one C candidate flagged atomic_overlap.
No evidence yet that all candidate directions are correct. CIF ZIP
contained 900 files, archive integrity passed; symmetry not independently
recomputed. Ricci is development-only, not an independent final test.
No changes to original training dataset or architecture. New objective
requires actual fitting and generation verification.
