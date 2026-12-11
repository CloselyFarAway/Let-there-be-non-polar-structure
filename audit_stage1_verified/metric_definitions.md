# Metric definitions (from code, repository HEAD f73fcef4)

Every definition below is read from the code that ran on delta. That code is byte-identical to git HEAD `f73fcef4` once line endings are normalized; see SOURCE_PROVENANCE.md. Line numbers refer to that revision.

## State, chart and metric

- **State.** The state is `(U, E)`.
  - `U` is the centered fractional offset from the polar structure (N×3). It is centered by subtracting the mean over atoms: `flow.center`, flow.py:17.
  - `E` is the symmetric relative log-strain (3×3).
  - The reference trajectory comes from `flow.Trajectory` (flow.py:41-82):
    - `offsets[k] = frac[k] - frac[0]`, centered over atoms.
    - `strains[k] = target_strain(L0, L_k)`. This is the log of the stretch `x = C⁻¹ L_k`, where `C = chol(L0 L0ᵀ)`, computed as `½ log` of the eigenvalues of `x xᵀ` (lattice.py).
    - Frames are linearly interpolated in time (`at`, flow.py:72-82).
- **Polar lattice.** `L0` is the polar lattice `lattice[0]`. Row vectors are used, so Cartesian = `U @ L0`.
- **Metric.** `DeformationMetric` (deformation_metric.py:18-66). The audit uses ℓ = 1 Å and γ = 1.
  - **Embedding:**
    - `coordinate = vec(U L0)/(√N·ℓ)`
    - `strain = vec(E)·√γ`
    - `joint = [coordinate, strain]`
  - **`raw(Δ)`**, used for all RMSD values (Å):
    - `internal_rms_angstrom = sqrt(mean_atoms ‖ΔU L0‖²)`
    - `strain_frobenius = ‖ΔE‖_F`
  - Fractional differences are taken as plain differences of unwrapped states. There is no minimum-image wrapping inside the audit metric. The states are integrated as unwrapped offsets, so this is consistent, but it is not a torus distance.

## Conditional path and target velocity (training and audit)

`conditional_state` (flow.py:85-102), archive path, `sigma_min = 0` (all audited checkpoints):

- `X_t = q(t) + (1−t) ξ`
- `E_t = e(t)`
- Target velocity:
  - `u_t = q̇(t) − ξ`
  - `ė(t)` for the strain
- The prior noise `ξ` (`noise_draw`, flow.py:27-38) is a Cartesian normal draw with per-atom σ = `noise_scale·(rms_pred + floor)`. Here `noise_scale = .25` and `floor = .01` (checkpoint `settings`). The draw is then mapped to fractional coordinates and centered.
  - `rms_pred` is the model's learned, polar-only scale head (`PolarFlow.scales`).
  - No noise is added to the strain, and the strain starts at E = 0.

The derivative of the sample path is `d/dt[q + (1−t)ξ] = q̇ − ξ`, which equals the target used in training. This was checked against the code; it is not an assumption.

## Training loss (flow.py:137-174)

`total = coordinate + lattice_weight·strain + magnitude_weight·magnitude [+ reconstruction_weight·rec + endpoint_strain_weight·end_strain + direction_weight·direction]`

- `coordinate = mean_atoms ‖(v_x − u_x) L0‖²` (Å²)
- `strain = ‖v_E − ė‖_F²`
- `magnitude`: mean over elements of the squared errors of the learned rms/max scale against the path targets
- `rec`, `end_strain`, `direction`: computed from a differentiable 8-step Euler rollout (`rollout_steps`) started from the same ξ
  - `rec = mean ‖Δ_end − target‖²`
  - `direction = directional_loss`, flow.py:177-191

Variant weights, read from `protocol.json → settings`:

| | reconstruction | endpoint_strain | direction | lattice | magnitude |
|---|---|---|---|---|---|
| V1 | 0 | 0 | 0 | 1 | 1 |
| V2 | 1 | 1 | 0 | 1 | 1 |
| V3 | 1 | 1 | 0.1 | 1 | 1 |

All variants use `noise_scale .25`, `floor .01`, `rollout_steps 8`, `rollout_cap_factor 5` and `rollout_strain_limit .30`. The lattice_weight in the code is the coefficient of the squared strain-velocity error. The code has no term named lambda_E.

## Checkpoint criteria (train_flow.py:238-300, generation_selection.py)

- `best_total.pt` / `best.pt`: the epoch with the lowest **validation** total loss. Validation uses the training objective with a fixed seed (`seed+1`) and one random t per path.
- Every 5th epoch, `evaluate_generation` runs on the 22 validation paths: K = 10, Euler64, cap 5, strain .30, `draw_seed(42, path_id, k)`. The snapshot is saved as `generation_checkpoints/epoch_XXXX.pt` (criterion `generation_snapshot`).
  - `selection_cosine`:
    - For an eligible path (reference rms ≥ .01 Å), it is the cosine between the generated centered displacement `p = U_end L0` and the reference `q = offsets[-1] L0`.
    - A stationary prediction (rms < 1e-8) or a nonfinite one scores −1.
    - It is undefined (None) on an ineligible path.
  - `direction_score` = mean over eligible paths of the mean over all K attempts.
  - `mean_rmsd` = mean over paths of the finite-draw mean of `sqrt(mean‖p−q‖²)`.
- `best_generation.pt` (criterion `generation_feasible`) is the snapshot with the maximum `(direction_score, −rmsd, −strain, −epoch)` among the feasible ones. A snapshot is feasible when it has full finite coverage, `mean_rmsd ≤ 1.1×baseline` and `mean_strain ≤ 1.1×baseline`. The baseline is the original `dmax_030/best.pt`.
- This criterion, S_dir in the handoff, is an **endpoint displacement cosine**. It is not the audit's `conditional_cosine` (next section). The two must not be equated.

## Audit metrics (audit_flow.py, velocity_diagnostics.py)

Each draw is audited as follows:

- **Seed and initial state.** The draw uses `seed = draw_seed(seed, path_id, k)`, with k = 0..K−1, the same draws as GS. The initial state is `(ξ, 0)`, radially bounded by the caps when projected.
- **Base rollout:** `integrate(flow_step …)` with Euler and 64 steps.
  - Each Euler step is followed by centering.
  - When projected, it is also followed by:
    - the cap `bound_offset`, which shrinks the whole centered field so that each atom satisfies `‖U L0‖ ≤ (max_pred + floor)·cap_factor`
    - the strain bound `‖E‖_F ≤ log(1+.30)`
  - `--unprojected` disables both (`caps = None`, `strain_limit = None`; audit_flow.py:77-78).
- **`clean_rmsd` / `clean_strain`:** `raw(X_64 − (q(1), e(1)))`, measured against the clean archived endpoint.
- **`conditional_rmsd`:** `raw(X_64 − X^ref_64)`, measured against the conditional reference state at t = 1. With σ_min = 0 this equals the clean endpoint, so in these runs `conditional_rmsd = clean_rmsd` up to arithmetic.
- **`path_mse`:** the trapezoid time average of `internal_rms(X_j − X^ref_j)²` over the 65 grid points.
- **Teacher-forced velocity metrics** (`vector_metrics`, joint embedding):
  - The model is evaluated on the reference states `X^ref_j` and compared with the target `u_j`. Both vectors are embedded, and `n = u/‖u‖`.
  - Definitions:
    - `a = v·n`
    - `longitudinal2 = (a − ‖u‖)²`
    - `transverse2 = ‖v − a n‖²`
    - `cosine = a/‖v‖`
    - `projection_ratio = a/‖u‖`
    - `speed_ratio = ‖v‖/‖u‖`
  - These are undefined (None) if `‖u‖ < 1e-8`, and the cosine is undefined if `‖v‖ < 1e-8`.
  - The per-draw value is the mean over defined steps 0..63.
  - `conditional_cosine` (summary) is this **teacher-forced** joint cosine, time-averaged. `on_policy` is the same with the model evaluated on the generated states.
- **Aggregation:**
  - Path mean = mean over finite draws.
  - `summary.macro` = mean of path means over paths.
  - Draws and paths are not pooled.
- **`structural_attribution`** (path_attribution.py:32-143):
  - Reference restarts at the window boundaries give the exact telescoping `Δ = initial + Σ_w [S(X^ref_a) − S(X^ref_b)]`.
  - `closure = ‖Σ − Δ‖`.
  - `unpropagated_comparison.relative_error` compares the plain sum of local window defects with Δ.
- **Numerical reference** (`--numerical-refinement r`):
  - Heun with `64·r` and `128·r` steps, from the same actual initial state with the same projection policy.
  - `converged` when the gap between the two is ≤ .001 Å and ≤ .001 strain.
  - `numerical_rmsd = raw(X^Euler64 − X^Heun(128·r))`.
  - With projection active this is an algorithm discrepancy (`projected_algorithm = True`), not an ODE truncation error.
- **Solver sweep:** Euler, Heun and RK4 at equal nominal NFE budgets of 8 to 256. For each, the endpoint is compared with the clean target, the base Euler64 endpoint and (if converged) the Heun reference.
- **Contraction** (contraction.py): the joint pair distance between candidates at each step, `μ = ⟨v_i − v_j, x_i − x_j⟩ / ‖x_i − x_j‖²`. This is an observed quantity, not a Lipschitz bound.
