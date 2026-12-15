# Stage 1 Multimodal CFM — Phase A–D Final Readiness Audit (2026-12-15)

Branch `research/stage1-multimodal`. This is an audit of completed work only. No production
fitting was run, no code, data, split, checkpoint, architecture, loss or hyperparameter was
changed, and Phase E has not started. The audit re-executes two things deliberately: the four
smoke flows and the fold_2 estimator, to check determinism (section A). It also reproduces the
published toy learned fields (section E). Machine-readable classification:
[audit/audit_summary.json](audit/audit_summary.json). Arm tables: [audit/arm_tables.json](audit/arm_tables.json).

**Verified** means re-computed in this audit from the stored artifacts. **Recorded** means
taken from earlier reports and not re-derived.

## A. Execution integrity and reproducibility

| Item | Value | Status |
| --- | --- | --- |
| Run code | `8e109a60`, deployed as `git archive` tar on delta (no local modifications) | verified |
| Audit code | `96f21805` (`multimodal_audit.py`, `multimodal_toy_audit.py`, tests); `multimodal_gauge_scope.py` is committed with these results | verified |
| Inputs | `conditions.json` sha256 `ed1da94c…`, identical on PC and delta | verified |
| Server | delta node01, Rocky 9.5, 2× Xeon 6740P, 6 threads/job, no GPU (CUDA none) | verified |
| Server env | Python 3.14.6, torch 2.15.0+cpu, numpy 2.5.3, scipy 1.18.1, pymatgen 2026.12.3, spglib 2.7.0 | verified |
| PC env | Python 3.14.7, torch 2.15.0+cpu, numpy 2.5.3, scipy 1.18.1, pymatgen 2026.8.30, spglib 2.7.0 | verified |
| Tests | 156/156 OK on PC ([log](audit/logs/tests_pc.log)) and on delta ([log](audit/logs/tests_delta.log)) | verified |

Runs (commands in [audit/provenance/](audit/provenance/); hashes in `SHA256SUMS_server_*.txt`):

| Run | PBS | Seed | Updates | Wall time | Result |
| --- | --- | --- | --- | --- | --- |
| Estimator fold_1 / 2 / 3 | 1627[1-3] | 42 | 10000 each (eval every 250) | 3:41 / 2:07 / 3:44 | complete |
| Flow smoke M0–M3, fold_1 overfit subset | 1628 | 42 | 400 each | 7–17 s each | complete |
| Inference smoke, 5 outer conditions, K=12, Euler 64 | 1628 | draw-hash seeds | — | 33 s | complete |
| Audit (tests, data, estimator, overfit, outer, determinism) | 1629 | — | — | ~31 min CPU | all steps exit 0 |
| PC estimators (2026-12-13) | — | 42 | fold_1/3 killed at ~7000; fold_2 complete | — | fold_1/3 incomplete (no outputs, empty dirs deleted); fold_2 superseded, record kept in `estimators/pc_superseded_fold_2/` |

Determinism ([audit/determinism.json](audit/determinism.json)): I re-executed all four 400-update
flows and the fold_2 estimator on delta with the original code. Parameter tensors, loss
histories (excluding wall time) and checkpoint sha256 were **bit-identical** to the originals.
The smoke inference was reproduced draw by draw: nearest distance and cap hits matched for all
240 candidates. Every candidate, loss and parameter is finite, and every checkpoint loads.

Cross-machine **WARNING**:
- The PC fold_2 estimator selected the same update (2500) as delta, but its internal-val loss
  differs (0.14652 vs 0.14514). This is thread/hardware float nondeterminism.
- The published toy is reproduced exactly only with torch's default 6 threads. With 4 threads,
  the float32 losses differ at about 1e-8.
- pymatgen differs between PC and delta. The frozen inputs were built on PC.

Phase E should declare one execution environment.

## B. Data, sampling and leakage

Every check in [audit/data/data_audit.json](audit/data/data_audit.json) passes, recomputed
independently from the parent index, polar index, alias manifest and historical splits:

- **Frozen population:** 571 conditions, 672 families and 83 multifamily conditions. Each fold
  holds 224 families (189 / 192 / 190 conditions).
- **Fold separation:** zero shared reduced formulas, material IDs and known aliases between
  any outer fold and its training folds. No group is split across folds.
- **Historical Smidt test set:** 22 paths in 20 conditions. None is present, and no remaining
  condition shares a formula, material ID or alias with them. The manifest excludes 21
  conditions, which includes their group members. All 174 Smidt paths in the population keep
  their historical outer fold.
- **Zhang & Zhu:** no source category from this dataset is present. The pipeline code mentions
  it only in docstrings and manifest strings.
- **Representatives and M0:** one representative per family, chosen by source priority with
  `parent_id` tie-breaking. M0 is `families[0]`. Both were reproduced with 0 mismatches. M0
  sources: BCS 242, Ricci relaxed 162, Smidt 157, Ricci unrelaxed 10.
- **Smoke exposure** ([table](audit/data/exposure_per_family.csv)): 6 training conditions and
  12 families (6 for M0).
  - Totals equal the 400-update budget.
  - No ineligible family was sampled, and every eligible family was sampled at least once.
  - Counts are consistent with uniform condition, then uniform family: χ² p = 0.33 for M1–M3
    and p = 0.97 for M0.
  - **WARNING:** M1–M3 use one `random.Random(seed)` stream, so their (condition, family, t)
    sequences are identical. This gives common random numbers by construction; Phase E should
    state it.
  - Full-population exposure is **NOT TESTED**.

Source provenance is kept in every table (`category`). BCS and Ricci unrelaxed candidates are
crystallographic supervision, not DFT ground truth.

## C. Frozen magnitude estimators

Full results: [audit/estimator/estimator_audit.json](audit/estimator/estimator_audit.json), with
per-species predictions and per-condition noise tables alongside. Reports and histories are in
[estimators/](estimators/); checkpoints remain on delta (hashes in `audit_summary.json`).

| Fold | Fit / internal-val conditions (groups) | Selected update | Internal val | Final val | Species RMS error, RMS over entries (fit / val / outer) |
| --- | --- | --- | --- | --- | --- |
| 1 | 328 / 54 (44) | 2250 | 0.1379 | 0.1714 | 0.236 / 0.218 / 0.268 Å |
| 2 | 328 / 51 (42) | 2500 | 0.1451 | 0.1714 | 0.229 / 0.226 / 0.258 Å |
| 3 | 324 / 57 (46) | 2500 | 0.1137 | 0.1374 | 0.226 / 0.221 / 0.261 Å |

**PASS:**
- The selected update equals the argmin of the internal-val history.
- Checkpoint hashes match the reports, and inputs hashes match.
- Fit/val group overlap is 0, and the outer fold is never used for selection. Outer rows are
  reported as diagnostics only.
- The forward signature is `(z, polar, lattice)`: polar-only.
- Targets were recomputed independently in numpy and match:
  - species RMS = sqrt(mean over families of the mean of |u_f,i L|²);
  - species max = max over families of the max of |u_f,i L|.
- Floor convention: σ_i = α (rms_i + 0.01 Å).
- Each smoke run records the estimator sha256, which equals the file and the report. Flow
  training only reads the estimator.

**Calibration (WARNING).** Values are median predicted/reference species-RMS ratios.
- Small distortions are strongly overestimated: 5.3–11.4 for reference dmax < 0.1 Å and
  1.6–3.5 for 0.1–0.3 Å. Distortions of at least 0.3 Å are close to calibrated (0.90–1.06).
- Smidt conditions are overestimated (1.36–2.11).
- Multifamily conditions are underestimated (0.73–0.87; fold_1 internal val 1.01), while single-family conditions are
  overestimated (1.09–1.33).
- Internal-val loss rises after 2250–2500 of the 10000 updates, an early overfit.

**Noise.**
- Centered RMS by Monte Carlo agrees with the analytic value: median ratio 0.995, 5–95%
  range 0.96–1.02.
- Centering removes about 3% of the RMS.
- The initial cap projection was never active (0 of 32 draws in every condition and fold).
- Median noise-to-reference RMS ratio: 0.42–0.45.

## D. Mathematical and implementation consistency

| Check | Result |
| --- | --- |
| 1 Source | Centered per-site isotropic Cartesian Gaussian; M2 adds Sym(3) noise. Analytic covariance agrees with MC (C). **PASS** |
| 2 Path | X_t = (1−t)X0 + tX1 for coordinates and strain. **PASS** |
| 3 Tangent / sign | Target X1 − X0, integrated with +v. For M0 the analytic optimal velocity equals the tangent (irreducible error ≤ 1e-13). **PASS** |
| 4 Loss | mean_i ‖Δv_i L‖² (Å², polar metric) + ‖ΔE‖_F², unit weights, no normalization. The strain term is about 1% of the loss. **PASS** (scale noted) |
| 5 Constraints | Velocity, noise and targets centered (max mean u 9e-10); symmetric strain head. **PASS** |
| 6 State | Training and inference use the same (centered fractional offset, log strain) state. **PASS** |
| 7 Reconstruction | `deform` equals `lattice_from_strain` (Gram residual ≤ 1e-15); fixed atom correspondence, unwrapped polar chart. **PASS** |
| 8 Caps | Coordinate cap 5(max+floor), strain Frobenius cap log 1.3; no activation in any smoke candidate. **PASS** |
| M2 | Orthonormal Sym(3) basis preserves the Frobenius norm. σ_e = 0.0072 comes from the full training fold (not the subset); coordinate and strain draws are independent. **PASS** |
| M3 | The descriptor sees the polar structure plus the oracle operation set H, never family ID, u, E or reference geometry. H and its origin are derived from the reference parent (oracle by design, not deployable). **PASS** |
| Descriptor flags | 90 flagged families (orbit distance > 2 Å: 72; not homomorphic: 34; near-degenerate: 26; orbit size not dividing the order: 5) and one within-condition collision (mp-2542 F1/F2) are kept and reported, not stratified. Only mp-1016108@cb62a6f6d953#F2 (near-degenerate) appears in the smoke sets. **WARNING** |

**D4. Early-time family decision (WARNING).** M0, M1 and M3 have zero strain noise. For t > 0
the strain state t·E_f therefore identifies the family whenever families differ in strain.

Teacher forcing against the analytic marginal-optimal field
v*(s,t) = Σ_f w_f (X_f − s)/(1−t) gives:
- an irreducible conditional variance of 0.04–0.065 Å² at t = 0.05 (M1, M2), about 6e-4 at
  t = 0.25, and 0 afterwards;
- for M3, 0 at all times (oracle descriptor);
- a posterior on the true family of 0.66–0.89 at t = 0.05.

Three consequences:
- The family decision is concentrated at very early time, and the optimal field is
  discontinuous at t = 0.
- Many BCS candidates have E = 0 and are separated only by coordinates.
- A raw V1 loss near zero is attainable away from t ≈ 0. A large remaining loss is therefore
  approximation error, not irreducible multimodal variance.

**D7. Strain gauge frame bug (FAIL, pre-existing).** `data_pipeline.parent_verifier.apply_gauge`
rotates E with the lab-frame Cartesian rotation, `rot.T @ E @ rot`. But E is defined in the
Cholesky frame of the polar metric: L = cQ and the deformed lattice is c·exp(E)·Q.

Every polar operation is a parent symmetry, so each gauge image of a verified reference must
equal the reference. With the current code this fails for **110 families in 102 conditions**
(maximum 0.35 Frobenius; Ricci relaxed 85, BCS 21, Ricci unrelaxed 4, Smidt 0). With the
frame-consistent rotation Q·rot·Qᵀ the maximum residual is 1.3e-3 (float32 and symmetry
tolerance). Scope table: [audit/gauge_frame/](audit/gauge_frame/).

What it affects: gauge-minimized distances only, namely
- geometry-variant deduplication and pair diagnostics in parent database v1;
- this audit's duplicate counts. Duplicates were 0 here, and the bug can only hide duplicates,
  not create them.

What it does not affect: family identity (operation-set relation), the frozen population,
representatives, training, sampling and all M0–M3 runs.

It **blocks** any Phase E metric that uses gauge-minimized distances. The fix requires
researcher approval; nothing was changed.

## E. Two-mode toy

The original benchmark saved no learned networks. I re-executed the identical code path (same
seeds, budget and data stream) and accepted a reproduced field only if it matched the published
Euler-200 proportion, median distance and final loss **exactly**. All four fields matched.
Results: [audit/toy/toy_audit.json](audit/toy/toy_audit.json). All comparisons use the same
20000 initial samples.

| Case | Published (learned, Euler 200) | Learned, RK4 1600 (converged) | Analytic, RK4 to 1−ε | Analytic, Euler 200 | Field error | Solver error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1D 0.5/0.5 | 0.5037 | 0.5037 | 0.5012 | 0.5012 | +0.0025 | 0.0000 |
| 1D 0.7/0.3 | 0.6681 | 0.6676 | 0.7006 | 0.7011 | **−0.0330** | +0.0005 |
| 3D 0.5/0.5 | 0.5056 | 0.5056 | 0.4966 | 0.4966 | +0.0089 | 0.0000 |
| 3D 0.7/0.3 | 0.7391 | 0.7383 | 0.7011 | 0.7017 | **+0.0372** | +0.0008 |

- **Solver:** learned Euler converges monotonically from 25 to 1600 steps (1D 0.7/0.3: 0.6716
  at 25 steps, 0.6677 at 1600). RK4 is already converged at 25 steps. The analytic field
  integrated with Euler reaches the target within one SE from 200 steps.
- **Analytic integration:** the error is within one binomial SE (0.0032–0.0035).
- **Learned field:** the unequal-weight error is a learned-field approximation error.
  - The 1D split point of the learned flow is x0* = 0.43 against the analytic Φ⁻¹(0.7) =
    0.524. Along the 3D mode axis it is 0.65.
  - Velocity error against v* on the true marginal is 0.007–0.075 for t ≤ 0.9, rising to 0.8–2.1
    at t = 0.99 (the point-mass singularity).
  - The irreducible variance is 3.3–4.8 for t ≤ 0.25 and 0 for t ≥ 0.75.
  - The mode split is decided in the high-variance early window, where the small learned error
    shifts the boundary.
- **Mass between modes:** learned endpoints farther than 0.1 from both targets are 1.5–4.9%
  (analytic: 0); the median distance to the nearest target is 0.026–0.039.

**Not resolved.** Uniform family weights in the real-material arms do not remove this error. A
balanced 0.5/0.5 field still shifts the split by 0.0065 in 1D and 0.0375 in 3D.

## F. Small-subset overfit (fold_1 training subset, 6 conditions / 12 families, 400 updates)

These conditions were seen in training (training-subset competence, not generalization).
Per-condition, per-family, per-candidate and teacher-forced tables are in
[audit/overfit/](audit/overfit/). The summary below is the stochastic K = 12; N0 is reported
separately.

| Arm | Loss first → last | TF raw / approx / irreducible at t=0.05 | Same at t=0.5 | TF cosine at t=0.5 | Nearest coordinate skill, median | Nearest cosine | Amplitude ratio | Strain error | Multifamily coverage (top share) | Nonpolar @0.01 | N0 coordinate skill |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| M0 | 7.77 → 0.095 | 0.139 / 0.139 / 0 | 0.080 / 0.080 / 0 | 0.80 | 0.58 | 0.58 | 1.06 | 0.024 | 0.50 (0.90) | 0/72 | 0.07 |
| M1 | 7.78 → 0.154 | 0.237 / 0.169 / 0.055 | 0.147 / 0.147 / 0 | 0.71 | 0.40 | 0.54 | 0.99 | 0.041 | 0.67 (0.83) | 0/72 | 0.46 |
| M2 | 7.69 → 0.146 | 0.220 / 0.136 / 0.065 | 0.141 / 0.141 / 0 | 0.71 | 0.34 | 0.49 | 0.96 | 0.049 | 0.67 (0.90) | 0/72 | 0.49 |
| M3 | 7.55 → 0.144 | 0.225 / 0.225 / 0 | 0.135 / 0.135 / 0 | 0.71 | 0.36 | 0.48 | 1.01 | 0.040 | 0.67 (0.79) | 0/72 | 0.21 |

Teacher-forced (TF) errors are coordinate plus strain squared errors, in Å² plus Frobenius². The
squared tangent norm is about 0.26. The mean coordinate skill is negative in every arm (−0.12 to
−0.62) because of mp-1025567 F1 (reference RMS 0.064 Å, below the noise RMS of about 0.15 Å) and
mp-1020712 (cosine below 0).

Observations:
- **Collapse:** mp-1019509 (3 families) collapses to one family in every arm (F1 for M0, F3
  otherwise). mp-1020712 collapses for M1–M3.
- **M3 conditioning:** the conditioned family is nearest for 22/48 multifamily draws, and N0
  outputs for different conditioned families are nearly identical. The oracle descriptor is
  barely used after 400 updates.
- **Loss:** about 0.16 for M1–M3, of which the irreducible part averaged over t is about 0.01.
  (The irreducible figure is the mean over the 5-point t grid.) It is still decreasing slowly (0.172 → 0.165 between the 201–300 and 301–400 windows).

**Verdict (WARNING).** Training is stable and the fields learn partial direction and magnitude,
but the training subset is not reproduced at 400 updates. Most of the remaining error is
reducible approximation error. Whether the model can fit the subset at a longer budget is
**NOT TESTED**.

## G. End-to-end inference smoke (5 held-out fold_1 conditions, K=12, Euler 64)

Outputs: [audit/outer_smoke/](audit/outer_smoke/) (per-condition, per-family, candidates,
failures).

| Arm | Generated / finite | Cap or strain-cap activations | Geometry invalid | Polar / nonpolar @0.01 | Single: candidate→reference | Multi: candidate→reference | Multi: reference→candidate | Multifamily coverage (top share) | Coordinate skill, median | Cosine | Amplitude ratio | Strain error | N0 skill |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| M0 | 60 / 60 | 0 | 0 | 60 / 0 | 0.41 | 0.46 | 0.61 | 0.61 (0.86) | −0.07 | 0.48 | 1.05 | 0.10 | 0.40 |
| M1 | 60 / 60 | 0 | 0 | 60 / 0 | 0.34 | 0.45 | 0.57 | 0.78 (0.83) | 0.12 | 0.52 | 0.88 | 0.11 | 0.44 |
| M2 | 60 / 60 | 0 | 0 | 60 / 0 | 0.29 | 0.41 | 0.55 | 0.78 (0.83) | 0.22 | 0.56 | 0.74 | 0.10 | 0.50 |
| M3 | 60 / 60 | 0 | 0 | 60 / 0 | 0.35 | 0.44 | 0.55 | 0.78 (0.83) | 0.09 | 0.47 | 0.81 | 0.10 | 0.47 |

- **Strata:** single-family conditions are the Ricci relaxed references (2); multifamily
  conditions are BCS candidates (3). The 3-family mp-1016108@cb62a6f6d953 collapses to F3 in
  every arm, and F1/F2 (reference RMS about 0.75 Å) are never nearest.
- **Matched draws:** the Gaussian draws are common across arms. The initial coordinate RMS is
  identical (0.152 Å), M2 strain draws use a separate stream, and the budget is K = 12 for
  every arm. N0 is reported separately: 1 per condition, and 1 per family for M3.
- **Duplicates:** the duplicate rate is 0. These counts use gauge-minimized distances and are
  affected by the D7 bug, which can only under-count duplicates.
- **Crystallography (WARNING):**
  - 0 nonpolar candidates at any symprec from 0.001 to 0.1 Å, for every arm, in both sets,
    including N0.
  - At 0.01 and 0.05 Å every candidate is P1; at 0.1 Å, 242 of 264 are. The endpoints keep the
    isotropic source noise and lose even the polar symmetry.
  - No verified embedding and no family recovered by operation set; reference-distinct verified
    candidates: 0.
- **M3** (oracle, conditional diagnostics only, not discovery): the conditioned family is
  nearest for 16/36 multifamily draws.
- **Failures:** there were no numerical failures. For inspection, the candidate with the
  largest candidate-to-reference distance per arm and condition is preserved: initial state,
  endpoint, every 8-step integration history and the references
  ([outer](audit/outer_smoke/failure_cases.json), [overfit](audit/overfit/failure_cases.json)).
  Full raw states are on delta (`runs/audit/*/raw_states.json.gz`).

## H. Readiness assessment (no ranking from smoke runs)

| | M0 | M1 | M2 | M3 |
| --- | --- | --- | --- | --- |
| Mathematical validation | PASS | PASS; WARNING D4 | PASS (Sym(3) noise verified); WARNING D4 | PASS (oracle-only descriptor); WARNING D6 |
| Software validation | PASS (tests, determinism) | PASS | PASS | PASS |
| Training stability | PASS | PASS | PASS | PASS |
| Small-subset overfit competence | WARNING / NOT TESTED at longer budget | same | same | same; conditioning weakly used |
| Inference pipeline integrity | PASS | PASS | PASS | PASS |
| Crystallographic outcomes | WARNING (0 nonpolar, all P1) | same | same | same |
| Shared evaluation utilities | FAIL D7 (gauge-minimized distances) | same | same | same |
| Unresolved limitations | estimator calibration C2, toy E2, cross-machine A3 | same | same | same |

**Production-blocking:** D7, for any evaluation that uses gauge-minimized distances (duplicates,
candidate–candidate separation, DB variant deduplication). It does not block fitting itself.

**Scientific limitations that Phase E or controlled follow-ups would investigate:**
- G2: symmetry loss of generated endpoints;
- F2: subset competence;
- E2: learned-field mode-weight error;
- D4: early-time family decision;
- C2: estimator calibration.

### Proposed controlled follow-up tests (each needs researcher approval)

1. **D7:** fix the `apply_gauge` strain rotation to Q·rot·Qᵀ, add a gauge-identity unit test,
   recompute parent-DB v1 variant grouping and pair diagnostics as a new versioned output, and
   report every changed variant. Keep v1 unchanged.
2. **F2:** run the same 6-condition overfit at fixed longer budgets (for example 2000 and 8000
   updates) for M0–M3. Report teacher-forced approximation against the analytic field and the
   generated skill. This separates capacity/optimization from budget.
3. **G2:** run a noise-free endpoint check (N0 and α → 0 inference) on the overfit subset, plus
   the symmetry of the exact reference endpoints through the same `to_structure`/`deform`
   path. This separates loss of symmetry from residual noise.
4. **E2:** run the toy with matched budgets and capacities across two or three widths and step
   budgets, with v* error localized by t. This tests whether the split error shrinks with
   capacity.
5. **C2:** stratify estimator calibration in Phase E by band and source. Do not retune the
   frozen estimator.
6. **A3:** fix one execution environment (delta) and thread count for Phase E; record the
   pymatgen version.

The proposed Phase E protocol in README §5.1 is otherwise unchanged. Phase E has not started.

## Artifacts

All small artifacts are under `stage1_multimodal_results/multimodal_v1/` with `SHA256SUMS.txt`:
- `PHASE_AD_FINAL_AUDIT.md`
- `audit/` (summary, tables, logs, environments, provenance, determinism, toy, gauge frame)
- `estimators/` (delta reports, histories and logs; superseded PC fold_2 record)
- `smoke/runs/` (run configs, histories, exposures, inference smoke output, logs)

Checkpoints and raw states stay on delta under `~/AI_TOMS/gnn_try/stage1_multimodal/`; their
hashes are in `audit/provenance/SHA256SUMS_server_*.txt` and `audit_summary.json`.
