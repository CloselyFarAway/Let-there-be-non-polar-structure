# Let there be non-polar structure

**Research project | current status: 2026-12-13 — multimodal v1 inputs frozen; Phase A–D validation in progress**

Discover plausible nonpolar reference structures from known polar crystals
using scientifically informed stochastic generation and low-cost
crystallographic evaluation, then screen the Materials Project polar
population and validate promising candidates with first-principles
polarization and switching-barrier calculations.

> **Where we came from, where we are, how we get there, and where we are going.**
> The research question stays fixed. The model, mathematical assumptions and
> evaluation protocol evolve only when evidence warrants a change.

## 1. Where we are going — scientific direction (paper)

The central problem is accurate and diverse nonpolar parent discovery,
not unrestricted crystal generation or nonlinear switching-path prediction.
Species-dependent displacement magnitude provides a proposed physical
prior for noise-based exploration; crystallographic rules provide an
inexpensive external evaluator. The hypothesis is that combining these
insights can improve data efficiency and candidate precision.

A known reference is useful supervision, not necessarily the unique parent
or actual switching intermediate. A new nonpolar structure may be valuable
even if it differs from the reference. Nonpolar is not synonymous with
centrosymmetric; crystallographic screening is not proof of a valid
parent embedding, energetic stability or ferroelectric switching.

Stage 1 learns a conditional flow in aligned crystal deformation space.
Stage 2 will study evaluator-informed adversarial refinement. Neither
nonpolar discovery performance nor the added value of GAN has yet been
established. Retain one-to-many generation; do not force every candidate
onto one known endpoint. Do not fix Stage 2 reconstruction loss or
adversarial weighting in advance. The evaluator is not automatically
a differentiable objective or a discriminator.

[Scientific motivation, hypotheses, paper plan and references](docs/RESEARCH.md)

## 2. Where we came from — research evolution

| Step | Question and evidence | Decision |
| --- | --- | --- |
| Source preparation | Can polar and nonpolar endpoints be identified and aligned without losing historical source roles? Smidt original static paths and Ricci source labels reviewed. | Preserve source IDs, provenance, held reasons and mapping checks. |
| Stage 1 pilot | Can a CrystalFlow/DiffCSP-inspired deformation CFM generate useful parents? Old cumulative cohorts 15/59/156; Ricci 15-input development benchmark. | Old Model B (59 paths, dmax < 0.3 Å) became the reconstruction baseline; no validated nonpolar successes. |
| Stage 1.5 objectives | V1 original CFM; V2 endpoint reconstruction/strain; V3 also direction. Loss-selected and generation-selected epochs differ. | Diagnose generation separately from objective loss; preserve all baselines. |
| Mathematical specification | Adapted architecture is not a proof of the adapted flow. Separate deformation geometry, prior, path, conditional risk and numerical integration. | Verify standalone CFM before integrated CFM–GAN design. |
| Fixed-checkpoint audits | Does solver, cap, or learned-field error explain poor endpoints? A/C/D/E plus latent-bank controls and CPU benchmarks completed; fine case-panel B deferred. | Numerical integration not the main observed bottleneck; investigate fitting and data coverage. |
| Target and time-sampling checks | Does the implemented path tangent integrate to the endpoint? Does stratified time sampling improve learning? | Target consistency passes; stratification remains optional, not a demonstrated generation improvement. |
| Noise and evaluation diagnostics | Is species-scale noise calibrated across distortion ranges? Does a single global metric hide failure modes? | Separate scale calibration, reconstruction, longitudinal/transverse error, diversity and crystallographic success. |
| Grouped 3-fold | Can specialists and a unified model be compared on the same outer evaluation population? | Freeze disjoint A/B/C plus D; historical test excluded; fixed-budget final fitting. |

For exact historical pilot tables, generation guardrails, error-transport
derivations and the original A–E plan, see the
[2026-12-09 README snapshot](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/blob/7e39d788a62e9d079879de7942393935bd10a240/README.md) and
[append-only experiment log](docs/EXPERIMENT_LOG.md).
The names of the old cumulative training cohorts, new disjoint cohorts
and A–E diagnostic arms are distinct; do not mix their counts.

## 3. Where we are — evidence and remaining uncertainty

### 3.1 Pilot and fixed-checkpoint population audit

The old Smidt split contains 200 verified smooth static paths (2,000
correlated frames), 156/22/22 train/validation/test paths. The original
Ricci development benchmark uses 15 of 172 aligned ready endpoint pairs
from 179 role-resolved records. The 447 curated Ricci rows are not 447
verified training paths.

On Ricci's 15 inputs with 20 candidates per input, generation-aware
V1/V2/V3 checkpoints selected at epochs 70/65/100 produced mean
direction cosines 0.21454/0.33346/0.32104 and mean RMSD
0.34092/0.32438/0.32668 Å. All three had zero reported nonpolar successes
at symprec 0.01 Å (300 candidates each). Mutual candidate consistency
does not establish correct deformation, branching or parent diversity.

[Independent audit report (2026-12-11)](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/blob/5092f801a093b3e80d97d9266e80180a7a03dc05/audit_stage1_verified/RESEARCH_AUDIT_VERIFIED.md) records 99 runs:
90 campaign runs with 22,020 draws plus 9 benchmark runs with 58 draws.
The raw data and server/local hashes were independently checked by the
audit author; this README summarizes that report, rather than rerunning
the raw audit. The A–E labels here refer to diagnostic arms, not model cohorts.

- Euler64 versus the converged Heun256 comparison gave a median numerical
  RMSD / structural RMSD of 0.195%; the maximum was 5.8% in the tested draws.
- The base projected rollouts in A/D/E/seed43 had no cap hits. Projection
  still matters for the interpretation of restarted error attribution.
- Generation-selected V1/V2/V3 validation RMSD was
  0.25908/0.25954/0.26036 Å; training RMSD was
  0.05875/0.05049/0.04665 Å. On a common reference-RMS support,
  mean relative RMSD remained worse on validation than on train.
- Teacher-forced conditional velocity cosine is not generated endpoint
  direction cosine. Neither low objective loss, contraction nor a high
  direction score alone establishes successful endpoint reconstruction.
- The fine chemistry/structure panel B, general off-path causal controls
  and terminal sensitivity studies are deferred, not proven unnecessary.

These findings support learned-field and statistical/generalization
limitations as candidates, not a unique causal decomposition. Even
in-sample generation is not perfect. They do not establish that
increasing network capacity, adding a loss or using GAN will fix the errors.

### 3.2 Trajectory specification and time sampling

The prescribed paths are static geometric interpolations, not dynamical
trajectories or MEPs. In a fixed chart, write the conditional state as

~~~math
Z_t=(q_U(t)+(1-t)\xi,\ q_E(t)),\qquad
u_t=(\dot q_U(t)-\xi,\ \dot q_E(t)).
~~~

For a fixed noise draw, piecewise-affine archive paths have constant
tangent on each interval. Midpoint integration reconstructs every knot
and endpoint in exact arithmetic. The float64 audit passed 200/200 paths
at tolerance 1e-9, with maximum coordinate derivative residual
2.6e-15 Å per unit flow-time and integrated endpoint residual 1.6e-16 Å.
The trajectory-update report records 57 passing unit tests, including
a short default-mode regression against the previous implementation.
This verifies target implementation, not neural field fidelity.

Uniform-1 is the unchanged default. Uniform-9 and Stratified-9 estimate
the same time integral at fixed parameters/prior, average nine local
gradients before one optimizer update, and have equal evaluation budgets.
Stratification can reduce estimator variance; better trained generation
is a separate empirical question.

All 15 sampling fits completed. The following are 64-step validation
generation results from each run's selected checkpoint, not test generation:

| Sampling | Training seeds | Direction cosine | Mean RMSD (Å) | Best-of-10 RMSD (Å) |
| --- | ---: | ---: | ---: | ---: |
| Uniform-1 | 1 | 0.27619 | 0.26106 | 0.25208 |
| Uniform-9 | 7 | 0.29963 | 0.26023 | 0.25032 |
| Stratified-9 | 7 | 0.29918 | 0.25923 | 0.25015 |

Paired Stratified-9 minus Uniform-9 mean RMSD was about -0.00100 Å
(95% paired t interval [-0.00289, 0.00090] Å across seven training seeds).
Direction difference was -0.00045 (interval [-0.01366, 0.01277]).
These are conditional on the same small validation set; no equivalence
claim or material-population uncertainty estimate follows.
The Uniform-1 rerun selected epoch 90 rather than historical V1-GS epoch
70; short regression equivalence does not imply full-run reproduction.
Use Uniform-1 for the next controlled dataset comparison. Do not adopt
biased time sampling or new loss terms merely because they are available.

Sources: [trajectory specification](docs/STAGE1_TRAJECTORY_SPECIFICATION.md),
[200-path audit](trajectory_audit_results/README.md),
[15-run histories and checkpoint records](trajectory_update_results/README.md).

### 3.3 Noise specification — exploration is a hypothesis, not a guarantee

CSPNet consumes atomic number embeddings, periodic geometry and lattice
metric; it does not explicitly consume ionic radii. The magnitude head
predicts species-conditioned displacement RMS from the polar structure.
Cartesian component noise is

~~~math
\sigma_i=\alpha(\widehat r_i+\epsilon),\qquad
\mathbb E[r_{\mathrm{noise}}^2]=
\frac{3}{N}\left(1-\frac1N\right)\sum_i\sigma_i^2.
~~~

The second equation holds after removing mean translation from independent
Cartesian Gaussian draws before any cap projection. Distinguish component
standard deviation, square root of expected squared RMS, realized RMS,
and the post-projection initial state. Reference displacement and its
ratio to noise are research diagnostics, not inference inputs.

A completed noise study was supplied as the researcher archive
`noise_study_2026-12-12.zip`: six frozen V1-GS/U9/S9 checkpoints,
178 development paths, 43,788 rollouts (one N0 and ten draws in each of
N1–N4 per path/checkpoint). The [implementation](models/stage1/noise_study.py)
and [tests](tests/test_noise_study.py) are now in the research branch.
The source archive, analysis tables and execution provenance have not
yet been published together in the repository. The following are prior
conversation-analysis results, provisional until reproducible publication;
the archive was not reopened for this documentation revision.

| Population | Head RMS / reference | Expected noise RMS / reference |
| --- | ---: | ---: |
| Seen low (15) | 1.68 | 0.84 |
| Seen medium (44) | 1.04 | 0.48 |
| Excluded high (97) | 0.26 | 0.12 |
| Validation low (2) | 3.72 | 1.83 |
| Validation medium (8) | 1.05 | 0.47 |
| Validation high (12) | 0.33 | 0.15 |

Reported endpoint diagnostics: transverse squared error dominates
the low-distortion population; longitudinal squared error dominates
the excluded high-distortion population. The latter remains large even
at zero noise. Reducing inference noise improves mean reconstruction
on the tested fixed checkpoints, but N2 (0.25) had better validation
best-of-10 RMSD than N0 (one deterministic candidate). These do not
prove the optimal training prior, nor that greater candidate distance
means more valid nonpolar parents. The low validation sample has only
two paths.

N0/N1/N2/N3: alpha 0/0.125/0.25/0.5, floor 0.01 Å; N4: alpha 0.25,
floor 0. Coordinate cap floor remains fixed at the checkpoint's
training floor in the implementation. Final noise selection depends on
crystallographic validation. Keep training alpha 0.25 and floor 0.01 Å
for the next data comparison; evaluate N0/N1/N2 at frozen endpoints.

### 3.4 Evaluation specification — recovery versus discovery

For reference displacement d and predicted displacement d_hat in the
same aligned polar-cell Cartesian chart, define a = ||d_hat||/||d||,
p = <d_hat,d>/||d||², q = ||d_hat-pd||/||d|| and
R = ||d_hat-d||/||d||, when reference norm is nonzero.

~~~math
R^2=(p-1)^2+q^2=1+a^2-2p.
~~~

This exact endpoint identity is a diagnostic, distinct from the
instantaneous velocity-error decomposition below. The previous noise
archive analysis reports scalar identity residuals at rounding level;
independent vector-level verification requires the generated states.

Adopt the following candidate evaluation statistic for the final audit,
not as a new loss or automatic nonpolar criterion:

~~~math
S_b=1-\frac{\sum_{m\in b}\mathbb E_k[e_{mk}^2]}
{\sum_{m\in b}r_m^2}.
~~~

Here e is coordinate RMSD and r is reference displacement RMS.
Ratio-of-sums skill is 1 for exact reconstruction and 0 for identity;
negative values are worse than identity. Its denominator must be
positive. It gives larger reference-displacement paths greater effective
weight within a band; it does not equal the average of per-draw skills.
Report band-level skill alongside absolute RMSD, direction, projection,
transverse/longitudinal error, strain, path/group macro summaries and
candidate coverage. Distortion-balanced aggregation defines a different
evaluation population; no universal equal-weight score is established.

The decisive external metrics are geometry-valid nonpolar success,
space-group recovery, structure matching, and distinct valid candidates.
A high reconstruction skill can remain polar; a low skill can correspond
to a reference-distinct nonpolar candidate. Verify the relationship
empirically and preserve failures in attempted-candidate denominators.
Symmetry tolerance and structural matching settings must be explicit.

### 3.5 Final campaign — completed, negative result and research reset

[Compact results](stage1_final_validation_results/) are pinned to publication
commit [2d2bb01](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/tree/2d2bb01cdf904783f8d3706c72684e0155cf219d/stage1_final_validation_results).
Execution source commit c662ad6c2731901f955b462a293b0bfd59212438 and
analysis source commit 40177fcc82f633b65cc21585f4fd7724142889ff are distinct.
The recorded integrity report passed: 43,788 Job A draws, 29,904 Job B
draws, 73,692 finite draws, 30 generation runs, 12 training runs and
9,612 path-condition records. Recorded scheduler exits were 42/42 zero;
analysis-specific tests 6/6, all tests 82/82 and analysis output checksum
208/208 OK. The initial manifest hash mismatch was resolved using the
original CRLF manifest recorded in the frozen split, not relaxed checks.
These are published server verification records, not a fresh independent
binary/checksum or crystallographic rerun for this README.

At the prespecified symprec 0.01 Å, Job A produced 2 valid nonpolar draws
out of 43,788 (both seen-path N1, epochs 70 and 85; reference-distinct,
not established physical parents). Job B produced zero in 14,952 held-out
and zero in 14,952 in-sample draws. Full reference recovery was zero
across both jobs at this tolerance. Larger tolerances are sensitivity
analyses, not replacements for the primary criterion.

Job A, pooled across six checkpoints and 178 paths (descriptive, not
independent training replicates):

| Condition | Mean RMSD (Å) | Best-of-K RMSD (Å) | Mean cosine | Valid nonpolar at 0.01 Å |
| --- | ---: | ---: | ---: | ---: |
| N0 | 0.2720 | 0.2720 | 0.3512 | 0/1068 |
| N1 | 0.2739 | 0.2688 | 0.3329 | 2/10680 |
| N2 | 0.2790 | 0.2691 | 0.2947 | 0/10680 |
| N3 | 0.2958 | 0.2769 | 0.2100 | 0/10680 |
| N4 | 0.2778 | 0.2688 | 0.3036 | 0/10680 |

N0 has K=1, stochastic conditions K=10. Reducing frozen-checkpoint
inference noise improves average reconstruction but does not establish
the optimal training prior or meaningful parent diversity.

Job B, pooled held-out N0 ratio-of-sums coordinate skill:

| Model | Low | Medium | High | All |
| --- | ---: | ---: | ---: | ---: |
| A | -3.483 | -0.224 | -0.005 | -0.015 |
| B | -2.341 | -0.367 | -0.005 | -0.018 |
| C | -39.514 | -4.858 | -0.096 | -0.273 |
| D | -10.505 | -1.909 | +0.003 | -0.061 |

All four models fail to exceed the zero-displacement coordinate baseline
on the pooled held-out population at N0, N1 and N2. A and B improve
on D in their own low/medium bands in paired RMSD comparisons; C is
worse than D on high distortion. Relative advantage is not absolute
parent-directed competence. Equal epochs entail unequal optimizer
updates; one training seed and overlapping folds limit causal claims.
In-sample N0 skill ranges A 0.810–0.874, B 0.818–0.856,
C 0.257–0.383, D 0.263–0.311, showing a generalization gap and
additional difficulty fitting high-distortion paths.

The result does not prove that data scarcity is the sole cause, that
CFM is inherently unsuitable, or that GAN will repair the failure.
Endpoint scores do not establish where along the generated trajectory
parent-directed information is lost. The earlier numerical controls
apply only to their audited cases. The archive path is geometric
supervision, not a physical switching trajectory.

Sources: [integrity report](stage1_final_validation_results/INTEGRITY_REPORT.json),
[summary](stage1_final_validation_results/summary.csv),
[paired comparisons](stage1_final_validation_results/paired_comparisons.csv),
[training matrix](stage1_final_validation_results/training_matrix.csv),
[provenance](stage1_final_validation_results/provenance/).

### 3.6 Direction extension — controlled data, training noise and path comparison

Completed 2026-12-13. [Training records](stage1_extension_results/direction_campaign/training/)
and [held-out results](stage1_extension_results/direction_campaign/evaluation/)
are published at commits a118f130 and
[9df8aee](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/tree/9df8aee89751be7b8149390953b0827ced0ca423/stage1_extension_results/direction_campaign/evaluation).
Execution training source 42693861; generation analysis source e27fa332.
Offline Ricci verification accepted 164 relaxed reference pairs from 179
role-resolved records; 171 unrelaxed candidates are separate, not training
references or proven distinct modes. The [verification and membership records](stage1_extension_results/)
show identical 164-member expansion sets across the three folds, no
composition/alias overlap with Smidt, and zero same-composition structure
pairs requiring matcher comparison. ISODISTORT mode analysis is deferred.

Six arms, three grouped folds, seeds 42/43/44, V1 Uniform-1, fixed
11,800/11,900/11,900 optimizer updates, last.pt only. Training-only Ricci
expansion gives 282/283/283 paths versus 118/119/119; approximately 42
exposures per path versus 100. Equal updates do not imply equal convergence.
The frozen generation protocol used seed 42, Euler64, cap 5, strain limit
0.30, noise floor 0.01 Å, N0 for all arms and N1/N2 only for noise-trained
arms. No historical-test or in-sample generation. All 54 fits and 35,244
draws (3,204 N0; 32,040 N1/N2) completed; all reported integrity checks
passed. C2 seed 42 reproduced old Model D tensors, histories, initial
noise, endpoints and 64-step histories exactly across 3,738 draws.
The server recomputed vector metrics and verified common Gaussian draws;
this documentation summarizes published records, not a new server rerun.

N0 held-out results (178 paths, 125 groups, three seeds):

| Arm | Data | Path | Training alpha | Mean cosine | RMSD (Å) | RoS skill | Magnitude oracle RoS |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| I1 | Smidt | linear | 0 | 0.133 | 0.386 | -0.449 | 0.058 |
| I2 | Smidt + Ricci | linear | 0 | 0.139 | 0.354 | -0.258 | 0.056 |
| I3 | Smidt | linear | 0.25 | 0.223 | 0.319 | -0.105 | 0.106 |
| I4 | Smidt + Ricci | linear | 0.25 | 0.260 | 0.299 | -0.023 | 0.102 |
| C1 | Smidt | archive | 0 | 0.119 | 0.372 | -0.368 | 0.049 |
| C2 | Smidt | archive | 0.25 | 0.219 | 0.317 | -0.091 | 0.104 |

Paired direction effects (95% group bootstrap intervals conditional on
fitted models): training noise +0.089 [0.052, 0.123] in Smidt and +0.121
[0.080, 0.159] with Ricci; expansion +0.006 [-0.024, 0.039] without noise
and +0.037 [0.001, 0.080] with noise. Interaction +0.032 [-0.007, 0.070]
is inconclusive. Archive versus linear has no clear direction advantage.
I4 has the highest mean cosine for each seed, but negative pooled skill
for every seed. Noise training helps in this controlled setup; neither
a regularization mechanism nor superiority of species-specific covariance
over matched-power uniform noise is established.

I4 N0 low/medium/high distortion magnitude ratios are 4.656/1.387/0.471,
with skills -9.952/-0.602/+0.006. The aggregate ratio 1.14 hides
systematic over- and under-deformation. Its mean strain error 0.0742
exceeds I3's 0.0684. Given fixed predicted direction and nonnegative
scalar rescaling, maximum per-draw skill is max(0, cosine)^2 (zero for
stationary predictions); reference-RMS-squared weighted oracle skill is
0.1023 for I4 overall, 0.298/0.362/0.095 by band. This reference-aware
upper bound is not deployable; direction-changing refinement is needed.

For I4, inference N0/N1/N2 (alpha 0/0.125/0.25, K=1/10/10) gives
cosine 0.260/0.214/0.150, mean RMSD 0.299/0.329/0.405 Å, and best-of-K
skill -0.023/-0.006/-0.279. Coordinate bias squared is
0.14197/0.14257/0.14818 Å²; dispersion squared 0/0.01641/0.07355 Å².
Higher inference noise increases dispersion without removing bias.
All 35,244 draws have zero valid nonpolar and full recovery at the
primary symprec 0.01 Å; looser tolerance results are sensitivity only.
No distinct valid parent discovery has been demonstrated. Ricci is
training-only, and the new in-sample gap is not measured. Three seeds
and overlapping folds limit inference; draws are not independent materials.

Decision: close iterative single-reference tuning at this baseline,
retain training-time noise as an empirically supported intervention,
and investigate explicitly multi-reference terminal distributions.
No model is selected for deployment; no claim of successful discovery.

## 4. How we get there — final Stage 1 campaign (historical protocol)

**Status: Job A/B completed and compact results published; see section 3.5.
The following records the frozen experimental protocol, not a new run request.** No new architecture, loss, noise schedule,
time weighting or Ricci fitting is authorized by this documentation.

### Job A: crystallographic audit of the noise study

Use the same six checkpoints, 178 paths, N0–N4, seeds and Euler64
rollouts; reuse saved structures or reproduce the same endpoints.
Primary symprec 0.01 Å; sensitivity at 0.001/0.05/0.1 Å. Report point
group/nonpolar classification separately from centrosymmetry,
space-group recovery and full structure recovery. Apply minimum
periodic distance 0.5 Å as a geometry safeguard, not chemical stability.
Record all StructureMatcher settings, including scale=False sensitivity.
Compare ratio-of-sums skill and draw-level reconstruction against
crystallographic outcomes and unique valid candidates. Do not claim
correlation if there is no success-class variation.

### Job B: grouped 3-fold fitting

The old test set is heavily skewed towards high distortion (15/22 paths;
old validation 12/22). It remains a historical stress set, not a pristine
independent test, and is excluded from this campaign. The old training
and validation sets form 178 development paths in 125 composition/known
alias groups. Their frozen split is balanced by group path-count vectors
rather than the minimum displacement of a group.

| Held-out fold | Low | Medium | High | Paths | Groups | A train | B train | C train | D train |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | 18 | 36 | 60 | 42 | 11 | 34 | 73 | 118 |
| 2 | 5 | 17 | 37 | 59 | 41 | 12 | 35 | 72 | 119 |
| 3 | 6 | 17 | 36 | 59 | 42 | 11 | 35 | 73 | 119 |

New cohorts A (dmax < 0.1 Å), B (0.1 <= dmax < 0.3 Å), C
(dmax >= 0.3 Å) are disjoint; D is their union. These reference-defined
cohorts are experimental comparisons, not an inference routing rule.
Exact path membership, deterministic reproduction script and verification
are frozen in [grouped_3fold](trajectory_audit_results/grouped_3fold/README.md)
(commit 7e39d788). No group, composition or polar-ID overlap was found
between the folds or the historical test under the audited grouping.
This does not prove independence of all structural prototypes.

Run 12 fits, V1, Uniform-1, seed 42, 100 epochs, existing architecture,
AdamW and learning rate 0.001. Use last.pt only, with opt-in fixed-budget
training that never evaluates the outer fold during training, selects
checkpoints on it or automatically evaluates the historical test.
The membership manifest is not a legacy --split file; the trainer needs
the minimal cohort-bound and fixed-budget changes plus regression tests.
Compare all four models on the same outer fold and all three distortion
bands at N0/N1/N2. Report update counts: equal epochs are not equal
optimizer updates when cohort sizes differ. The comparison tests practical
specialization versus unified learning, not a fully controlled causal
effect of data volume. Single-seed folds share training data; pooled
OOF paths and group-cluster summaries do not quantify training-seed
uncertainty.

### Stage 2 handoff: save leakage-controlled generation

For each outer fold k, preserve CFM_k training-path generation and
held-out generation separately, with checkpoint and source membership
provenance, initial noise, U/E endpoint, final structure and time history.
Keep large records and weights on the server; publish compact summaries
and hashes. GAN_k may train only on CFM_k outputs for actual training
paths and their references. It must not use other-fold OOF outputs from
CFMs trained on fold k or fold k labels for tuning.

This prevents the stated cross-fold leakage but leaves in-sample versus
out-of-sample CFM input shift. Nested cross-fitting is a later option,
not part of this campaign. Reference states are targets/diagnostics,
never inference features.

## 5. Where next — conditional multimodal generation, then refinement

The final campaign and controlled direction extension have been reviewed.
Pause single-reference CFM hyperparameter sweeps and do not select a final model.
The proposed next experiment changes terminal supervision, not the existing
checkpoints or V1 objective. The scientific
question is unchanged: discover plausible nonpolar parents from polar
structures. Reassess the information delivered by each stage before
adding architectural complexity.

The intended division of labor remains a hypothesis: species-scaled
noise explores candidate deformations; CFM learns parent-directed
geometric transport; Stage 2 refines candidate geometry toward
crystallographic consistency; an external evaluator determines actual
space group and tests candidate parent relations. An assigned label
alone cannot make a geometry satisfy that space group. Nonpolar
classification is not sufficient evidence for a valid parent.

**Historical decision gate (direction extension completed; remaining diagnostics open):** determine whether
the existing CFM provides transferable information beyond polar-only
conditioning, using saved states and diagnostic reference paths. Separate
teacher-forced velocity, generated displacement direction and magnitude,
strain, and symmetry residuals. Compare early/middle/late windows only
where data support them; reference directions are diagnostics, never
inference features. Check conditional ambiguity (one known reference
does not establish uniqueness), training coverage, representation and
symmetry-mode information. Do not infer a causal failure mechanism
from endpoint averages alone.

For a residual refinement proposal, write the coordinate prediction as
d_hat = a n (a >= 0, unit n when a > 0) and allow learned corrections to
both a and n, or equivalently a general Cartesian residual delta d.
If c is the cosine to the reference and rho the amplitude ratio, the
single-draw relative squared error is 1 + rho^2 - 2 rho c.
Magnitude-only correction cannot repair a wrong direction; for c <= 0
the best nonnegative scalar along the fixed direction is zero. A
reference-free generator must learn corrections from inference-available
conditioning, not use the unknown reference direction. A symmetry-aware
projection is a possible explicit constraint when candidate space group,
setting and site mapping are available; it is not equivalent to GAN or
to a space-group classifier.

Before attributing benefit to adversarial training, compare a polar-only
supervised predictor, frozen CFM, polar-conditioned supervised residual
refiner, and the same refiner with an adversarial term, on identical
leakage-controlled held-out groups and candidate budgets. Assess both
coordinate skill and actual nonpolar/parent validity; retain diversity.
If CFM conditioning does not improve over polar-only conditioning,
reconsider its role rather than assuming a GAN will recover missing
information. No new training or architecture is approved by this note.

**Historical multimodal design gate (initial proposal; implementation status in section 5.1):** For each
polar condition c, construct a deduplicated, verified set of parent states
X_ref,nu in one aligned gauge. Sample c uniformly, then a parent with declared
weights, then a polar-only noise draw. The terminal law is a finite mixture
of point masses, not an inferred thermodynamic population. Use a common
endpoint-linear path and compare single versus multiple references on the
same grouped polar population and update/candidate budgets. Relaxed and
unrelaxed versions of one parent are not automatically separate modes;
BCS-generated candidates require independent parent embedding verification
and are not DFT ground truth. Keep BCS and direct polar-to-endpoint
regression as controls. A deterministic zero-noise start cannot yield
multiple endpoints under one deterministic flow; use nonzero source noise
or an inference-available sampled latent. Do not pass reference identity
or target-derived magnitude into deployed generation. Verify synthetic
two-mode recovery before fitting real materials. Evaluate per-parent
coverage, unique valid parent count, precision against verified reference
sets (incomplete labels), nonpolar geometry and parent embedding at fixed
candidate budgets. If unconditioned mixture transport fails, a separately
ablated learned discrete mode-conditioned flow is a possible extension,
not a demonstrated solution. Stage 2 is deferred until this gate.

Two connected longer-term research tracks remain:

**Stage 2:** design the conditional residual generator and structural
discriminator; compare polar-only, CFM endpoint, and (if useful) CFM
history conditioning. Distinguish supervised residual correction from
adversarial benefit. A candidate interface is (U,E) -> (U+delta U,
E+delta E), not an adopted architecture or proof of symmetry. Do not
assume that every transverse correction restores symmetry or every
longitudinal correction improves parent validity. Final loss and
evaluation-feedback mechanism remain open.

**Data expansion:** Ricci's verified source roles are polar structure,
relaxed nonpolar structure and unrelaxed nonpolar structure; the third
component is not an opposite-polar domain. 164 aligned polar-to-relaxed nonpolar pairs have passed the offline
verification and were used in the direction extension (section 3.6).
Further expansion requires source-role, mapping, overlap, symmetry and
strain review. Retrieve original interpolation records if available; otherwise
build explicit geometric paths from aligned endpoints. ISODISTORT mode
decomposition can support symmetry-aware alignment and domain analysis;
uniform scaling of fixed mode amplitudes is an endpoint-linear path,
not a newly established physical trajectory. Do not silently merge
unrelaxed and relaxed parents or count interpolated frames as independent
materials. A symmetry-generated opposite-domain test is a separate
optional consistency benchmark, not independent material generalization.

Compare Smidt-only CFM, expanded-data CFM, CFM + GAN and expanded-data
CFM + GAN on matched held-out populations and candidate budgets. Preserve
conventional BCS/PSEUDO baselines. After independent external evaluation
and prospective screening, use DFT relaxation, Berry-phase polarization
and appropriate barrier calculations for promising candidates. Zhang &
Zhu remains intended external evaluation; verify overlap and avoid tuning
on it. No claim of a working nonpolar discovery system is made yet.


### 5.1 Multimodal v1 — frozen inputs, initial implementation and validation (2026-12-13)

The historical design gate above has advanced to an implemented controlled
experiment. The original single-reference results and parent database are
unchanged. See [Parent Database v1](stage1_multimodal_results/parent_database/README.md)
(publication commit db807af), Phase A–D implementation commit ba46ad3,
and [frozen multimodal inputs and validation](stage1_multimodal_results/multimodal_v1/)
(publication commit 8e109a6). These are repository records, not a fresh
independent run of the verifier or trainer.

| Population | Polar conditions | Parent families | Multifamily conditions |
| --- | ---: | ---: | ---: |
| Parent database, verified parent available | 596 | 701 | 86 |
| Model eligible before leakage exclusions | 589 | 691 | 84 |
| Frozen development population | 571 | 672 | 83 |
| Outer fold 1 | 189 | 224 | 27 |
| Outer fold 2 | 192 | 224 | 28 |
| Outer fold 3 | 190 | 224 | 28 |

The eligibility manifest records 880 verified parent records, 866 eligible
records and 853 eligible geometry variants before leakage exclusions.
Geometry and model strain-cap safeguards exclude 14 verified records
(reported breakdown: 5 geometry-invalid, 9 strain-cap). Historical test
group exclusion reduces the eligible population by 18 conditions and 19
families. Reduced composition, material ID and known alias overlap
between folds is reported as zero; historical Smidt assignments are
preserved and Zhang & Zhu is not read. These counts refer to conditions,
not independent materials. Source labels remain separate: BCS and
unrelaxed candidates are crystallographic supervision, not DFT ground
truth or measured physical parent probabilities.

For condition c with F_c verified eligible families, use one frozen
representative per family. Prefer Smidt / Ricci relaxed references, then
Ricci unrelaxed, then BCS, with immutable source-record ID tie-breaking.
M0 selects one representative by the same rule, never by model performance
or local family ID. The experimental target is

~~~math
q_{\rm DB}^c=\frac{1}{F_c}\sum_{f=1}^{F_c}\delta_{X_{cf}},
\qquad X=(U,E).
~~~

| Arm | Target supervision | Source | Mode information |
| --- | --- | --- | --- |
| M0 | One fixed reference per condition | Coordinate noise, zero strain noise | None |
| M1 | Uniform family within uniform condition | Coordinate noise, zero strain noise | None |
| M2 | Same as M1 | Coordinate and symmetric strain noise | None |
| M3 | Same as M1 | Coordinate noise, zero strain noise | Oracle descriptor |

All arms retain endpoint-linear paths, V1 velocity regression, shared
CSPNet architecture family and centered-coordinate / symmetric-strain
constraints. Use a common independent frozen fold-specific polar-only
magnitude estimator, alpha=0.25 and the existing 0.01 Å floor convention.
M2 uses orthonormal Sym(3) Gaussian noise with a training-only
condition/family-weighted RMS scale and no strain floor. No extra
direction, reconstruction or adversarial loss, learned gate, partition
coupling or SDE is part of this experiment.

The [descriptor audit](stage1_multimodal_results/multimodal_v1/inputs/mode_descriptor_audit.json)
reports 318 global and two site features, 90 flagged families, one
within-condition descriptor collision (mp-2542, parent SG 194), and
70/75/82 unseen transferable descriptors counted by held-out family
(out of 224 families per fold). The exact descriptor is unseen for every
held-out family; the transferable and transition-level audits are distinct.
These limitations motivate stratified evaluation, not automatic removal
or target-derived feature enrichment. M3 uses oracle parent operations;
it is conditional deformation diagnostics, not deployable discovery.

The [two-mode toy](stage1_multimodal_results/multimodal_v1/validation/toy_benchmark.json)
reports all four analytical 1D/3D tests within four binomial standard
errors of their 50:50 or 70:30 target weight. Learned MLP runs pass the
balanced tests but yield 0.6681 and 0.7391 for the intended 0.7 mode
probability in 1D and 3D respectively (outside four standard errors).
Analytical RK4 integration stops at 1-epsilon; learned Euler integration
uses t=1. These results do not isolate field approximation from solver
error or establish real-material competence.
*Audit update (2026-12-15):* the published learned fields were reproduced
exactly and evaluated on identical samples. The unequal-weight error is a
learned-field approximation error (converged learned 0.6676 / 0.7383 vs
analytical 0.7006 / 0.7011); the solver contributes at most 0.0008 at 200
Euler steps. It is not resolved by uniform family weights.

**Current stop gate:** complete and review Phase A–D, including frozen
magnitude-estimator results, mathematical/software checks, small-subset
overfit and full inference smoke tests. Researcher reports local execution
in progress; actual runtime status and unpublished outputs have not been
independently checked. No production fitting or new architecture is
authorized by this documentation. Full Phase E requires explicit review:
matched grouped folds, seeds 42/43/44, optimizer updates, exposure
accounting, common Gaussian draws and candidate budgets (proposed K=12,
N0 separate; balanced oracle allocation only for M3). Include cached BCS
and matched-information direct endpoint regression. Report both
candidate-to-reference and reference-to-candidate distances, family
coverage, geometry-valid nonpolar and parent embedding recovery,
coordinate/strain skill, reference-distinct verified candidates and
source/single-versus-multifamily strata. Do not claim independent discovery
from reproducing BCS supervision.

**Phase A–D execution status (verified 2026-12-15).** See the
[Phase A–D final audit](stage1_multimodal_results/multimodal_v1/PHASE_AD_FINAL_AUDIT.md)
and its [machine-readable summary](stage1_multimodal_results/multimodal_v1/audit/audit_summary.json).
The paragraph above records the state before this audit.
- **Runs:** the frozen magnitude estimators (one per fold, seed 42, 10000 updates;
  selected updates 2250/2500/2500) and the 400-update M0–M3 smoke flows ran on
  the execution server from commit 8e109a6. The audit ran from commit 96f2180.
- **Reproducibility:** re-execution was bit-identical, and 156/156 unit tests
  pass. The population, leakage, representative, M0 and exposure checks were
  reproduced independently.
- **Small-subset overfit:** after 400 updates no arm reproduces its 6-condition
  training subset. Most of the remaining teacher-forced error is reducible
  approximation error.
- **Crystallography:** no candidate is nonpolar at any symprec from 0.001 to
  0.1 Å, and nearly all are P1.
- **M3:** oracle conditioning is weakly used.
- **Bug found:** a pre-existing strain-frame bug in the gauge utility
  (`parent_verifier.apply_gauge`) invalidates gauge-minimized distances for 102
  conditions. It affects variant deduplication and duplicate diagnostics, not
  training or the frozen population. It must be fixed, with approval, before
  any Phase E metric relies on those distances.
- **Next steps:** these results are smoke-scale and do not rank the arms.
  Phase E remains unapproved.

### 5.2 Literature-grounded multimodal research directions — not yet adopted

The following six studies provide specific mathematical and empirical
precedents. They motivate targeted diagnostics and subsequent ablations;
they are not evidence that a proposed extension works in our crystal
domain. No claim of novelty or exhaustive literature coverage follows.
As of the Phase A–D audit (2026-12-15), none of these directions has been
implemented, run or used in the audit.

| Reference | Research role | Adoption condition |
| --- | --- | --- |
| [Khayatkhoei et al., Disconnected Manifold Learning for GANs (NeurIPS 2018)](https://proceedings.neurips.cc/paper/2018/hash/2b346a0aa375a07f5a90a344a61416c4-Abstract.html) | Discrete-continuous mixture and learned prior | Consider shared mode-conditioned generator/flow after oracle diagnostics; no independent network per transition |
| [Tanielian et al., Learning disconnected manifolds: a no GAN's land (ICML 2020)](https://proceedings.mlr.press/v119/tanielian20a.html) | Precision/coverage trade-off and Jacobian sensitivity | Diagnose before rejection; validate any threshold on training-only validation |
| [Issenhuth et al., Unveiling the Latent Space Geometry of Push-Forward Generative Models (ICML 2023)](https://proceedings.mlr.press/v202/issenhuth23a.html) | Latent partition geometry and separation | Check separation and target geometry before adopting simplex/partition assumptions |
| [Chemseddine et al., Conditional Wasserstein Distances with Applications in Bayesian OT Flow Matching (JMLR 2025)](https://www.jmlr.org/beta/papers/v26/24-0586.html) | Conditional transport, conditional WGAN duality and random vs OT FM | Primary mathematical precedent for a conditional OT ablation and common distribution evaluation |
| [Chen et al., Crystal Structure Prediction Using GAN with Data-Driven Latent Space Fusion Strategy (JCTC 2024)](https://doi.org/10.1021/acs.jctc.4c01096) | Data-informed source distribution | Optional polar-only prior ablation; never use held-out target features |
| [Zhao et al., Physics guided deep learning for generative design of crystal materials with symmetry constraints (npj Comput Mater 2023)](https://doi.org/10.1038/s41524-023-00987-9) | Symmetry-aware GAN and physics-loss ablation | Preserve atom identity/count and composition; do not import atom merging or auxiliary losses by default |

**Topology and diagnostics.** Distinct empirical endpoints have discrete
support, but crystallographic family identity does not establish
disconnected physical parent manifolds or a positive separation between
all admissible structures. Quantify gauge-aware and noise-normalized
separation first. A continuous map from a connected Gaussian source has
connected image; regular invertible ODE flows also preserve dimension
and cannot exactly collapse a non-atomic source onto finitely many points
in finite regular time. Distinguish terminal singular limits, numerical
projections, finite-step approximation and crystallographic acceptance
tolerances. Full-support Gaussian mixtures alone do not create
disconnected support. For fixed checkpoints, compare family coverage
with validity, off-reference structure classification and solver
convergence; estimate terminal-map Jacobian sensitivity by perturbing
standardized source coordinates in a declared dimensionless metric.
High sensitivity alone does not establish invalidity. Do not reject
novel valid candidates merely for differing from incomplete references.

**Conditional OT candidate (provisional M4).** Keep the source, target,
backbone, loss, update budget and evaluation protocol of a selected
unconditioned comparator fixed; change only the training coupling.
If M2 is used as comparator, keep its joint noise unchanged. For a
fixed condition define

~~~math
\gamma_c^{\rm ind}=p_0^c\otimes q_{\rm DB}^c,\qquad
\gamma_c^{\rm OT}\in
\arg\min_{\gamma\in\Pi(p_0^c,q_{\rm DB}^c)}
\int d_c(x_0,x_1)^2\,d\gamma.
~~~

The endpoint-linear tangent remains X_1-X_0 and the V1 regression
objective is unchanged. A within-condition semi-discrete coupling is a
candidate because the targets are finite family representatives.
Preserve both marginals, including family weights; nearest-reference
assignment without mass balancing is not OT with the specified target.
For one-family conditions the coupling is unique, so no coupling benefit
is expected there in isolation. Training-time target geometry is permitted
for constructing couplings, never as held-out inference input.

Use fixed aligned charts for linear interpolation; define and validate
the dimensionless deformation metric, gauge treatment and compatibility
between cost and path before claiming Wasserstein geodesics. A
gauge-minimized quotient cost does not automatically make arbitrary
aligned linear paths geodesics. Condition-specific atom counts do not
require cross-condition transport. On the finite evaluation population,
a candidate common distance is

~~~math
\mathcal W_p(P,Q)^p=
\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}
W_{p,d_c}(P_c,Q_c)^p.
~~~

This is a finite-condition formulation proposal, not a proof of the
paper's general theorem on our variable-dimensional, gauge-dependent
space. Review relevant assumptions, conditional Wasserstein duality,
geodesic/velocity regularity and appendix proofs before implementation.
The family-balanced empirical law is not a Bayesian posterior without
a justified physical prior and likelihood.

The [authors' official code](https://github.com/JChemseddine/Conditional_Wasserstein_Distances/tree/263a276e65390986f004aa28a89830e0410f2674)
implements Section 8. The reviewed random_mixtures.py and cOT_mixtures.py
share an MLP but the latter uses an EMD assignment with joint cost
||z-x||² + beta² ||y-y'||². Finite beta relaxes exact condition equality;
we can avoid this by matching within exact polar conditions. The scripts
learn the negative tangent and subtract it at inference; our sign
convention is the opposite. Their default outer iteration budgets differ
(40000 vs 4000); do not assume the defaults reproduce the paper or copy
them into a controlled comparison. The repository has no visible LICENSE
file; reference and independently implement the method, not copy source.
No external code was run. Extend the existing toy with matched solvers,
seeds, budgets and balanced/unbalanced weights before a real-material
OT ablation. CIFAR reproduction is not required.

**Adversarial track (provisional G1/G2).** Compare a direct polar-conditioned
WGAN with the same empirical target, condition information and candidate
budget as unconditioned CFM before evaluating adversarial refinement.
For fixed c, the critic should be Lipschitz in the declared deformation
metric. The ideal conditional W1 dual objective is

~~~math
\min_\theta\sup_D
\mathbb E_{c,X\sim q_{\rm DB}^c}D(c,X)
-\mathbb E_{c,Z}D(c,G_\theta(c,Z)).
~~~

The Lipschitz constraint and integrability/duality assumptions must be
specified; sampled gradient penalties are approximations, not proofs
of a global Lipschitz bound. Start with adversarial distribution matching,
not independently paired endpoint MSE that can favor conditional means.
A physics-regularized GAN or a supervised CFM residual refiner with an
adversarial term is a distinct experimental arm and objective. Compare
oracle-conditioned GAN separately from oracle-conditioned CFM when useful;
do not compare oracle information to deployable polar-only generation
as if matched. Report model/critic capacity, optimizer updates, training
cost and inference cost. Preserve the historical Stage 2 residual
refinement proposal as a separate, unvalidated research track.

If M3 demonstrates useful mode information and independent generation
fails to cover families, investigate a shared discrete-continuous model,

~~~math
p_\theta(X\mid c)=\sum_m\pi_\psi(m\mid c)p_\theta(X\mid c,m).
~~~

A transferable descriptor, inference-available mode proposal, calibrated
prior and held-out coverage are prerequisites for a deployable learned
gate. Local family IDs are not global labels, and balanced supervision
does not establish thermodynamic mode probabilities.

### 5.3 Decision protocol after the current run

| Observed result (hypothesis, not causal diagnosis) | Next controlled check |
| --- | --- |
| Smoke/overfit failure or unequal-weight toy error | Separate implementation, approximation, convergence and integration error before production fitting |
| M1 low family coverage | Check exposure, separation and mode collapse; use M3 oracle results to assess mode information |
| M1/M2 bridge-like invalid candidates | Gauge-aware separation and Jacobian/latent interpolation diagnostics; do not presume every off-reference candidate is invalid |
| M2 improvement over M1 | Quantify strain noise effect with matched source statistics and evaluation |
| Strong step sensitivity or complex learned paths | Same-field converged solver check, then consider conditional OT ablation |
| M3 weak or ambiguous | Audit descriptor coverage/collisions and field fitting before a learned gate |
| Poor geometry validity across arms | Isolate geometry/symmetry failures; only then consider explicit constraints or a physics-regularized ablation |

**Observed in the Phase A–D audit (2026-12-15; smoke scale, not a ranking):**

| Observation | Proposed controlled check (needs approval) |
| --- | --- |
| Unequal-weight toy error is a learned-field error (solver negligible) | Toy capacity/budget sweep with v* error localized by t |
| Overfit subset not reproduced at 400 updates; error mostly reducible | Same subset at fixed longer budgets (e.g. 2000, 8000) |
| Zero strain noise makes the family decision an early-time event (M0/M1/M3) | Report early-t teacher-forced posterior and error in Phase E |
| 0 nonpolar, nearly all P1 candidates; endpoints keep source noise | N0 / alpha→0 inference and reference-endpoint symmetry through the same reconstruction path |
| M3 oracle descriptor weakly used | Re-check after the longer-budget overfit before any learned gate |
| Gauge utility strain-frame bug (gauge-minimized distances) | Fix with a gauge-identity test; recompute DB variant grouping as a new version |

The immediate priority is the existing experiment, not simultaneous
implementation of every literature idea. Preserve the current code,
data, checkpoints and negative results; record evidence before changing
one mathematical element at a time. Review only the proofs, supporting
information and code relevant to the next adopted method; comprehensive
reproduction of unrelated image/crystal tasks is not required. Subsequent
physical validation must distinguish a high-symmetry parent with an
unstable polar mode from an invalid geometry. Nonpolar symmetry alone
is not evidence of ferroelectric switching or thermodynamic stability.


## 6. Adopted mathematical foundation

For X=(U,E), centered unwrapped fractional displacement and symmetric
relative log-strain in the polar reference cell, adopt

~~~math
\|\delta X\|_g^2=\frac{\|\delta U L_p\|_F^2}{N\ell^2}+\gamma\|\delta E\|_F^2,
\qquad \mathcal A_g[X]=\int_0^1\|\dot X_t\|_g^2dt.
~~~

Keep species-dependent noise covariance separate from the metric cost.
Adopt instantaneous velocity decomposition for nonzero u_t:

~~~math
n_t=u_t/\|u_t\|_g,\quad a_t=\langle v_\theta,n_t\rangle_g,\quad
b_t=v_\theta-a_tn_t,\quad
\|v_\theta-u_t\|_g^2=(a_t-\|u_t\|_g)^2+\|b_t\|_g^2.
~~~

Measure longitudinal error (including sign reversal), transverse error,
signed cosine, speed and coverage over flow time, separately for
teacher-forced and generated trajectories. This is an exact diagnostic,
not a new loss. The metric/action definitions are adopted; ell and gamma
are not calibrated, and no action regularizer is adopted yet. The deeper
velocity error taxonomy and quantitative attribution remain open.
See the specification for prior covariance, exact CFM risk decomposition,
lattice gauge, path error propagation, and verification protocol.

### Error transport and attribution — literature-grounded extension

Adopt the one-sided Lipschitz/logarithmic norm bound rather than relying
only on a nonnegative Lipschitz constant. Single-target coordinate
oracle: mu=dot_sigma/sigma, pair distance scales by sigma(t)/sigma(s).
This explains ideal zero-terminal-noise collapse, not learned-field or
multi-parent contraction. Linear remains baseline; positive terminal
noise is a proposed controlled V1 refit, with explicit accuracy/spread
trade-off. Do not change existing checkpoints.

Use classical variational sensitivity / Alekseev–Gröbner and Lady
Windermere's fan as mathematical foundations. For deterministic step
maps F_j, suffix H_j and noisy archive reference q_j,

~~~math
C_j=H_j(q_j)-H_{j+1}(q_{j+1}),\quad
\widehat X_S-q_S=A_{\rm init}+\sum_j C_j.
~~~

A_init accounts for any mismatch at the actual starting state. Exact
vector telescoping, not additive squared error or a unique causal
partition. Analyze 8 windows first, fixed checkpoints/noise/grid,
record contraction, projection corrections and signed contributions.
Known reference states are for diagnostic evaluation only, never
deployment inputs. Compare same-field numerical reference with
archived material path to distinguish different error sources.

Literature: [Hairer et al. (1993)](https://doi.org/10.1007/978-3-540-78862-1),
[EPFL numerical analysis notes](https://www.epfl.ch/labs/anchp/wp-content/uploads/2018/05/AdvancedNA2015.pdf)
(Fig. 2.1, logarithmic norm), [Yin (2026) preprint](https://arxiv.org/abs/2607.16361)
on signed spatial integration-error transport in generative ODEs.
The generic mathematical identities have precedents; our proposed
application is aligned crystal deformation and error-informed
refinement, not a claim of a novel general theorem. See
[specification sections 5–7 and literature notes](docs/STAGE1_SPECIFICATION.md).
Target-consistency tests and population numerical controls are now recorded below. Learned-field behavior, scientific added value and GAN benefit remain empirical questions.



## 7. Seed database and provenance

| Source | Curated rows | Role |
| --- | ---: | --- |
| Smidt (2020) | 203 | Curated index; full original source and 200 verified smooth paths for current fitting |
| Ricci (2024) | 447 | Curated index; 164 verified relaxed training pairs; 171 separate unrelaxed candidates |
| Zhang & Zhu (2025) | 164 | Intended independent external evaluation, not fitting/tolerance tuning |
| Total | 814 | Curated workbook rows, not independent training samples |

Use `ferroelectric_814_scatter_O.xlsx` as the curated index. Preserve
original IDs, source roles, mapping decisions and exact calculation
provenance. Formula and space group alone do not validate historical
ID replacements. See [DATA_POLICY.md](docs/DATA_POLICY.md).

## 8. Research record and technical documentation

| Document | Purpose |
| --- | --- |
| [RESEARCH.md](docs/RESEARCH.md) | Scientific rationale, hypotheses, paper plan and references |
| [EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) | Append-only chronological experiment and decision ledger |
| [DATA_POLICY.md](docs/DATA_POLICY.md) / [SOURCE_OVERLAP.md](docs/SOURCE_OVERLAP.md) | Data provenance, roles and leakage |
| [SMIDT_TRAJECTORIES.md](docs/SMIDT_TRAJECTORIES.md) / [STAGE1_PILOT.md](docs/STAGE1_PILOT.md) | Original-path preparation and pilot |
| [STAGE1_FLOW.md](docs/STAGE1_FLOW.md) / [STAGE1_DIRECTION.md](docs/STAGE1_DIRECTION.md) | CFM model and historical objectives/selection |
| [STAGE1_SPECIFICATION.md](docs/STAGE1_SPECIFICATION.md) | Mathematical baseline and assumptions |
| [STAGE1_FAILURE_ANALYSIS.md](docs/STAGE1_FAILURE_ANALYSIS.md) / [STAGE1_AUDIT.md](docs/STAGE1_AUDIT.md) / [STAGE1_SERVER_CAMPAIGN.md](docs/STAGE1_SERVER_CAMPAIGN.md) | Historical A–E audit designs and execution |
| [Independent audit report](https://github.com/CloselyFarAway/Let-there-be-non-polar-structure/blob/5092f801a093b3e80d97d9266e80180a7a03dc05/audit_stage1_verified/RESEARCH_AUDIT_VERIFIED.md) | Verified audit results on separate audit branch |
| [STAGE1_TRAJECTORY_SPECIFICATION.md](docs/STAGE1_TRAJECTORY_SPECIFICATION.md) | Target consistency and optional time sampling |
| [trajectory_audit_results](trajectory_audit_results/README.md) / [trajectory_update_results](trajectory_update_results/README.md) | Completed target audit and sampling fits |
| [grouped_3fold](trajectory_audit_results/grouped_3fold/README.md) | Frozen current comparison membership |
| [noise_study.py](models/stage1/noise_study.py) | Noise calibration and frozen-checkpoint intervention |
| [Final campaign analysis](docs/STAGE1_FINAL_CAMPAIGN_ANALYSIS.md) / [published results](stage1_final_validation_results/) | Completed campaign protocol, metrics and provenance |
| [Direction extension](stage1_extension_results/direction_campaign/evaluation/README.md) | 54 fits, 35,244 held-out draws; training-noise, expansion and path controls |
| [BCS.md](docs/BCS.md) | Conventional pseudosymmetry baseline |
| [STAGE1_TRAINING.md](docs/STAGE1_TRAINING.md) / [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Legacy endpoint baseline and shared backbone |
| [PROVENANCE.md](docs/PROVENANCE.md) / [DATASET.md](docs/DATASET.md) | Literature/code attribution and source acquisition |

Raw inputs: `data/raw/`; local source archive cache: `data/source_archives/`;
derived paths and audits: `data/generated/`; checkpoints and metrics:
`outputs/`. Never commit keys or large raw archives. Pin code/data hashes.
Historical documents describe their date's decisions, not automatically
the current execution plan. README sections 3–5 supersede the old active
roadmap; preserve earlier results and negative findings in the ledger.
