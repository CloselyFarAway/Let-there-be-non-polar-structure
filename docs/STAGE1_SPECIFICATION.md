# Stage 1 / 1.5 — mathematical specification of conditional crystal deformation flow

**2026-12-09 | current pre-Stage 2 design authority | verification pending**

The standalone CFM must be specified and tested before introducing trajectory
branching, candidate convergence or GAN. Preserve all pilot checkpoints,
objectives, splits and outputs. This document distinguishes implemented
behavior, adopted definitions, conditional derivations and proposed tests.
No new training or model implementation is performed by this documentation
update. No claim of full equivariance, globally optimal transport, physical
switching trajectories or successful nonpolar discovery is established.

## 1. Research problem

Given polar crystal c=(Z,F_p,L_p), learn a stochastic transformation
T_theta(c,xi) into plausible nonpolar references, keeping species and site
correspondence fixed in a common cell. The target conditional distribution
is only partially observed through archived parent pairs; an unmatched
reference is not necessarily an invalid alternative parent. The task is
not unrestricted CSP. Flow time t in [0,1] is not physical time.

CFM is the mathematical starting point; use the existing CrystalFlow/
DiffCSP-inspired graph backbone while checking that the adapted network
satisfies the transformation laws of this task. Species-dependent noise
is a research hypothesis for efficient exploration. Geometry and
crystallographic symmetry are cheap evaluators, not proof of physical
stability or switching. No explicit space-group projection/loss in Stage 1.
Symmetry equivariance of a model and nonpolar output symmetry are distinct.

Sources: [CrystalFlow](https://doi.org/10.1038/s41467-025-64364-4) Fig. 1;
[DiffCSP](https://arxiv.org/abs/2309.04475);
[Flow Matching](https://arxiv.org/abs/2210.02747);
[Smidt](https://doi.org/10.1038/s41597-020-0407-9) Methods (p. 6);
[Ricci](https://doi.org/10.1038/s41524-023-01193-3).
Smidt's eight intermediate configurations are DFT-evaluated static linear
interpolations between relaxed endpoints, not MD/NEB or physical MEPs.
The equations below are project adaptations, not claims from those papers.

## 2. State and gauge — existing chart

Row vectors: R=F L. For aligned input cell L_p and N sites, P=I-11^T/N.
U=P(F-F_p) is a centered, consistently unwrapped fractional offset.
X=(U,E), E a symmetric relative log-strain. F=F_p+U, wrap only for
periodic export. Internal Cartesian displacement D=U L_p excludes
homogeneous strain; actual Cartesian positions use L(E).
Fix atom correspondence, PBC lifts, cell gauge and handedness.

For G_p=L_p L_p^T=C C^T (lower Cholesky) and Q=C^(-1)L_p:

~~~math
L(E)=C\exp(E)Q,\quad G(E)=C\exp(2E)C^T,\quad
E_*=\tfrac12\log(C^{-1}G_*C^{-T}).
~~~

This reproduces target Gram matrix, not arbitrary target orientation.
For positive det L_p, det L(E)=det L_p exp(tr E)>0 in exact arithmetic.
For right-handed unimodular cell change B, L'_p=B L_p, U'=U B^(-1),
C'=chol(B G_p B^T), O=C'^(-1) B C is orthogonal and E'=O E O^T.
Metric below is invariant under this consistent chart change since
U'L'_p=U L_p and Frobenius strain norm is orthogonally invariant.
Global rotation changes L_p to L_p R (R orthogonal), leaving Gram matrix
unchanged. Site permutations and common translation also preserve the
metric. These algebraic results do not prove network equivariance:
raw fractional offset context and coordinate-wise Fourier features/heads
may not transform covariantly under a cell basis change. Test permutation,
translation, rotation, consistent periodic lifts and basis transforms;
report supercell/handedness scope explicitly. Do not silently change
correspondence or remove polar distortion by canonicalization.

## 3. Adopted deformation metric and transport action

For A=(A_U,A_E), B=(B_U,B_E), define

~~~math
\langle A,B\rangle_g=
\frac{\langle A_U L_p,B_U L_p\rangle_F}{N\ell^2}
+\gamma\langle A_E,B_E\rangle_F,\quad
\|A\|_g^2=\langle A,A\rangle_g.
~~~

~~~math
\mathcal A_g[X]=\int_0^1\|\dot X_t\|_g^2dt,\qquad
\mathcal L_g[X]=\int_0^1\|\dot X_t\|_gdt.
~~~

ell>0 in Å and gamma>0 dimensionless; fixed for each protocol. This is
a positive definite fixed-reference metric on the centered chart.
Adopt this mathematical form; numerical calibration remains open.
For diagnostics only propose ell=1 Å, gamma=1 and report separate
coordinate and strain terms. Do not introduce action regularization yet.

Cauchy-Schwarz gives A_g >= L_g^2 >= ||X_1-X_0||_g^2 on a unit-time
interval; constant-speed straight line achieves equality for fixed
endpoints in the unconstrained chart. This is not globally optimal
distribution transport (coupling must also be optimized) or MEP.
Straight paths can pass through invalid configurations. For sampled
states compute sum_j ||X_(j+1)-X_j||_g^2 / delta_t_j, length, excess
action over squared chord, length/chord ratio (nonzero chord only).
Use actual noisy initial state, not the clean polar origin. Projection
corrections are recorded separately; discrete projected-path action is
not the unprojected continuous ODE action.

Velocity metric loss L_U/ell^2+gamma L_E corresponds, after common
multiplication by ell^2, to L_U+(gamma ell^2)L_E in Å units.
Thus lambda_E has a geometric interpretation only under this scaling;
other magnitude/reconstruction/direction weights must be rescaled
consistently if preserving relative contributions. Gamma does not
automatically weight every strain term. Metric is not elastic energy,
mass or species mobility.

## 4. Species-dependent prior — preserve, derive and validate

Current scale head predicts r_a (species endpoint RMS internal
displacement) and m_a>=r_a (species maximum displacement over the path),
positive and polar-conditioned. These are learned statistics, not
guaranteed physical bounds. With independent standard normal rows eta_i,

~~~math
s_i=\alpha(r_{Z_i}(c)+f),\quad
\Xi_{\rm cart}=P\,\mathrm{diag}(s_i)\eta,\quad
\xi=\Xi_{\rm cart}L_p^{-1}.
~~~

Current alpha=0.25, f=0.01 Å. Atom-major vectorization gives
Cov(vec_row Xi_cart)=(P diag(s_i^2) P) tensor I_3. Centering removes
three translation degrees of freedom and creates cross-site correlations.
If all s_i>0, covariance is positive definite on the centered subspace
(rank 3(N-1)), singular in the ambient space. Fractional noise transforms
by L_p^(-1). E starts at 0, so the joint source is also degenerate in
strain. Do not claim the full-dimensional CNF likelihood/invertibility
of the original paper. Exact collapse of continuous noise to a single
endpoint at finite t is incompatible with a regular invertible ODE
on that subspace; endpoint behavior needs numerical and theoretical care.

Sampling detaches scale gradients, but the shared backbone still changes
the prior across training. Fixed-prior CFM identities below are conditional
on freezing the law, not proofs about the whole evolving objective.
Common standard normals across checkpoints are not necessarily identical
Cartesian noise when the learned scales differ.

**Keep noise covariance separate from metric cost.** Species weighting
controls exploration, atom-uniform metric measures motion. Do not
introduce species-weighted metric simultaneously. Uniform comparator
s_uniform=sqrt(mean_i s_i^2) matches the total expected centered noise
power, since trace(P diag(s_i^2) P)=(1-1/N) sum_i s_i^2; factor 3 for
Cartesian components. Freeze a common polar-only scale estimator for
the first controlled comparison if needed. Compare learned vs frozen
prior separately. No target-dependent scale at inference. Zero-noise
deterministic comparator is useful but not a nondegenerate prior.

## 5. Conditional probability path and current objectives

Let q(t)=(q_U,q_E) be piecewise interpolation in aligned archived
deformation states, q(0)=0, q(1)=X_*. For fixed xi,

~~~math
X_t=(q_U(t)+\sigma(t)\xi,q_E(t)),\quad
u_t=(\dot q_U(t)+\dot\sigma(t)\xi,\dot q_E(t)).
~~~

Require sigma(0)=1, sigma(1)=0. Current sigma=1-t, so coordinate
velocity label is qdot_U-xi. Piecewise derivatives at knots use the
implemented interval convention; verify with finite differences away
from knots. No noise in strain. An endpoint-linear control is
X_t=((1-t)xi+t U_*,t E_*), u=(U_*-xi,E_*).
Compare q_U and q_E against endpoint-linear states first; Smidt archived
fractional paths can already be linear, while log-strain may differ.
A per-pair straight line does not establish an OT coupling. For future
schedule ablation retain linear as baseline. Positive terminal noise
is the first alternative; quadratic is not presumed an improvement.
Derive both state and velocity label together. See section 5.1.

Implemented V1:
L_U=mean_i ||(v_U-u_U)_i L_p||^2; L_E=||v_E-u_E||_F^2;
L_M=equal-species mean of squared errors in r_a,m_a;
L_V1=L_U+L_E+L_M (legacy numerical weights all 1).
V2 adds endpoint terms L_R=mean_i ||(Uhat_1-U_*)_i L_p||^2 and
L_RE=||Ehat_1-E_*||_F^2, weights 1 each.
V3 adds 0.1 L_D. L_D is the equal half mixture of 1-minus collective
cosine and target-magnitude-weighted site 1-minus cosine, with reference
site norm >=0.01 Å, predicted norm floors 0.01 Å (site) and
0.01 sqrt(n_active) Å (collective). No active sites gives zero penalty.
Training endpoint rollout: same xi, 8 Euler steps, cap 5, strain limit
0.30. These are legacy pilot objectives, not dimensionally calibrated
optima. The masked endpoint direction loss is not an instantaneous
velocity loss or the full-site GS score.

### 5.1 Schedule, contraction and terminal noise

For a fixed known single-target coordinate path q_U and sigma(t)>0,
the conditional oracle on the centered coordinate chart is

~~~math
v_U^*(U,t)=\dot q_U(t)+\frac{\dot\sigma(t)}{\sigma(t)}(U-q_U(t)).
~~~

For sigma=(1-t)^k, the Jacobian is -k/(1-t) I, so its norm diverges;
k=2 increases its norm versus k=1 and strengthens contraction.
Among power laws k>=1, linear has the smallest instantaneous norm,
not necessarily the best learned-field performance or every possible
schedule's optimum. Keep quadratic only as a secondary control.
For fixed q and zero-mean xi, expected path action equals A_g[q]
plus E||xi||_(g_U)^2 times integral dot_sigma^2 dt. Linear minimizes
that term among schedules with the same start/end scale; factors
are 1 for 1-t and 4/3 for (1-t)^2.

Propose epsilon=sigma_min, sigma_e(t)=1-(1-epsilon)t,
0<=epsilon<1. Coordinate label becomes qdot_U-(1-epsilon)xi.
The terminal coordinate is U_*+epsilon xi; covariance is epsilon^2
times centered prior covariance. Maximum oracle Jacobian norm for
epsilon>0 is (1-epsilon)/epsilon. For Cartesian prior scales s_i,
expected squared internal RMSD around the clean target is
3 epsilon^2 (1-1/N) sum_i s_i^2/N.
This is local spread around one parent, not evidence of multiple
parent modes or nonpolar symmetry. E remains noiseless.
Test epsilon=0 first, then a small positive value (proposed 0.05;
calibrate with a predeclared displacement budget); no schedule value
is selected yet. Keep legacy checkpoints at epsilon=0. An epsilon
change needs matched path/velocity retraining, not only inference.
First isolate in V1 (velocity plus existing magnitude head); V2/V3
clean endpoint penalties may conflict with the noisy target law.
No terminal noise implementation in this update.

## 6. Velocity field error — exact identities and open decomposition

### 6.1 Population risk and conditional ambiguity

For fixed prior, conditional path law, and metric known from c,
let Y=(X_t,t,c). If second moments are finite, v*(Y)=E[u_t|Y] minimizes

~~~math
R(v)=\mathbb E\|v(Y)-u_t\|_g^2
=\mathbb E\|v(Y)-v^*(Y)\|_g^2+
\mathbb E\|u_t-v^*(Y)\|_g^2.
~~~

The cross term vanishes by conditional expectation. The second term is
conditional velocity variance, not learnable approximation error.
Single known path per c with sigma(t)>0 and complete observable X_t
determines xi, so this variance can vanish. Multiple parents and
representation aliasing may introduce ambiguity. It is not identifiable
from one observed parent per c without assumptions. At t=1 noise
vanishes and the conditional label can be singular/ambiguous.
For a restricted representation H(Y) including the metric, define
v_H=E[u|H]; for H-measurable v, the learnable term splits exactly into
E||v-v_H||_g^2 + E||v_H-v*||_g^2. This information gap is not yet
measured. Network capacity, finite-data estimation and optimization
must be investigated separately; do not assert that all conceptual
error classes are independent nonnegative additive terms.
These identities apply to fixed-law squared CFM risk, not V2/V3 total
objective or changing learned prior without further analysis.

### 6.2 Instantaneous longitudinal/transverse error — adopted diagnostic

For nonzero reference velocity u_t, define

~~~math
n_t=\frac{u_t}{\|u_t\|_g},\qquad
a_t=\langle v_\theta,n_t\rangle_g,\qquad
b_t=v_\theta-a_t n_t,\quad \langle b_t,n_t\rangle_g=0.
~~~

~~~math
\boxed{\|v_\theta-u_t\|_g^2=
(a_t-\|u_t\|_g)^2+\|b_t\|_g^2}.
~~~

This is an exact orthogonal decomposition in the adopted metric,
not a new loss by itself. Longitudinal error includes wrong speed AND
sign reversal; anti-parallel velocity has zero transverse error but
large longitudinal error. Transverse error measures unwanted orthogonal
motion. Do not interpret small transverse error alone as correct direction.
Also record signed cosine, norm ratio, signed projection ratio a/||u||,
negative projection rate and absolute speed. Zero prediction has undefined
cosine but valid squared decomposition. Zero/near-zero target speed:
report absolute squared velocity error separately, no fabricated cosine;
use a fixed metric-speed floor (proposed 1e-8 in float64 diagnostic units)
and record denominator/coverage. Verify closure against direct squared
norm for all defined samples (float64 rtol 1e-10, atol 1e-12 proposed for
synthetic cases, dtype-specific tolerances for production).

Compute combined metric decomposition and separate coordinate-only and
strain-only decompositions. The latter need not sum term-by-term to
combined longitudinal/transverse values because their projection
directions differ; raw squared totals do add with metric weights.
Report per-time bins, per-path macro averages, species-wise Cartesian
coordinate diagnostics, and coverage (do not pool atoms as independent
materials). Evaluate on teacher-forced noisy reference states first,
using exact conditional target u_t with fixed xi. On generated states,
time-aligned reference comparisons are trajectory-following diagnostics,
not ground-truth velocity labels off path. In the zero-noise reference
case also compare the clean structural tangent qdot to separate denoising
from structural motion; do not label clean-state error as CFM training
risk. Investigate longitudinal/transverse curves before proposing a
reweighted velocity loss, which would change the original objective.

### 6.3 Conceptual taxonomy (further research)

| Class | Diagnostic / control |
| --- | --- |
| Path formulation | Archive vs endpoint-linear path, schedule, source/target law |
| Conditional ambiguity | Multiple compatible targets, state overlap, conditional variance |
| Representation | Information loss, atom/PBC/cell/rotation covariance |
| Function approximation | Known-field synthetic fit, small-set overfit, capacity |
| Statistical estimation | Group-disjoint validation, data-size and seed experiments |
| Optimization | Component/gradient norms, training curves, matched optimization budget |

This taxonomy is adopted as an investigation plan; the deeper
quantitative decomposition remains open. A model can perfectly fit
a poorly chosen path. Teacher-forced low error does not guarantee
accurate on-policy rollouts.

## 7. Path-level error propagation and endpoint attribution

### 7.1 One-sided Lipschitz contraction (adopted)

For reference q(t)=X_ref(t) (including the fixed noise draw) and learned
unprojected flow Xhat, delta=Xhat-q and r(t)=v_theta(q,t)-qdot:

~~~math
\dot\delta=v_\theta(\widehat X,t)-v_\theta(q,t)+r(t).
~~~

In the fixed inner-product metric, assume for the relevant domain
and almost all times

~~~math
\langle v_\theta(x,t)-v_\theta(y,t),x-y\rangle_g
\le \mu_\theta(t)\|x-y\|_g^2.
~~~

By differentiating the squared norm (Dini derivative at zero) and
integrating the scalar differential inequality,

~~~math
\|\delta(t)\|_g\le G_\theta(t,0)\|\delta(0)\|_g+
\int_0^t G_\theta(t,s)\|r(s)\|_g\,ds,\quad
G_\theta(t,s)=\exp\left(\int_s^t\mu_\theta(a)da\right).
~~~

Assume an integrable upper bound on each interval considered.
Ordinary Lipschitz K is a conservative special upper bound, not
a proof of expansion. For metric matrix M on the chosen chart,
logarithmic norm of J is largest eigenvalue of sym(M^(1/2) J M^(-1/2)).
No global learned-field bound is proven. Pairwise diagnostic
mu_ij=<v_i-v_j,X_i-X_j>_g/||X_i-X_j||_g^2 at noncoincident states
is observed contraction/expansion only; no global upper bound.
Measure actual pair distance and pre/post projection correction too.

For the single-target coordinate oracle in section 5.1, mu*=dot_sigma/sigma
and delta_U(t)=sigma(t)/sigma(s) delta_U(s). Linear yields (1-t)/(1-s).
All initial coordinate draws contract to one target for epsilon=0.
Do not transfer this rate to the full coordinate-strain learned field
or multi-parent marginal. With oracle as comparison field, the exact
forced coordinate equation uses r_on=v_theta,U(Xhat,t)-v_U^*(Uhat,t),
not teacher-forced r above. The kernel then attenuates earlier defects.
For bounded ||r_on||<=B and sigma=1-t, the bound for the forcing is
-B(1-t)log(1-t), tending to zero; relatively larger late sensitivity
does NOT imply a nonzero endpoint error. All ideal oracle singular
claims apply for t<1 with limits, not a finite regular terminal field.
Projection and numerical errors are separate discrete effects.

### 7.2 Linearized endpoint sensitivity and exact continuous identity

For smooth v_theta, along q let J(t)=D_X v_theta(q(t),t) and
state transition Phi(t,s) solve d_t Phi=J(t)Phi, Phi(s,s)=I.
Taylor expansion gives delta_dot=J delta+r+O(||delta||_g^2) for
locally bounded second derivatives. Thus for a matched start,

~~~math
\delta(T)\approx\int_0^T\Phi(T,s)r(s)\,ds.
~~~

The vector r_parallel=(a-||u||_g)n, r_perp=b from section 6.2 can
be propagated separately in this linear approximation. Their norms
do not add in quadrature at the endpoint; transport rotates/mixes
components and different times can cancel. Keep initial mismatch term
Phi(T,0)delta(0) if not matched, and quantify approximation residual.
Do not assume a regular terminal Jacobian for the ideal zero-noise oracle.

More generally, let H(T,s,x) be the exact learned ODE's endpoint flow
from state x at s. Under differentiability/existence over the relevant
interval, d_s H=-D_x H v_theta. The chain rule applied to H(T,s,q(s))
gives the Alekseev–Gröbner (nonlinear variation-of-constants) identity:

~~~math
H(T,0,q(0))-q(T)=
\int_0^T D_x H(T,s,q(s))[v_\theta(q(s),s)-\dot q(s)]\,ds.
~~~

Unlike the first-order Phi along q, D_x H follows the learned trajectory
from each restart q(s). This is exact for a smooth unprojected field
and absolutely continuous q; piecewise knots handled almost everywhere.
The reference tangent is not a field label for arbitrary off-path states.
This established theory motivates, but is not needed to prove, the
discrete identity below. No derivative through hard projections assumed.

### 7.3 Discrete reference restart attribution (adopted diagnostic)

Freeze checkpoint, condition c, actual initial noise, solver, time grid
and projection policy. Let F_j map a state at t_j to t_(j+1), including
the actual deterministic step/projections. H_j=F_(S-1) o ... o F_j,
H_S=identity. Evaluate A_j=H_j(q_j), where q_j is the known noisy
conditional reference in the aligned chart, not an independently
sampled reference. Reference restart must resume at absolute t_j,
never re-noise, reset strain, reset time or recompute a target-based
prior. Use the same maps on all suffixes, including failure policy.
Do not project the restart state specially unless explicitly included
in F_j and reported. The initial projection belongs to a separate
initial-state contribution. If q_0 differs from actual starting
state x_0, include A_init=H_0(x_0)-H_0(q_0).

~~~math
C_j=A_j-A_{j+1}
=H_{j+1}(F_j(q_j))-H_{j+1}(q_{j+1}),
\qquad
\widehat X_S-q_S=A_{\rm init}+\sum_{j=0}^{S-1} C_j.
~~~

Proof: H_j=H_(j+1) o F_j. All adjacent A terms cancel, leaving
H_0(q_0)-q_S, and adding initial mismatch gives actual endpoint.
No linearity, differentiability or small-error assumption for this
finite algebraic identity. Valid only when all required restarts/maps
are defined in the same vector chart. It is a discrete analogue of
transported local defects (Lady Windermere's fan), not a novel theorem.
The local defect F_j(q_j)-q_(j+1) includes model, discretization,
reference/path and projection differences. Not a unique causal
attribution or a pure velocity error decomposition.

Use a coarse restart grid first (8 windows on 64 steps, boundaries
0,8,...,64). Define C_[a,b]=A_a-A_b, exactly telescoping over the
chosen partition. Baseline 64 plus suffix lengths 56+48+40+32+24+16+8
=288 field calls per draw for Euler, excluding auxiliary diagnostics;
full 64-step restart grid costs 2080 calls per draw. Reuse endpoints.
Record vector contributions in U,E and metric norms, raw Å and strain,
closure residual, coverage, and signed endpoint projections
p_j=<C_j,delta_S>_g/||delta_S||_g^2 (include initial term; undefined
for zero endpoint norm). Signed shares can be negative or >1.
No interpretation of sum ||C_j||^2 as total error; cross terms matter.
Report noisy-reference vs clean target separately if epsilon>0:
q_S-X_* = (epsilon xi,0) adds a distinct terminal-spread residual.

For nonlinear directional attribution, local discrete defect d_j
may be split into selected parallel/perpendicular or species components
only with a declared reference direction (e.g., time-window reference
secant, distinct from instantaneous u). Propagate each using a
directional finite difference/JVP of H at q_(j+1), validate linear
reconstruction against C_j. Optional ordered finite interventions
give an exact partition for the chosen order but interactions make
the split order-dependent; do not equate it to instantaneous error.
Start with restart vector contributions before expensive derivatives.
A same-field refined solver reference diagnoses integration error;
Smidt noisy archive reference diagnoses combined structural error.
These comparisons answer different questions.

Use independent controls: compare signed contributions vs unsigned
local defect magnitudes, unpropagated signed sums, time-shuffled
contributions/perturbations and matched-norm perturbations; test
whether inferred timing predicts independent interventions or
improvements on held-out development groups. Telescoping closure by
itself proves only algebra, not a predictive mechanism or better
generator. Reproduce initial endpoints with legacy maps, report
failed suffixes rather than fabricate zero contributions. No reference
restart during deployed generation; these labels use known targets.

For random Dhat at fixed c and single known target D*, fixed metric:

~~~math
\mathbb E\|\widehat D-D^*\|^2
=\|\mathbb E[\widehat D]-D^*\|^2
+\mathbb E\|\widehat D-\mathbb E[\widehat D]\|^2.
~~~

Finite-K empirical analog is exact. Bias is relative to the observed
reference, not all valid parents. Solver, projection and learned-field
differences generally have cross terms; do not add their squared errors
as independent. Candidate consensus is not target accuracy. This
motivates residual correction and later mode-specific convergence,
not a guarantee that averaging beats the best candidate.

## 8. Existing generation and checkpoint policy

Fixed checkpoint + fixed initial draw -> one unbranched deterministic
Euler integration. Current U projection centers and shrinks all atoms
by a common factor if any exceeds cap_i=cap_factor(m_i+floor).
E is projected to Frobenius norm <=log(1+0.30); no public unbounded
strain option at present. Cap=0 disables coordinate bound only.
Projections change the flow; count and measure them separately.
A regular deterministic ODE cannot branch from exactly the same state
and time. A future branch requires an explicit stochastic perturbation,
latent/control law or new field, plus reference-free selection and
matched compute budget. Checkpoint snapshots are NOT ODE branch points.

Generation-aware selection uses full-site signed Cartesian cosine,
macro-average over eligible Smidt validation paths and K raw draws.
K=10, 64 Euler steps, every 5 epochs, fixed draw seeds. Reference RMS
floor 0.01 Å, predicted RMS floor 1e-8 Å; failed/stationary eligible
draw scores -1. Feasibility: full finite coverage, mean RMSD and
strain error <=1.10 times original B validation baseline. Maximize
S_dir among feasible snapshots; exact ties lower RMSD, lower strain,
earlier epoch. Store unconstrained maximum and all evaluated epochs.
The 1.10 guardrails are researcher choices, not physics. Preserve this
policy for initial comparisons and report other measures without
post-hoc selecting on Ricci. No feasible checkpoint is a valid outcome.

## 9. Ordered verification gates — core implementation added

### Gate A — non-mutating mathematics/diagnostics before fitting

Proposed modules (names provisional):
- deformation_metric.py: metric inner product/norm, action/length,
  covariance helpers; no changes to existing loss.
- velocity_diagnostics.py: target projection decomposition, signed
  cosine/speed, zero handling, closure, per-species/time-bin summaries.
- contraction.py: observed pairwise one-sided Lipschitz quotient,
  oracle contraction/covariance tests and projection-aware distances.
- path_attribution.py: absolute-time deterministic suffix rollout,
  reference restarts, vector telescoping and closure/initial mismatch,
  optional directional finite differences later.
- audit_flow.py: read existing trajectory/split/checkpoint artifacts;
  fixed latent bank, teacher-forced and on-policy audit, save unwrapped
  U,E and timestamps, raw predictions/targets, metric components,
  projection deltas and provenance. No optimizer updates.
- Extend rollout optionally to store states, raw/pre/post-projection
  updates; legacy sample signature/default numerical behavior preserved.
- Introduce opt-in Euler/Heun/RK4 solver comparison and explicit unbounded
  strain diagnostic mode with finite/volume guards. No change to default
  projection policy. Solver stages must be mathematically consistent;
  compare unprojected ODE separately from stepwise projected algorithm.
- tests/test_flow_specification.py: analytical lattice round trip, metric
  transformations, covariance, finite-difference path labels, exact
  decomposition/zero cases, oracle integrator and legacy regression.

Analytical checks: constant linear endpoint oracle has exact Euler
solution up to roundoff; time-dependent smooth known field tests convergence
order; archived piecewise oracle must account for knot crossings.
For nonlinear schedule verify label against derivative. Test aligned,
opposite, orthogonal, zero predicted and zero target vectors. Test
permutation/common translation/rotation and integer basis changes with
the SAME transformed initial state, not unrelated noise. Report failures
and scope; do not modify architecture to hide failures. Synthetic
float64 closure/round trip tolerance provisional 1e-10 relative and
1e-12 absolute where well-conditioned, record condition numbers.
Check exact legacy sampling regression for fixed seed/settings and
no change in model parameters/RNG in diagnostic evaluation.
Test contraction oracle for linear and positive terminal noise; bounded
forcing limit; telescoping on nonlinear maps, unequal starts, projection
and grouped windows; exact continuous identity on analytical fields.
Test vector closure and separate failure reporting, not just scalar norms.
No real-data performance claim before these tests.

### Gate B — existing-checkpoint numerical audit (no retraining)

Use frozen V1/V2/V3 and GS snapshots (B cohort); first Smidt development
validation 22 paths, fixed K=10 and raw standard-normal draws. Keep
all six checkpoints, not only the one with best Ricci performance.
First reproduce old Euler64/cap5 endpoints and metrics. Then audit
matched initial state at Euler 8/16/32/64/128/256 and Heun/RK4 under
matched field-evaluation budgets (Euler 1, Heun 2, RK4 4 calls/step).
For convergence use unprojected runs when finite/safe and refine until
successive solutions agree; no automatic assumption RK4-256 is truth.
Record projected vs unprojected and initial clipping separately. In
projected comparisons use identical actual initial states to isolate
later projection effects. Measure solver difference versus endpoint error.
For a provisional stopping criterion use successive same-field endpoint
internal RMS difference <=0.001 Å and log-strain Frobenius <=0.001 on
each finite draw, plus report worst cases and failures; this is a
numerical tolerance proposal, not physical acceptance. If not converged,
increase resolution or use a controlled adaptive reference solver.
Use common evaluation times including archive knots for path comparison,
do not silently discard failed samples. Report macro per-path statistics,
individual difficult cases and time bins. Add 8-window reference
restart attribution on fixed Euler64 and matched draws, then refine
selected windows using development data only. Compare actual contraction,
teacher-forced defect, signed endpoint contribution, solver-only vs
archive-reference attribution. Keep initial clipping separate.
No model selection on Ricci.

### Gate C — first controlled refit (only after A/B)

1. Establish direct supervised polar-to-parent displacement/strain
   regression with same backbone and comparable capacity, plus identity
   and existing V1 as controls. Deterministic regression is a comparator,
   not a generative model. Use same train/validation split.
2. Compare archived path and endpoint-linear path using fixed prior,
   same architecture/optimizer/metric/selection. First measure whether
   archived paths differ; skip redundant comparison with explicit evidence.
3. With a fixed chosen path, compare matched-power uniform versus
   species-dependent noise, and separately zero-noise control. Keep a
   fixed common scale estimator for isolating covariance effect; test
   joint learned prior later if justified.
4. Only then test positive terminal noise (V1 first) and gamma/ell calibration,
   one variable at a time. Record normalized component/gradient
   contributions; don't infer optimal weights from units alone.
5. Re-evaluate V2/V3 endpoint supervision and any proposed instantaneous
   reweighting under common fixed generation selection. Use longitudinal/
   transverse diagnostics to justify new losses, not vice versa.
6. Architecture changes only when representation/capacity evidence
   warrants. Compare A/B/C or data-size-matched subsets, repeat seeds
   (proposed 42,43,44), and report optimizer updates as well as epochs.

Keep existing B train=59, val=22, test=22 for initial comparability;
the validation set spans full distortion range. Test labels not used
for fitting/selection; historical test observations are already seen.
Ricci 15 is repeatedly viewed development data. A new independent
composition/prototype-reviewed set is necessary before final claims,
but acquisition is not a prerequisite for A/B/C. Freeze final procedure
before opening it; Zhang remains an external candidate, not a guaranteed
leakage-free set. Do not count correlated draws/frames as independent
materials. Keep data/seed/split/solver/metric hashes and raw reports.

Gate C acceptance is not an arbitrary target cosine or universal RMSD:
show reproducible paired improvements over named controls in mean/best
endpoint error, signed direction, path defect and solver stability,
with coverage/strain/diversity trade-offs reported. No new thresholds
for physical parent validity are fixed here. Decide on validation,
not after inspecting independent outcomes.

## 10. Transition to Stage 2

Once the standalone flow is characterized, investigate 10 raw draws,
cluster by aligned displacement cosine/RMSD and strain, medoid/centroid
and mode-specific iterative refinement. Preserve singleton/distinct
modes; no target-dependent inference ranking. Compare against raw draws
at equal cost. Branching is a separate experiment only if path evidence
justifies it. Residual correction should address remaining systematic
and symmetry-breaking error rather than solver/representation defects.
Compare supervised residual model before adversarial refinement;
GAN objective, evaluator feedback and reconstruction weights remain open.
Validate nonpolar point group, embedded parent relation, geometry,
reference coverage and novelty separately; DFT assesses energetics,
insulating polarization path and actual switching barrier. The
standalone CFM and integrated model will have separate mathematical
specifications. No promise of exact symmetry or 100% precision.

## 11. Decision register

Adopted: conditional deformation formulation, fixed-reference metric
and action, species-dependent exploration prior, instantaneous
longitudinal/transverse identity as required diagnostic, standalone
CFM verification before Stage 2.

Provisional: ell=1 Å, gamma=1 for diagnostics, numerical floors and
convergence tolerances, module names, control order and seed choices.
Open: deeper quantitative attribution of velocity field error, metric
calibration, prior/path/solver choice, representation proof, objective
weights and architecture, clustering/branching and GAN specification.
Adopt one-sided Lipschitz analysis, discrete reference restart attribution
and continuous sensitivity as diagnostics; positive terminal noise is
a proposed refit, not an adopted default. Generic identities are established
mathematics. Study flow-history-conditioned residual refinement only after
A/B/C: reference-dependent attribution may supervise a predictor but must
not be an inference input. Test reference-free velocity variation,
contraction, action and disagreement features against an endpoint-only
supervised residual baseline; out-of-fold CFM outputs for refinement
training where feasible. GAN remains open.
Existing checkpoints unchanged; no tests or new fits run in this commit.

## Literature and attribution of error analysis (2026-12-09)

The earlier project derivations were made from the state/flow equations,
not copied from a specific paper. Subsequent literature review identifies
established mathematical antecedents. Do not claim the generic
variational equation or telescoping identity as a new theorem.

- Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential
  Equations I: Nonstiff Problems*, 2nd ed.,
  [doi:10.1007/978-3-540-78862-1](https://doi.org/10.1007/978-3-540-78862-1).
  Classical ODE perturbation/error transport; section I.14, Theorem 14.5
  (Alekseev–Gröbner nonlinear variation-of-constants formula).
- [Advanced Numerical Analysis, EPFL lecture notes, 2015](https://www.epfl.ch/labs/anchp/wp-content/uploads/2018/05/AdvancedNA2015.pdf),
  chapter 2, Fig. 2.1 and Remark 2.17 / Definition 2.18:
  Lady Windermere's fan and logarithmic norm for damped error transport.
- [Optimal Parameters for Numerical Solvers of PDEs (2023)](https://doi.org/10.1007/s10915-023-02324-0),
  Lemma 1: nonlinear perturbation formula.
- Songheng Yin (2026), [Spatial Transport of Integration Error in
  Generative ODEs](https://arxiv.org/abs/2607.16361), preprint, sections 6,
  Appendix A.2/B.2: signed truncation residuals propagated through
  linearized learned dynamics and perturbation tests. Closely related,
  but its reference is a fine solve of the SAME model from the same
  noise, not a known material target/archived conditional path.
- Xia et al. (2024), [Towards More Accurate Diffusion Model Acceleration
  with A Timestep Tuner](https://openaccess.thecvf.com/content/CVPR2024/html/Xia_Towards_More_Accurate_Diffusion_Model_Acceleration_with_A_Timestep_Tuner_CVPR_2024_paper.html):
  sampling-distribution drift from accumulated discretization error.
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747),
  Lipman et al. (2023): conditional Gaussian path with positive terminal
  scale. The project uses an adapted centered species-dependent prior,
  not the original isotropic full-dimensional setup.

The proposed material-specific application is reference-path-based
diagnosis of coordinate/strain error transport, species-resolved
longitudinal/transverse contributions and downstream reference-free
residual refinement. No claim of first use or established novelty:
a targeted search identified the above related work, not an exhaustive
systematic review. The generic identity is elementary and exact;
scientific contribution requires empirical evidence beyond closure.
The EPFL notes were inspected as extracted text; page-image retrieval
failed, as did direct retrieval of the original FM PDF. Yin's online
text and the nonlinear perturbation lemma were inspected.


## Implementation status (2026-12-09)

Core diagnostics, shared solver maps, nonlinear suffix attribution,
optional finite-difference window/secant and centered species-source
transport, validation audit CLI, and positive terminal-noise/linear path/
uniform-prior V1 refit options added. See [STAGE1_AUDIT.md](STAGE1_AUDIT.md).
Original gates remain scientific acceptance criteria, not completed claims.
No action regularization, full Jacobian proof, fixed-prior estimator,
branching, clustering or GAN. Uniform option matches instantaneous noise
power but still uses jointly learned scales; frozen-scale control pending.
Tests added; real-data runs pending.
