# Scientific motivation, hypotheses and paper plan

## Research question

Given a polar crystal structure, efficiently discover one or more genuinely
plausible nonpolar reference structures for ferroelectric screening. The
objective is nonpolar reference discovery, not a generic crystal generator,
not exact prediction of nonlinear switching trajectories, and not a claim that
every polar material is ferroelectric. Nonpolar does not imply centrosymmetric.

Conventional pseudosymmetry searches are valuable baselines but their
search assumptions may miss valid references. A single reference is not
necessarily unique or the actual intermediate in switching. The model starts
from the known polar lattice, species and coordinates, restricting the
exploration to a chemically relevant displacement configuration space.

## Scientific insight and hypothesis

Use noise as a stochastic exploration mechanism, not merely augmentation.
Different species and chemical environments can have different characteristic
displacement magnitudes. Learning those magnitudes from aligned polar–nonpolar
paths supplies a scientifically informed prior: sample different possible
displacement vectors with element-dependent scale without initially imposing
a particular crystallographic mode or direction. This does not exhaustively
enumerate all displacements, nor guarantee physical correctness.

The problem has an unusually useful low-cost external judge: crystallographic
symmetry and geometry can be evaluated far more cheaply than DFT. We propose
to use known scientific rules to evaluate generated candidates, and subsequently
use evaluator feedback to improve collective atomic motion and structural
precision. The hypothesis is that the combination of domain knowledge,
conditional stochastic generation and explicit evaluation can be data efficient
even with hundreds of distinct paths and thousands of correlated frames.
This is a hypothesis to test, not a demonstrated advantage. Distinguish
crystallographic validity from thermodynamic stability and actual switching.

## Stage 1 — trajectory-conditioned generation

Smidt original DFT-evaluated interpolations provide known endpoints and
intermediate frames. They are not molecular dynamics or minimum-energy
switching trajectories. Use the CrystalFlow/DiffCSP-inspired CSPNet backbone,
species-weighted noise, time-dependent conditional vector field learning,
and magnitude-aware sampling to generate multiple candidates for one polar
input. Retain the endpoint regression model as an experimental baseline.

V1 uses velocity, strain and magnitude losses; V2 adds endpoint
reconstruction and strain, V3 adds masked endpoint directional loss.
Generation-aware selection has completed a pilot. All remain frozen
baselines (README). Measure endpoint reconstruction
on generated candidates after training: best-of-K Cartesian RMSD, lattice
error, reference coverage, element-wise movement, nonpolar success, embedded
parent validity, diversity and duplicates. A reference mismatch alone does
not rule out a new valid parent. Use fixed sampling budgets for comparisons.

## Stage 2 — evaluator-informed GAN (design remains open)

Use Stage 1 results to decide the purpose and objective of adversarial
refinement. Options include evaluator-driven learning without endpoint
reconstruction, or with weak/strong set-based or best-of-K reconstruction
terms. Preserve one-to-many generation in every experiment. Do not force all
candidates to match one reference. The evaluator is not automatically a
differentiable loss or a GAN discriminator; design its feedback mechanism
explicitly (e.g. accepted/rejected labels, differentiable surrogate, or other
well-defined optimization). GAN alone cannot guarantee exact symmetry.
Measure the added benefit against Stage 1 and conventional baselines.

## Mathematical analysis — current pre-Stage 2 specification

The previous decision to defer mathematical analysis until after GAN design
is superseded. First establish the standalone conditional deformation CFM.
Adopt a fixed-reference deformation metric and action, species-dependent
exploration covariance distinct from transport cost, and exact instantaneous
longitudinal/transverse velocity-error decomposition. Diagnose conditional
variance, representation, approximation, statistical and optimization
errors separately. The deeper quantitative decomposition is open.
See [STAGE1_SPECIFICATION.md](STAGE1_SPECIFICATION.md) for definitions,
conditional proofs and staged numerical/data-driven tests.
The population numerical audit and trajectory-target checks are complete for
the tested setting; they do not prove learned-field fidelity. The final
Stage 1 noise/validity audit and grouped 3-fold comparison precede integrated
fitting. Candidate branching and finer sensitivity studies are deferred, not
mandatory gates. Compare supervised residual correction with GAN; the
integrated model receives a separate mathematical specification.
A proof of invariance does not establish nonpolar parent validity,
physical stability or switching.

## Research direction at the Stage 1–Stage 2 boundary (2026-12-12)

The current research question remains accurate and diverse parent discovery.
Do not let lower reconstruction loss substitute for successful nonpolar
generation. The numerical controls, 200-path target-consistency audit and
15-run time-sampling comparison are completed development studies. The old
59-path baseline covers only low and medium distortion; noise scale and
endpoint error diagnostics expose different failure regimes, but no causal
or architecture-wide conclusion follows from one fixed-checkpoint study.

The final planned comparison uses frozen grouped 3-fold memberships,
disjoint A/B/C specialists and unified D, fixed 100-epoch training,
and separate reconstruction, strain, crystallographic validity and
candidate-diversity metrics. Ratio-of-sums squared-error skill is an
identity-relative reconstruction statistic, not a symmetry test. Evaluate
its relation to valid parents before adopting any selection policy.
The historical test and Ricci development pilot are not untouched final
tests. Keep outer-fold labels out of training, tuning and GAN refinement.

The next two tracks are (i) conditional residual GAN design and
supervised-residual controls, with fold-specific leakage-controlled data,
and (ii) expansion using verified Ricci polar/relaxed-nonpolar endpoints.
ISODISTORT mode analysis or aligned geometric interpolation may provide
additional path supervision; neither is a physical switching-path solver.
Ricci's three source roles are polar, relaxed nonpolar and unrelaxed
nonpolar, not two opposite polar domains. Domain transformation is a
separate optional symmetry-consistency experiment.

Stop adding automatic Stage 1 sweeps after the agreed final campaign.
Compare the contributions of dataset expansion and refinement separately.
See the [current README](../README.md) for evidence, remaining questions,
protocol and links to the underlying records.

## Final application and paper structure

1. Problem definition and motivation: nonpolar reference discovery, limits of
   conventional searches, non-uniqueness of the parent.
2. Method: element-dependent displacement priors, trajectory flow generator,
   crystallographic evaluation, Stage 2 refinement, mathematical analysis.
3. Validation and ablations: Smidt-only model, expanded Ricci development data,
   fixed-budget PSEUDO comparison, uniform/noise-free and magnitude ablations,
   reconstruction objective comparisons, Zhang external test.
4. High-throughput application: attempt predictions for the Materials Project
   polar population, record database version, unsupported/disordered cells,
   failures and coverage instead of silently excluding them.
5. Select promising crystallographically valid and physically plausible
   candidates for DFT relaxation, Berry-phase polarization and appropriate
   switching-barrier calculations. Do not call endpoint energy difference a
   true switching barrier without path evidence.
6. Analyze novel candidates and limitations. Nonlinear path prediction is not
   required for the intended paper; DFT can establish paths independently.

## Literature

- Smidt et al. (2020), [An automatically curated first-principles database of ferroelectrics](https://doi.org/10.1038/s41597-020-0407-9): primary seed paths, Methods pp. 5–7 and data-record tables.
- Ricci et al. (2024), [Candidate ferroelectrics via ab initio high-throughput screening of polar materials](https://doi.org/10.1038/s41524-023-01193-3): PSEUDO reference generation and expansion dataset.
- Zhang & Zhu (2025), [Utilizing symmetry operations for high-throughput ferroelectric materials discovery](https://doi.org/10.1039/D5TA01199J): external switching-path comparison; CI-NEB, distinct assumptions.
- Jiao et al. (2023), [DiffCSP](https://arxiv.org/abs/2309.04475): periodic equivariant denoising architecture.
- Luo et al. (2025), [CrystalFlow](https://doi.org/10.1038/s41467-025-64364-4): conditional flow matching and ODE generation; our adapted problem and objective differ.
- [BCS PSEUDO](https://doi.org/10.1524/zkri.2011.1321): geometric comparison; see [BCS.md](BCS.md).
- [ISODISTORT](https://iso.byu.edu/iso/isodistort.php): possible mode analysis, not a physical switching-path solver.

See [PROVENANCE.md](PROVENANCE.md) for implementation attribution. No new
scientific claims of performance or originality are established yet.
