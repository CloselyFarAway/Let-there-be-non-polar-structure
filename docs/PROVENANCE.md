# Method provenance

This ledger distinguishes inherited methods, research ideas proposed in this project, and provisional implementation decisions. It is not a claim of literature priority.

## Inherited methods
- DiffCSP (Jiao et al., 2023), Crystal Structure Prediction by Joint Equivariant Diffusion: https://arxiv.org/abs/2309.04475
- CrystalFlow (Luo et al., 2025): https://doi.org/10.1038/s41467-025-64364-4
- Pinned CrystalFlow source: https://github.com/ixsluo/CrystalFlow/tree/9c25ff0245d787efd87c9d1d797a8968443608cc
- Relevant files: diffcsp/pl_modules/cspnet.py (CSPNet, CSPLayer, sinusoidal embedding and fully connected edges); diffcsp/common/data_utils.py (lattice metric/logarithmic representation); conf/model/decoder/cspnet.yaml (reference configuration).
- models/stage1/cspnet.py adapts the fully connected message-passing equations: atomic embedding, periodic Fourier features of relative fractional positions, lattice Gram matrix, edge and node MLP, mean aggregation, residual connection and layer normalization. Both upstream MIT notices are retained in licenses/CrystalFlow-DiffCSP-MIT.txt.
- No upstream pretrained weights, random-source flow matching, time conditioning or atomic type generation code are used. Dense PyTorch tensors replace PyG scatter for a single cell.

## Researcher-proposed design
- Recover an approximate nonpolar parent from a polar crystal without phonon calculations.
- Use paired polar/nonpolar structures and intermediate trajectory frames as endpoint-supervised examples.
- Add independent Cartesian Gaussian noise with different amplitudes per element determined by the true endpoint displacement; do not impose interatomic noise correlation. Larger noise near polar endpoint, smaller near nonpolar endpoint.
- No artificial lattice noise. Learn lattice deformation and limit the magnitude of predicted deformation.
- Stage 2 (not implemented here): Graphite-inspired refinement, crystallographic evaluator and eventually a learned conditional discriminator. Final symmetry analysis with ISODISTORT. Nonlinear physical trajectory learning is a separate future research phase.

## Provisional implementation decisions (not new research claims)
- Species weights: RMS of centered internal endpoint displacement in the polar cell metric. Noise schedule: scale * (1-t)^power * (weight + floor), with t=0 polar, t=1 parent. The schedule and constants are tunable, not validated. This formula is one implementation of the researcher's idea.
- Stage 1 predicts centered fractional displacement and bounded relative symmetric log strain. Cholesky whitening and Frobenius norm cap implement the deformation limit; this is a standard mathematical construction adapted to the project, not a claim of invention.
- Coordinate loss uses the target lattice metric (angstrom squared), plus weighted strain error. No space-group label supplied to the network.
- Single-cell dense prototype, hidden=128, layers=4, frequencies=16 (positive harmonics), strain limit=0.10, noise scale=0.25, floor=0.01 angstrom, power=1, lattice weight=1. These are starting values, not optimized parameters.
- Seed sources: Smidt et al. 2020 (https://doi.org/10.1038/s41597-020-0407-9) and Ricci et al. (2024) MPContribs ferroelectrics_ext. Record exact data version and structure provenance when downloading; raw Smidt and Ricci seed structures and manifest are tracked in the repository; reviewed endpoint equivalence is still pending.
- Future paper must distinguish these adaptations from evidence of novelty, and cite all data and upstream methods. Validate against BCS tolerance sweeps and held-out structure families.

## Multi-parent extension (2026-12-06)
The shared-backbone multi-head output and Hungarian assignment are project implementation choices for finite sets of reference parents; neither is a claim of methodological novelty. No latent sampling, GAN or flow matching is implemented. Shared symmetry/geometry success is provisional. See the [roadmap](../README.md) for the historical prepare audit, source roles, and validation gates.

## Trajectory flow extension
The earlier statements about no time conditioning and no flow matching refer to the endpoint baseline. A separate PolarFlow prototype adapts conditional vector-field matching to verified Smidt paths, with a learned polar-only magnitude prior, linearly decaying weighted noise, relative log strain and Euler sampling. See [STAGE1_FLOW.md](STAGE1_FLOW.md) for derivation, provisional choices and limitations. This does not reproduce upstream CrystalFlow training; no pretrained weights, GAN or physical dynamics are used.
