# Let there be non-polar structure

Research prototype for phonon-free reconstruction of approximate nonpolar parent structures from polar crystals.

Stage 1 implements a CrystalFlow/DiffCSP-inspired CSPNet backbone with periodic Fourier features, fully connected message passing, endpoint supervision, independent element-weighted noise decreasing toward the parent, and bounded lattice deformation without lattice noise. It does not use CrystalFlow flow matching or pretrained weights.

## Run architecture tests

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Minimal training interface

```python
from models.stage1.model import Stage1, endpoint_loss
from models.stage1.augmentation import augment

model = Stage1()
# Supply aligned tensors: z, polar, parent, polar_lattice,
# frame, frame_lattice, parent_lattice; t in [0, 1].
sample = augment(z, polar, parent, polar_lattice, frame, frame_lattice, t=0.5)
pred = model(sample["z"], sample["frac"], sample["lattice"])
loss, metrics = endpoint_loss(pred, sample["delta_target"],
                              sample["lattice"], parent_lattice)
loss.backward()
```

This snippet assumes externally supplied tensors; the tests provide a standalone synthetic example. No real data or trained weights are included. Read [architecture](docs/ARCHITECTURE.md) and [method provenance](docs/PROVENANCE.md) before training. Upstream MIT notices: [license](licenses/CrystalFlow-DiffCSP-MIT.txt).

Stage 2 symmetry refinement and the future nonlinear trajectory project are not implemented.

## Dataset acquisition

See [Dataset setup](docs/DATASET.md) for the curated workbook, MP/MPContribs downloader, API key setup, and Zhang external test separation. Install `requirements-data.txt` separately.


## Stage 1: multiple parent candidates and generation validation

Preparation retains each distinct (polar MP ID, parent MP ID) as a pair.
Audit counts are pair-based, with separate polar-ID counts. Regenerate pairs
before training. The multi-head model shares a CSPNet encoder and trains
distinct displacement and strain heads using Hungarian matching to all aligned
reference parents of each input. No new physical trajectories or labels are inferred.

```bash
python -m pip install -r requirements.txt -r requirements-data.txt
python -m data_pipeline.prepare_stage1 --symprec 0.01
python -m models.stage1.train --out outputs/stage1/smidt_multi
python -m models.stage1.predict --checkpoint outputs/stage1/smidt_multi/best.pt --cif polar.cif --out generated.cif
```

Use the same strain limit as your previous prepare run when comparing audits.
Training defaults to at least four heads and enough heads for the largest
parent group. Old single-head checkpoints can still be read; new multi-head
weights require retraining. Inference writes numbered CIFs and a JSON report.
Training exports all candidate CIFs and per-reference RMSD; the existing
RMSD metrics are best-per-reference, not one-to-one coverage.

The provisional success criterion requires a polar input, nonpolar output
(crystallographic point group), conserved composition and atom count, finite
geometry and no periodic interatomic separation below 0.5 Angstrom. This is
not proof of a group-subgroup path, unique candidates, stability or switching.
Candidate counts include duplicates. Symprec is saved with the checkpoint
and can be overridden for sensitivity tests; 0.01 Angstrom and 5 degrees are
provisional until benchmarking. Cell standardization and old/current MP
structure equivalence audits remain separate tasks.
