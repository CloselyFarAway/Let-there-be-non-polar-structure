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
