# Smidt-only Stage 1 pilot

Scope: 177 unique polar MP IDs (203 seed records / 199 unique polar-parent pairs before validation). Use existing MP JSON endpoints only. Ricci, BCS candidates, archive trajectories and GAN are outside the first fit. No API calls.

```powershell
python -m data_pipeline.prepare_stage1
python -m models.stage1.train --overfit 1 --epochs 200 --out outputs/stage1/smidt_overfit1
python -m models.stage1.train --epochs 100 --out outputs/stage1/smidt_clean
```

Preparation retains the polar basis, aligns the target with pymatgen StructureMatcher, confirms species order, unwraps periodic images and fixes global translation. Reject disordered, wrong-polarity, mismatched-composition, ambiguous-parent, unmappable, >100 atom and unreachable strain targets. The target log-strain Frobenius norm must be within log(1.10), consistent with the existing model head. These are provisional pilot criteria; a hold is not a scientific rejection. All reasons and provenance are in data/generated/stage1/smidt/prepare_audit.json. The actual accepted count is not known until running locally.

One clean input per accepted polar ID. Formula-group split, deterministic seed 42, approximately 80/10/10 by formula groups; prototype leakage across different compositions remains possible. Overfit mode deliberately uses train only, not a generalization estimate. Train one cell at a time with AdamW, clip gradients, save best validation loss checkpoint (train loss in overfit mode), compare clean coordinate RMSD with identity baseline; final test CIFs and measured space groups are exported. No symmetry guarantee and no claim of physical trajectory or energy barrier prediction. Optional --augment uses geometric interpolation and existing species-weighted Gaussian noise; keep separate from clean baseline. It is not a symmetry-adapted ISODISTORT path. No random lattice noise.

Check prepare_audit.json and history.csv before adding Ricci. A successful loss decrease is an implementation diagnostic, not validation of the reference labels or physical ferroelectricity. Later incorporate archived trajectory and Ricci only after source-role validation and mapping. Keep Zhang external.

Execution status at commit: source code added; real Smidt preparation and fitting have not been run by the assistant. Run in the existing local pymatgen/PyTorch environment and inspect all held pairs. 
