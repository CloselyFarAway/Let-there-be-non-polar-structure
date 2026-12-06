# Smidt-only Stage 1 pilot

Current gate: data audit before fitting. See the [research roadmap](../README.md) for historical results, seed roles, and next steps.

Scope: 177 unique current polar MP IDs (203 seed records / 199 unique current polar-parent pairs before validation). Current preparation uses MP JSON endpoints only, no network. Ricci, BCS candidates, archive trajectories and GAN are excluded from this first fit. The source rows and archived structures are retained for audit; matching an active MP ID by formula and space group alone does not prove equivalence.

## Prepare and inspect

```powershell
python -m pip install -r requirements.txt -r requirements-data.txt
python -m unittest discover -s tests -v
python -m data_pipeline.prepare_stage1 --symprec 0.01 --strain-limit 0.10 --max-atoms 100 --out data/generated/stage1/smidt_trial
```

Use the exact earlier strain cap for comparisons with the second historical run. Preparation retains the polar basis, aligns targets with pymatgen StructureMatcher, confirms species order, unwraps periodic images and fixes global translation. Multiple parent IDs are now retained as individual pairs, not rejected as ambiguous. Duplicate rows for the same current pair are preserved in seed provenance but not weighted independently. Hold disordered, wrong-polarity, mismatched-composition, unmappable, oversized and unreachable strain targets. The default target log-strain Frobenius cap is log(1.10), consistent with the model head. These are provisional pilot criteria; a hold is not scientific rejection.

Inspect prepare_audit.json: ready/held count pairs, ready_polar_ids/held_polar_ids count input IDs with/without at least one ready pair. Do not compare pair counts directly against historical polar-ID counts. Audit original/current endpoint correspondence, archive roles, symmetry tolerance, mapping and strain before selecting labels. Cell standardization remains pending.

## Fit only after reference review

```powershell
python -m models.stage1.train --pairs data/generated/stage1/smidt_trial/pairs.json --overfit 1 --epochs 200 --out outputs/stage1/smidt_overfit_multi
python -m models.stage1.train --pairs data/generated/stage1/smidt_trial/pairs.json --epochs 100 --out outputs/stage1/smidt_multi
python -m models.stage1.predict --checkpoint outputs/stage1/smidt_multi/best.pt --cif polar.cif --out generated.cif
```

One group per polar ID, all valid reference parents together. Formula-group split, deterministic seed 42, approximately 80/10/10 by formula groups; prototype leakage across compositions remains possible. Overfit mode uses train only. Shared CSPNet encoder with K candidate heads (default max(4, largest parent group)), each predicting displacement and bounded log strain. Hungarian assignment matches distinct heads to each reference for clean training. Optional --augment interpolates/noises each reference separately and uses best-head loss; it is not a physical or ISODISTORT path. No lattice noise. AdamW, gradient clipping, best validation checkpoint (train loss in overfit mode).

RMSD metrics currently measure best-per-reference, not distinct coverage. Export all candidate CIFs, per-reference RMSD, and common symmetry/geometry validation. Evaluate candidate-level and input-level success separately; duplicates are not removed yet. Store tolerance in checkpoints. Old single-head checkpoints remain readable; new multi-head weights require training.

Shared provisional success: polar input, nonpolar output, preserved composition and atom count, finite geometry, no periodic separation below 0.5 Å. This is not proof of embedded subgroup relation, unique parent recovery, stability, switching or energy barriers. Formal symprec remains to be calibrated on verified development endpoints.

Execution status: multi-head implementation committed; full runtime tests and revised real-data preparation/fitting not verified. Keep Zhang external. See README for the research stop/go gates.
