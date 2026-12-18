# Compact Stage 1 final campaign analysis

For the Job A/B execution code at commit c662ad6c2731901f955b462a293b0bfd59212438. Run on the machine that holds the original outputs. No new training, ODE rollout, or automatic tuning. Source outputs are read only.

## Run

From repository root (same environment as campaign):

```sh
python -m unittest discover -s tests -p 'test_final_campaign_analysis.py' -v
python -m models.stage1.final_campaign_analysis \
  --root /path/to/common/campaign/output/root \
  --out stage1_final_validation_results
(cd stage1_final_validation_results && sha256sum -c SHA256SUMS.txt)
```

Use a common parent containing all six Job A generation runs, 12 fixed-budget training runs, and 24 Job B generation runs. The output directory must not already exist and must be outside the input root. The raw trajectory, original split, manifest and audited path table must be available at the default repository paths (override with CLI flags if necessary). Job A checkpoint files are verified when their protocol paths are accessible; Job B last.pt files are required. No checkpoint content is loaded. Canonical run IDs are based on the fixed checkpoint epoch (Job A) or fold/model/role (Job B), with original labels retained in run_inventory.json. This script intentionally fails on incomplete, duplicate or inconsistent campaigns; do not edit records to make a failure pass.

## What gets published

- INTEGRITY_REPORT.json, fold_verification.json, run_inventory.json, training_matrix.csv and original training histories/configs/splits/summaries.
- draw_metrics.csv.gz and path_metrics.csv.gz: compact scalar records, including vector-recomputed coordinate errors, all symmetry tolerance outcomes, finite counts and diversity.
- summary.csv: per-run and pooled OOF A/B/C/D comparisons, distortion bands, reconstruction, strain, ratio-of-sums (all finite-covered paths, positive references only, historical 0.01 A cutoff), group macro, candidate/path success, uniqueness, and input-polar conditional success.
- paired_comparisons.csv: N0/N1/N3/N4 vs N2 and OOF specialist vs D / noise contrasts. Group-cluster bootstrap (2,000 replicates), conditional on fixed fitted models. Positive delta always means left minus right, not always improvement.
- skill_validity_bins.csv: descriptive skill vs nonpolar success, fixed bins, counts and eligible input condition. No correlation significance treating draws as independent.
- state_inventory.csv.gz: absolute server path, size and SHA256 of each NPZ; raw state/history files remain on server.
- runs/: small original protocols, reference/uniqueness tables, reproduction records, summaries. SHA256SUMS.txt covers exported files.

Expected totals: 6 Job A runs / 43,788 draws; 12 training runs; 24 Job B runs / 29,904 draws; total 73,692 draws and 9,612 path-condition records. Failure/nonfinite counts are not forced to zero. Results are not a fresh independent external test.

The script independently recomputes endpoint RMSD/strain/direction-related quantities from NPZ U/E, reconstructs reference log-strain from the source lattice, checks generated lattice/fractional coordinates and scaled noise pairing, and checks stored metrics at float32-aware tolerance; verifies actual fold groups/dmax using existing verifier; checks recorded symmetry flags and uniqueness totals, **does not rerun spglib or StructureMatcher**. For a symmetry-method audit, retain original structures for a separate predeclared spot check. Full data/runtime provenance requires original server command, code hashes and exit logs; add these alongside the compact result, never infer them from Git HEAD alone. Reference-dependent metrics and target fields are evaluation/targets only, not GAN inference features. Longitudinal/transverse squared errors and draw_skill_positive use all positive-reference finite draws; the original relative RMSD, projection, cosine and amplitude fields retain the historical 0.01 Å floor. Compare the corresponding support explicitly. The all-path ratio is finite-coverage conditional and must be read together with failure counts; the positive-reference and .01 Å sensitivity variants are not interchangeable.

Publish only this result directory, the script/tests, and small execution logs/manifests. Do not add NPZ, checkpoints or original data. Inspect INTEGRITY_REPORT.json before publication; if passed=false, preserve the failure report and diagnose instead of claiming success. No decision to change the model or start new fitting is made by the script.
