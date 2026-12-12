# prevalence-iou-plantseg

Code for the paper **"Segmentation of diseased regions in plant images under limited supervision: how foreground prevalence shapes intersection over union"**.

These ten Google Colab notebooks produced every number, table and figure in the paper. They are numbered in run order and keep their outputs, so each result can be read without running anything.

## Data

- **PlantSeg** is available from its authors. The notebooks expect it at `/content/drive/MyDrive/plantseg.zip` and save results to `/content/drive/MyDrive`.
- **Result files** (per-image threshold sweeps and JSON summaries) are attached to release v1.0. Model weights are not included.

## Notebooks

| Notebook | What it does | Paper |
|---|---|---|
| 01_dataset_audit_and_first_models | Dataset audit, strata, labelled subset, duplicate screens, clean evaluation sets, first models | Sections 1.1–1.2, 2.3 |
| 02_supervised_cache_and_first_runs | 768 px cache and first supervised runs | Table 2 |
| 03_validation_prevalence_and_thresholds | False positives, the IoU relation and threshold policies on validation | Sections 2.1, 2.4 |
| 04_supervised_replicates_and_determinism | Matched-build replicates and reproducibility tests | Section 1.6, Table 2 |
| 05_supervised_seed_sweep_and_table | Seeds 43 and 44 of the supervised arms | Table 2 |
| 06_checks_before_the_test_pass | Checks of the clean_test list and masks before scoring | Sections 1.1, 1.6 |
| 07_final_supervised_runs_and_test_scoring | Remaining seeds and the single clean_test pass | Sections 1.5, 2.2 |
| 08_test_tables_and_density_thresholds | Test tables and density-aware thresholding | Section 2.4, Table 4 |
| 09_semi_supervised_runs_and_scoring | Supervised and UniMatch-based runs with 10% labels | Section 2.3, Table 3 |
| 10_final_analyses_and_figures | Final analyses and Figures 1–5 | Sections 2.1, 2.2, 2.4, 2.5, Tables 2 and 4 |

## Notes

- Run on Google Colab with an NVIDIA L4 or T4 GPU and PyTorch 2.14.
- Run names: S-384 (baseline), S-384-bal (image-balanced), S-384-cb (class-balanced), S-768c (768 px crops; -cb and -jit variants), S-768up (768 px image downsampled to 384 px). The suffix -b2 marks the matched software build.
- The labelled subset is fixed (`LABEL_SEED = 42`); training seeds are 42, 43 and 44.
- The last cell of notebook 10 was added for this release and recomputes the uniform-reduction numbers in Section 2.1.

## Licence

Code: MIT. PlantSeg images shown in the notebook outputs keep their own licence (CC BY-NC 4.0).
