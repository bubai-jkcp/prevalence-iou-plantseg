# Segmentation of Diseased Regions in Plant Images under Limited Supervision: How Foreground Prevalence Shapes IoU

**Bubai Das, Prantik Howlader and Abhoy Chand Mondal**

Code, records and trained weights for the paper, in revision at the *International Journal of Intelligent Engineering and Systems* (IJIES). The 17 Google Colab notebooks produced every number, table and figure in the paper. They keep their outputs, so each result can be read without running anything.

## Contents

- Notebooks `01_…` to `17_…`: the full pipeline, numbered in run order
- [`release/`](release): split and duplicate manifests, per-image confusion counts, operating points, run settings and statistics
- Release [v1.0](https://github.com/bubai-jkcp/prevalence-iou-plantseg/releases/tag/v1.0): trained weights and per-image threshold sweeps

## Notebooks

| Notebook | What it does | Paper |
|---|---|---|
| [01](01_dataset_audit_and_first_models.ipynb) | Duplicate screens, clean_val and clean_test, strata, labelled subset | Sections 2.1–2.2; Table 1 |
| [02](02_supervised_cache_and_first_runs.ipynb) | 768 px image and mask cache; first supervised runs | Section 2.3 |
| [03](03_validation_prevalence_and_thresholds.ipynb) | False positives, the IoU relation and thresholds on clean_val | Sections 3.1, 3.4; Table 1 |
| [04](04_supervised_replicates_and_determinism.ipynb) | Replicates and determinism tests | Sections 2.3, 2.6 |
| [05](05_supervised_seed_sweep_and_table.ipynb) | Seeds 43 and 44 of the supervised arms | Section 3.2; Table 2 |
| [06](06_checks_before_the_test_pass.ipynb) | Checks before the clean_test pass | Sections 2.1, 2.5 |
| [07](07_final_supervised_runs_and_test_scoring.ipynb) | Final supervised runs and clean_test scoring | Section 3.2; Table 2 |
| [08](08_test_tables_and_density_thresholds.ipynb) | Test tables and density-aware thresholds | Sections 3.2, 3.4 |
| [09](09_semi_supervised_runs_and_scoring.ipynb) | Semi-supervised runs under the earlier protocol | Section 3.3 |
| [10](10_final_analyses_and_figures.ipynb) | Final analyses and Figures 1–5 | Sections 3.1–3.5; Tables 1, 2, 4 |
| [11](11_second_dataset_checks.ipynb) | Screening of candidate second datasets | Section 2.7 |
| [12](12_second_dataset_strawberry.ipynb) | Strawberry dataset, three seeds | Sections 2.7, 3.6; Table 5 |
| [13](13_error_structure_analysis.ipynb) | Error structure and Shapley split of per-image IoU | Section 3.6; Table 5 |
| [14](14_second_architecture_segformer.ipynb) | SegFormer-B2, three seeds | Sections 2.7, 3.6; Table 5 |
| [15](15_labelled_subsets.ipynb) | Two new 10% labelled subsets and a 20% subset | Sections 2.2, 2.7, 3.6; Table 5 |
| [16](16_semi_supervised_matched.ipynb) | UniMatch-based arm under the supervised protocol | Sections 2.4, 3.3; Tables 3–5 |
| [17](17_statistics_and_archive_cell_py.ipynb) | Duplicate audit, operating points, bootstrap, Holm adjustment, policies frozen on validation, release files | Sections 2.1, 2.5, 2.6, 3.3–3.6; Table 4 |

Notebooks 11–17 were added in the revision.

## Data preparation

**PlantSeg.** Download `plantseg.zip` (1.1 GB) from Zenodo record [17719108](https://zenodo.org/records/17719108) (version v7, MD5 `9358a66dff88cdd15c4fe009763c40a3`). Upload it unchanged to Google Drive as `MyDrive/plantseg.zip` and put a copy at `MyDrive/Colab Notebooks/plantseg.zip`, because notebooks read from both places. The notebooks unzip it themselves.

Notebook 02 resizes images to 768 × 768 px (bilinear; masks nearest-neighbour and binarised) without keeping the aspect ratio. Notebook 01 joins a source-URL screen and a perceptual-hash screen into duplicate groups and removes validation and test images that share a group with an earlier split. This leaves clean_val (688 of 846 images) and clean_test (1,242 of 1,561), listed in `release/splits.json`.

**Strawberry (Table 5).** Download the [Strawberry Disease Detection Dataset](https://www.kaggle.com/datasets/usmanafzaal/strawberry-disease-detection-dataset) and upload it unchanged to `MyDrive/next_paper/strawberry.zip`. To reuse our split, copy `release/strawberry_manifest.json` to `MyDrive/second_dataset/strawberry/manifest.json` before running notebook 12.

## Running

Open each notebook in Colab with a GPU runtime and run all cells. The notebooks pass results to each other through Google Drive, so run them in numerical order. The ImageNet ResNet-50 and `nvidia/mit-b2` weights download automatically.

The runs used an NVIDIA L4 GPU (a T4 for a few early runs) with PyTorch 2.14.1+cu130, torchvision 0.29.1 and transformers 5.24.1. `release/environment.json` records the exact versions of each run. On an L4, a supervised run takes 0.61 h and a UniMatch-based run 2.82 h. Notebook 17 runs on a CPU in about 46 min.

**Reproducibility.** The labelled subset uses `LABEL_SEED = 42`, and the training seeds are 42, 43 and 44. Runs with identical seeds were bit-identical under the pooled loss but diverged by step 1,000 under the image-balanced loss. Deterministic kernels (notebook 04) removed this on one GPU type but not across types, so paired runs share one recorded environment. In notebook 02, the second cell ends with a `FileNotFoundError` because the cache did not exist yet; the next cell builds it.

## Records (`release/`)

| File | Contents |
|---|---|
| `splits.json` | Official split, clean_val, clean_test, stratum cut-points and labelled subsets |
| `duplicates.json` | Screen settings, duplicate groups and audited pairs |
| `duplicate_audit/` | Images of the 30 audited cross-split pairs and the verdicts (`pairs.csv`) |
| `duplicates_by_host_and_disease.csv` | Images per host and disease before and after cleaning |
| `operating_points.csv` | Threshold, recall, precision, false-positive rate and IoU of each run at matched recall and at its frozen threshold |
| `runs.csv`, `training_summaries.json` | Settings and training summary of each run |
| `confusion_counts.csv.gz` | Per-image TP, FP, FN and TN on clean_test for each run |
| `val_counts_baseline.npz` | Per-image counts of the baseline runs on clean_val |
| `statistics.json` | Every statistic printed by notebook 17 |
| `environment.json` | Software and hardware of each run |
| `strawberry_manifest.json` | Strawberry split |

## Model weights (release v1.0)

Release v1.0 holds `<run>__best.pt`, the PyTorch state dict of the selected checkpoint of every reported run, and the per-image threshold sweeps behind the reported numbers (`stage5_test*.npz`, `stage6_ssl.npz`, `strawberry_seed*__sweeps.npz`).

Run names: `S-384` pooled-loss baseline, `-bal` image-balanced, `-cb` class-balanced, `S-768c`, `S-768up` and `-jit` crop arms, `U-384` UniMatch-based, `SF-384` SegFormer-B2, `_lab43`, `_lab44` and `_20pct` labelled subsets, `-b2` matched software build, `_seed42` to `_seed44` training seed, `strawberry_seed*` strawberry runs.

To use a checkpoint, define `ResUNet` as in notebook 07 (SegFormer-B2: `SegFormerNet` in notebook 14) and load it:

```python
net.load_state_dict(torch.load("S-384-bal-b2_seed42__best.pt", map_location="cpu"))
```

Whole-image runs take the 768 px image resized to 384 px, and their output is upsampled back to 768 px. Each run's threshold is `frozen_th` in `release/runs.csv`. PlantSeg is distributed under CC BY-NC 4.0, so the weights trained on it are for non-commercial use.

## Citation

B. Das, P. Howlader and A. C. Mondal, "Segmentation of Diseased Regions in Plant Images under Limited Supervision: How Foreground Prevalence Shapes IoU", *International Journal of Intelligent Engineering and Systems* (in revision).

Please also cite the datasets:

- T. Wei et al., "A Large-Scale In-the-Wild Dataset for Plant Disease Segmentation", *Scientific Data*, Vol. 13, No. 1, p. 205, 2026.
- U. Afzaal, B. Bhattarai, Y. R. Pandeya and J. Lee, "An Instance Segmentation Model for Strawberry Diseases Based on Mask R-CNN", *Sensors*, Vol. 21, No. 19, p. 6565, 2021.

## Contact

Bubai Das, Department of Computer Science, Jagannath Kishore College, Purulia, India: bubai@jkcprl.ac.in
