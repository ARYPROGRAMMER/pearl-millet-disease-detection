# Pearl millet disease detection — results

Generated 2026-12-22T13:25:37 · TensorFlow 2.21.0 · Keras 3.13.2 · GPU: NVIDIA GeForce RTX 3050 Laptop GPU

## Folder structure
| Folder | Content |
|---|---|
| `figures/` | all figures (PNG, 200 dpi) |
| `metrics/` | metric tables (CSV/JSON): main results, per fold, per class, CIs, statistics, efficiency |
| `dataset/` | raw/clean dataset statistics, audit, CV split, control-measure PDFs |
| `predictions/` | out-of-fold class probabilities for every image and experiment |
| `histories/` | per-epoch training histories for every experiment and fold |
| `reports/` | scikit-learn classification reports |

## Key findings
### Key findings (242 clean images, 5 classes, 5-fold stratified-group CV)
1. **Best single model:** VGG16 · Fine-tuning — macro-F1 0.880 (95 % CI 0.781–1.000), accuracy 0.979, MCC 0.970, ROC-AUC 0.928.
2. **Best model per technique:** Feature extraction → MobileNetV2-FE (0.830); Fine-tuning → VGG16-FT (0.880); From scratch → MobileNetV2-SC (0.665).
3. **Transfer learning vs. scratch (macro-F1):** VGG16: FE 0.805, FT 0.880, SC 0.542; ResNet50: FE 0.829, FT 0.826, SC 0.658; MobileNetV2: FE 0.830, FT 0.789, SC 0.665. Cochran's Q: p < 0.001.
4. **Ensemble:** soft voting of the fine-tuned models reaches macro-F1 0.880 (95 % CI 0.781–1.000); with TTA 0.880.
5. **Test-time augmentation** changes macro-F1 of the fine-tuned models by VGG16 -0.005, ResNet50 +0.000, MobileNetV2 +0.062.
6. **Hardest class:** Leaf blight (F1 0.444 for the best model); most frequent confusion: Blast → Smut.
7. **Efficiency:** MobileNetV2 is both the fastest on CPU (26.0 ms/image) and the smallest model (2.3 M parameters, 0.30 GMACs) versus VGG16 (82.4 ms, 14.7 M parameters, 15.35 GMACs).
8. **Calibration:** ECE of the best model = 0.039; lowest ECE among the nine experiments: ResNet50-FE (0.012) — note that ECE measures the agreement between confidence and accuracy, not accuracy itself.
9. **Feature space:** silhouette of frozen ImageNet features — VGG16 0.400, ResNet50 0.448, MobileNetV2 0.318.
10. **Data quality:** 17 exact duplicates and 22 label-conflict images were removed; 474 same-specimen pairs were kept in common CV groups.

## Figures
| File | Title | Caption |
|---|---|---|
| `figures/fig01_class_distribution_raw.png` | Raw class distribution | Number of images per class in the raw Zenodo archives (before cleaning). |
| `figures/fig02_image_properties.png` | Image resolution and orientation audit | A: image resolution per class (log scale). B: share of images stored as landscape pixels before and after EXIF orientation correction. |
| `figures/fig03_duplicates_and_conflicts.jpg` | Same-specimen groups and label conflicts | Rows 1-5: the largest groups of photographs of the same specimen. Last rows: the same specimen under two different labels, removed from the study. |
| `figures/fig04_sample_images.jpg` | Sample images per class | Six images per class, each from a different specimen group. |
| `figures/fig05_colour_statistics.png` | Colour characteristics per class | Top: pixel-wise mean of all images of a class. Bottom: distribution of red, green and blue intensities. |
| `figures/fig06_cv_fold_composition.png` | Cross-validation fold composition | Number of test images per class in each outer fold (stratified-group 5-fold CV). |
| `figures/fig07_augmentation_examples.jpg` | Data augmentation examples | Original image and six random augmentations (flip, rotation, zoom, translation, contrast, brightness). |
| `figures/fig08_learning_curves_accuracy.png` | Learning curves (accuracy) | Training and validation accuracy per epoch for fold 1. Early stopping restores the epoch with the lowest validation loss. |
| `figures/fig09_learning_curves_loss.png` | Learning curves (loss) | Training and validation loss per epoch for fold 1. Early stopping restores the epoch with the lowest validation loss. |
| `figures/fig10_training_time.png` | Training time per experiment | Mean wall-clock training time per fold (± SD) and mean number of epochs before early stopping. |
| `figures/fig11_leaderboard_macro_f1.png` | Leaderboard (macro-F1 with 95% CI) | Macro-F1 of every experiment on pooled out-of-fold predictions; whiskers are 95% group-bootstrap confidence intervals. |
| `figures/fig12_technique_comparison.png` | Technique × architecture comparison | Accuracy, balanced accuracy, macro-F1 and MCC (mean ± SD over 5 folds) for each architecture and training technique. |
| `figures/fig13_confusion_matrices.png` | Confusion matrices (9 experiments) | Counts and row-normalised percentages; the diagonal is the per-class recall. |
| `figures/fig14_per_class_f1_heatmap.png` | Per-class F1 heat-map | F1 score of every class for every experiment; darker is better. Leaf blight (smallest class) is the hardest. |
| `figures/fig15_roc_pr_curves.png` | ROC and precision-recall curves | Macro-averaged one-vs-rest ROC curves (top) and micro-averaged precision-recall curves (bottom) per technique. |
| `figures/fig16_per_class_roc_best.png` | Per-class ROC curves of the best experiment | One-vs-rest ROC curve of every class for the best single experiment. |
| `figures/fig17_reliability_diagrams.png` | Reliability diagrams | Observed accuracy per confidence bin; the diagonal is perfect calibration. ECE = expected calibration error. |
| `figures/fig18_mcnemar_pvalues.png` | Pairwise McNemar significance tests | Holm-adjusted exact McNemar p-values. Cochran's Q = 356.98 (df = 8, p = 2.92e-72). |
| `figures/fig19_efficiency.png` | Inference latency and accuracy-efficiency trade-off | Median single-image latency on GPU and CPU, and macro-F1 of the fine-tuned models versus CPU latency. |
| `figures/fig20_scorecard.png` | Multi-criteria scorecard | Raw values of quality and cost criteria for every experiment; colour encodes the rank within each column. |
| `figures/fig21_tta_ensemble.png` | TTA and ensemble comparison | Macro-F1 of the fine-tuned models and their soft-voting ensemble, with and without flip test-time augmentation. |
| `figures/fig22_gradcam_models.jpg` | Grad-CAM of the fine-tuned models | Original image and Grad-CAM heat-maps of VGG16, ResNet50 and MobileNetV2 (fine-tuning) for a typical correctly classified image of each class. |
| `figures/fig23_gradcam_techniques.jpg` | Grad-CAM across techniques (VGG16) | How the attention of the same architecture changes between feature extraction, fine-tuning and training from scratch. |
| `figures/fig24_misclassified_examples.jpg` | Misclassified examples | The most confident misclassifications of the best experiment and the regions that drove the wrong prediction. |
| `figures/fig25_confidence_histogram.png` | Confidence of correct vs wrong predictions | Distribution of the top-class probability for correct and incorrect predictions of the best experiment. |
| `figures/fig26_tsne_imagenet_features.png` | t-SNE of ImageNet features | Two-dimensional t-SNE projection of the frozen backbone features; silhouette scores measure class separation. |

### 16.2 Discussion of the research questions
* **RQ1 — Architecture.** With fine-tuning the ranking by macro-F1 is VGG16 (0.880) > ResNet50 (0.826) > MobileNetV2 (0.789). The gap between VGG16-FT and ResNet50-FT is not statistically significant (Holm-adjusted McNemar p = 1.000). The best single experiment overall is VGG16 · Fine-tuning (macro-F1 0.880, 95 % CI 0.781–1.000).
* **RQ2 — Training technique.** Best transfer-learning variant minus training from scratch: VGG16 +0.339, ResNet50 +0.171, MobileNetV2 +0.165 — transfer learning was better for every architecture (significant for 3 of 3). Fine-tuning minus feature extraction: VGG16 +0.075, ResNet50 -0.003, MobileNetV2 -0.041 (significant for 1 of 3).
* **RQ3 — Efficiency.** MobileNetV2 needs 51× fewer MACs, 6.5× fewer parameters and is 3.2× faster on CPU than VGG16. Fine-tuned MobileNetV2 reaches macro-F1 0.789 versus 0.880 for the best model; this difference is not statistically significant (Holm-adjusted McNemar p = 1.000), so MobileNetV2 is the most attractive model for smartphone / edge deployment.
* **RQ4 — Calibration & explainability.** Mean ECE per technique: Feature extraction 0.020, Fine-tuning 0.028, From scratch 0.154. Grad-CAM (Figures 22–24) shows which regions drive each decision; heat-maps concentrated on lesions, sori or malformed florets support the plausibility of a model, whereas attention on background or image borders indicates shortcut learning.
* **RQ5 — TTA & ensembles.** Flip-TTA changed macro-F1 of the fine-tuned models by VGG16 -0.005, ResNet50 +0.000, MobileNetV2 +0.062; the fine-tuned ensemble reached 0.880 versus 0.880 for the best single model (McNemar p = 1.000).

## Tables
| File | Title |
|---|---|
| `dataset/raw_archives_md5.csv` | Raw archives and MD5 verification |
| `dataset/class_distribution_raw.csv` | Raw class distribution |
| `dataset/image_properties_by_class.csv` | Image properties by class |
| `dataset/dataset_audit_full.csv` | Per-image audit (hashes, status, group) |
| `dataset/near_duplicate_pairs.csv` | Same-specimen image pairs |
| `dataset/dataset_cleaning_summary.csv` | Dataset cleaning summary |
| `dataset/colour_statistics_by_class.csv` | Mean colour statistics per class |
| `dataset/cv_split_composition.csv` | Images per class in every fold and subset |
| `dataset/clean_dataset_index.csv` | Clean dataset index with CV fold assignment |
| `metrics/architecture_summary.csv` | Architecture summary (params, MACs, size) |
| `metrics/training_log_per_fold.csv` | Training log for every experiment and fold |
| `metrics/training_cost_summary.csv` | Training cost per experiment (mean over folds) |
| `metrics/metrics_all_systems_pooled_oof.csv` | All metrics, pooled out-of-fold predictions, with 95% group-bootstrap CIs |
| `metrics/metrics_per_fold.csv` | Metrics per fold |
| `metrics/metrics_fold_mean_std.csv` | Metrics as mean and SD over folds |
| `metrics/main_results_table.csv` | Main results: 9 experiments, pooled OOF metrics with CIs |
| `metrics/main_results_fold_mean_std.csv` | Main results as fold mean ± SD |
| `metrics/per_class_metrics_all_systems.csv` | Per-class metrics for every system |
| `metrics/per_class_f1_matrix.csv` | Per-class F1 matrix |
| `metrics/calibration_bins.csv` | Calibration bins for every experiment |
| `metrics/mcnemar_pairwise.csv` | Pairwise exact McNemar tests (Holm-adjusted) |
| `metrics/efficiency_benchmark.csv` | Inference efficiency benchmark |
| `metrics/technique_effect.csv` | Effect of training technique on macro-F1 |
| `metrics/scorecard.csv` | Multi-criteria scorecard |
| `metrics/tta_and_ensemble_results.csv` | Test-time augmentation and ensemble results |
| `metrics/tta_ensemble_mcnemar.csv` | McNemar tests for TTA and ensembling |
| `metrics/misclassified_VGG16-FT.csv` | Misclassified images of the best experiment |
| `metrics/confusion_pairs_all_experiments.csv` | Most frequent confusions across experiments |
| `metrics/hard_examples.csv` | Images misclassified by most experiments |
| `metrics/silhouette_imagenet_features.csv` | Silhouette scores of frozen ImageNet features |