> **Note:** these are the results of the first run, kept only for comparison. Some photos of the same plant were in both training and testing, so some scores are too high. The final results are in `results/final_run`.

# Pearl millet disease detection — results

Generated 2026-11-17T18:15:30 · TensorFlow 2.21.0 · Keras 3.13.2 · GPU: Tesla T4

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
### Key findings (262 clean images, 5 classes, 5-fold stratified-group CV)
1. **Best single model:** MobileNetV2 · Fine-tuning — macro-F1 0.911 (95 % CI 0.824–0.973), accuracy 0.977, MCC 0.967, ROC-AUC 0.977.
2. **Best model per technique:** Feature extraction → MobileNetV2-FE (0.871); Fine-tuning → MobileNetV2-FT (0.911); From scratch → ResNet50-SC (0.786).
3. **Transfer learning vs. scratch (macro-F1):** VGG16: FE 0.817, FT 0.853, SC 0.707; ResNet50: FE 0.864, FT 0.857, SC 0.786; MobileNetV2: FE 0.871, FT 0.911, SC 0.770. Cochran's Q: p < 0.001.
4. **Ensemble:** soft voting of the fine-tuned models reaches macro-F1 0.908 (95 % CI 0.818–0.973); with TTA 0.902.
5. **Test-time augmentation** changes macro-F1 of the fine-tuned models by VGG16 +0.000, ResNet50 +0.013, MobileNetV2 +0.011.
6. **Hardest class:** Leaf blight (F1 0.615 for the best model); most frequent confusion: Blast → Leaf blight.
7. **Efficiency:** MobileNetV2 is both the fastest on CPU (34.8 ms/image) and the smallest model (2.3 M parameters, 0.30 GMACs) versus VGG16 (286.7 ms, 14.7 M parameters, 15.35 GMACs).
8. **Calibration:** ECE of the best model = 0.008; lowest ECE among the nine experiments: MobileNetV2-FT (0.008) — note that ECE measures the agreement between confidence and accuracy, not accuracy itself.
9. **Feature space:** silhouette of frozen ImageNet features — VGG16 0.351, ResNet50 0.391, MobileNetV2 0.286.
10. **Data quality:** 17 exact duplicates and 2 label-conflict images were removed; 132 near-duplicate pairs were kept in common CV groups.

## Figures
| File | Title | Caption |
|---|---|---|
| `figures/fig01_class_distribution_raw.png` | Raw class distribution | Number of images per class in the raw Zenodo archives (before cleaning). |
| `figures/fig02_image_properties.png` | Image resolution and orientation audit | A: image resolution per class (log scale). B: share of images stored as landscape pixels before and after EXIF orientation correction. |
| `figures/fig03_duplicates_and_conflicts.jpg` | Near-duplicate groups and label conflicts | Rows 1-5: the largest groups of near-identical photographs (same specimen). Last row(s): identical images carrying different labels, removed from the study. |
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
| `figures/fig18_mcnemar_pvalues.png` | Pairwise McNemar significance tests | Holm-adjusted exact McNemar p-values. Cochran's Q = 85.61 (df = 8, p = 3.61e-15). |
| `figures/fig19_efficiency.png` | Inference latency and accuracy-efficiency trade-off | Median single-image latency on GPU and CPU, and macro-F1 of the fine-tuned models versus CPU latency. |
| `figures/fig20_scorecard.png` | Multi-criteria scorecard | Raw values of quality and cost criteria for every experiment; colour encodes the rank within each column. |
| `figures/fig21_tta_ensemble.png` | TTA and ensemble comparison | Macro-F1 of the fine-tuned models and their soft-voting ensemble, with and without flip test-time augmentation. |
| `figures/fig22_gradcam_models.jpg` | Grad-CAM of the fine-tuned models | Original image and Grad-CAM heat-maps of VGG16, ResNet50 and MobileNetV2 (fine-tuning) for a typical correctly classified image of each class. |
| `figures/fig23_gradcam_techniques.jpg` | Grad-CAM across techniques (MobileNetV2) | How the attention of the same architecture changes between feature extraction, fine-tuning and training from scratch. |
| `figures/fig24_misclassified_examples.jpg` | Misclassified examples | The most confident misclassifications of the best experiment and the regions that drove the wrong prediction. |
| `figures/fig25_confidence_histogram.png` | Confidence of correct vs wrong predictions | Distribution of the top-class probability for correct and incorrect predictions of the best experiment. |
| `figures/fig26_tsne_imagenet_features.png` | t-SNE of ImageNet features | Two-dimensional t-SNE projection of the frozen backbone features; silhouette scores measure class separation. |

### 16.2 Discussion of the research questions
* **RQ1 — Architecture.** With fine-tuning the ranking by macro-F1 is MobileNetV2 (0.911) > ResNet50 (0.857) > VGG16 (0.853). The gap between MobileNetV2-FT and ResNet50-FT is not statistically significant (Holm-adjusted McNemar p = 1.000). The best single experiment overall is MobileNetV2 · Fine-tuning (macro-F1 0.911, 95 % CI 0.824–0.973).
* **RQ2 — Training technique.** Best transfer-learning variant minus training from scratch: VGG16 +0.146, ResNet50 +0.078, MobileNetV2 +0.141 — transfer learning was better for every architecture (significant for 2 of 3). Fine-tuning minus feature extraction: VGG16 +0.037, ResNet50 -0.008, MobileNetV2 +0.040 (significant for 1 of 3).
* **RQ3 — Efficiency.** MobileNetV2 needs 51× fewer MACs, 6.5× fewer parameters and is 8.2× faster on CPU than VGG16. Fine-tuned MobileNetV2 is also the best single model, so it is the clear choice for smartphone / edge deployment.
* **RQ4 — Calibration & explainability.** Mean ECE per technique: Feature extraction 0.034, Fine-tuning 0.014, From scratch 0.051. Grad-CAM (Figures 22–24) shows which regions drive each decision; heat-maps concentrated on lesions, sori or malformed florets support the plausibility of a model, whereas attention on background or image borders indicates shortcut learning.
* **RQ5 — TTA & ensembles.** Flip-TTA changed macro-F1 of the fine-tuned models by VGG16 +0.000, ResNet50 +0.013, MobileNetV2 +0.011; the fine-tuned ensemble reached 0.908 versus 0.911 for the best single model (McNemar p = 1.000).

## Tables
| File | Title |
|---|---|
| `dataset/raw_archives_md5.csv` | Raw archives and MD5 verification |
| `dataset/class_distribution_raw.csv` | Raw class distribution |
| `dataset/image_properties_by_class.csv` | Image properties by class |
| `dataset/dataset_audit_full.csv` | Per-image audit (hashes, status, group) |
| `dataset/near_duplicate_pairs.csv` | Near-duplicate image pairs |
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
| `metrics/misclassified_MobileNetV2-FT.csv` | Misclassified images of the best experiment |
| `metrics/confusion_pairs_all_experiments.csv` | Most frequent confusions across experiments |
| `metrics/hard_examples.csv` | Images misclassified by most experiments |
| `metrics/silhouette_imagenet_features.csv` | Silhouette scores of frozen ImageNet features |