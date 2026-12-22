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