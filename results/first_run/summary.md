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