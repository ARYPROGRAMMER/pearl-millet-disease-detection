# Pearl Millet Disease Detection

Identifying pearl millet (bajra) diseases from photographs using VGG16, ResNet50 and MobileNetV2.

This is my 7th semester minor project at IIIT Ranchi.

**Arya Pratap Singh** (2023UG1104), Computer Science and Engineering
**Supervisors:** Dr. Kirti Kumari (Assistant Professor) and Priya Mukherjee (Research Scholar)

![Grad-CAM maps of the three networks](results/final_run/figures/fig22_gradcam_models.jpg)

## About the project

Each photo is classified into one of five classes: healthy, blast, leaf blight, downy mildew or smut.

I compared three networks, each trained in three ways:

- **Feature extraction (FE):** the ImageNet weights are frozen and only a new last layer is trained
- **Fine-tuning (FT):** the last stage of the network is also trained, with a very small learning rate
- **From scratch (SC):** all weights start from random values

This gives 9 models. Each one is tested with 5-fold cross-validation, so there are 45 training runs.

The dataset is small and has many photos of the same plant. If photos of one plant are in both training and testing, the scores come out too high. So photos of the same specimen are found first (perceptual hash and ORB matching) and always kept in the same fold.

## Results

All results are on 242 images of 71 specimens.

| Model | Accuracy | Macro-F1 | MCC |
|---|---|---|---|
| **VGG16-FT** | **0.979** | **0.880** | **0.970** |
| MobileNetV2-FE | 0.971 | 0.830 | 0.958 |
| ResNet50-FE | 0.967 | 0.829 | 0.952 |
| ResNet50-FT | 0.967 | 0.826 | 0.952 |
| VGG16-FE | 0.938 | 0.805 | 0.911 |
| MobileNetV2-FT | 0.971 | 0.789 | 0.958 |
| MobileNetV2-SC | 0.839 | 0.665 | 0.766 |
| ResNet50-SC | 0.777 | 0.658 | 0.696 |
| VGG16-SC | 0.640 | 0.542 | 0.517 |

- Fine-tuned VGG16 has the highest scores, but the three fine-tuned networks are not significantly different (McNemar test, p = 1.000).
- Transfer learning is clearly better than training from scratch for all three networks (p < 0.001).
- MobileNetV2 is the best choice for a phone. It makes only two more errors than VGG16, needs about 51 times fewer computations and is 3.2 times faster on a CPU.

![Confusion matrices of the nine models](results/final_run/figures/fig13_confusion_matrices.png)

### Limitations

- Leaf blight has only 6 images of 3 specimens, and no model found more than 2 of them. The results for this class are not reliable.
- All images come from one source, and there was no external test set.
- With a different division into folds, ResNet50 came first ([results/extra_split](results/extra_split)). So the order of the three networks is not fixed.

## Folders

```
notebooks/
  pearl_millet_final.ipynb   final code with outputs (use this one)
  first_run.ipynb            first version, kept only for comparison
scripts/
  compare_runs.py            compares the first run with the final run
results/
  final_run/                 figures, metrics and predictions used in the report
  first_run/                 results of the first version
  extra_split/               the same models trained on another set of folds
  first_vs_final_run.csv     output of compare_runs.py
data/                        where to get the dataset
papers/                      related papers
```

### Why there are two runs

The first run used only the perceptual hash, which misses photos taken after the camera has moved. 154 of the 242 images still had a photo of the same specimen in another fold. For the final run I added ORB matching and trained all the models again. The models trained from scratch dropped by 6 to 25 percentage points, while the pretrained ones changed very little.

## Dataset

The images are not included because they are about 620 MB. The notebook downloads them automatically from Zenodo: [10.5281/zenodo.17086194](https://doi.org/10.5281/zenodo.17086194). More details are in [data/README.md](data/README.md).

## How to run

### Google Colab

1. Open [pearl_millet_final.ipynb in Colab](https://colab.research.google.com/github/ARYPROGRAMMER/pearl-millet-disease-detection/blob/master/notebooks/pearl_millet_final.ipynb).
2. Select a GPU in *Runtime > Change runtime type*.
3. Click *Run all*.

### On your own computer

TensorFlow uses the GPU only on Linux or WSL 2. On a laptop with an RTX 3050 (4 GB), training took 42.5 minutes.

```bash
git clone https://github.com/ARYPROGRAMMER/pearl-millet-disease-detection.git
cd pearl-millet-disease-detection
pip install -r requirements.txt

export PM_WORK_DIR="$PWD/work"     # downloads, models and new results are saved here
export PM_GPU_MEM_MB=3700          # only needed for a 4 GB GPU
jupyter notebook notebooks/pearl_millet_final.ipynb
```

For an NVIDIA GPU, install TensorFlow with `pip install "tensorflow[and-cuda]==2.21.0"`.

To compare the two runs without any training:

```bash
python scripts/compare_runs.py
```

In the saved notebook, the training cell shows "loaded from cache". Training had stopped once because the GPU ran out of memory, and the finished folds were loaded again from disk. Small differences are normal on another computer.

## Credits

- **Dataset:** ACRA, *Image dataset of healthy and pathogen-affected pearl millet leaves with suggested control measures*, Zenodo, 2025, licence CC BY 4.0. Some figures here show images from it, and the control measure PDFs in the results folders are also from it.
- **Pretrained weights:** ImageNet weights from Keras Applications.
