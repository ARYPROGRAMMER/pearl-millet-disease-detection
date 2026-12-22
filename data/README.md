# Dataset

The images are not stored in this repository because of their size (about 620 MB).

- **Name:** Image dataset of healthy and pathogen-affected pearl millet leaves with suggested control measures
- **Author:** ACRA
- **Source:** https://doi.org/10.5281/zenodo.17086194
- **Licence:** CC BY 4.0

You do not have to download anything by hand. The notebook downloads the five ZIP files and checks them.

| Class | File on Zenodo | Images | Used after cleaning |
|---|---|---|---|
| Healthy | `PESGL_healthy leaves.zip` | 41 | 24 |
| Blast | `PESGL_PYRISP_ Pyricularia sp..zip` | 106 | 87 |
| Leaf blight | `PESGL_DRECRO_exserohilum rostratum.zip` | 9 | 6 |
| Downy mildew | `PESGL_SCLPGR_Sclerospora graminicola.zip` | 30 | 30 |
| Smut | `PESGL_MOESBU_smut.zip` | 95 | 95 |
| **Total** | | **281** | **242** |

17 exact copies were removed, and also 22 photos of three leaves that were labelled both as blast and as leaf blight.

If you already have the ZIP files, put them in this folder and set these before starting the notebook:

```bash
export PM_DATA_SOURCE=local
export PM_LOCAL_DIR="$PWD/data"
```

The list of images used, with their class, group and fold, is in `results/final_run/dataset/clean_dataset_index.csv`.
