"""Compare the first run and the final run on the same 242 images.

Run from the main folder of the repository:
    python scripts/compare_runs.py
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIRST, FINAL = RESULTS / "first_run", RESULTS / "final_run"

new = pd.read_csv(FINAL / "dataset/clean_dataset_index.csv").set_index("file")
old = pd.read_csv(FIRST / "dataset/clean_dataset_index.csv").set_index("file")
images = new.index
assert images.isin(old.index).all()

# how many images had a photo of the same specimen in another fold of the first run
shared = old.loc[images, "cv_test_fold"].groupby(new.group).transform("nunique") > 1
print(f"{len(images)} images, {new.group.nunique()} specimens")
print(f"First run: {int(shared.sum())} images had the same specimen in another fold")
assert (new.groupby("group").cv_test_fold.nunique() == 1).all()   # never in the final run

rows = []
for net in ("VGG16", "ResNet50", "MobileNetV2"):
    for tech in ("FE", "FT", "SC"):
        row = {"model": f"{net}-{tech}"}
        for name, folder in (("first", FIRST), ("final", FINAL)):
            p = pd.read_csv(folder / f"predictions/oof_predictions_{net}-{tech}.csv").set_index("file").loc[images]
            assert (p.true_class == new.class_name).all()
            blight = p.true_class == "Leaf blight"
            row[f"accuracy_{name}"] = accuracy_score(p.true_class, p.pred_class)
            row[f"macro_f1_{name}"] = f1_score(p.true_class, p.pred_class, average="macro")
            row[f"leaf_blight_found_{name}"] = int((p.pred_class[blight] == "Leaf blight").sum())
        rows.append(row)

table = pd.DataFrame(rows).round(4)
print(table.to_string(index=False))
table.to_csv(RESULTS / "first_vs_final_run.csv", index=False)
