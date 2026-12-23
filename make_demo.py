"""Copy a small demo set (for the online dashboard) out of the full dataset.

Run once on your laptop after prepare_data.py:   python make_demo.py
Creates demo/pv/... (3 test images + masks per class), demo/field/... (2 farm photos per class)
and the two CSVs the dashboard falls back to when data/ is not present.
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "demo"


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def main(per_class=3, per_field=2, seed=42):
    if OUT.exists():
        shutil.rmtree(OUT)
    pv = pd.read_csv(ROOT / "data" / "pv_split.csv")
    test = pv[pv.split == "test"].groupby("label", group_keys=False).apply(lambda g: g.sample(min(per_class, len(g)), random_state=seed))
    rows = []
    for _, r in test.iterrows():
        d = OUT / "pv" / str(r.label)
        d.mkdir(parents=True, exist_ok=True)
        img, msk = d / Path(r["image"]).name, d / (Path(r["image"]).stem + "_mask.png")
        shutil.copy(r["image"], img)
        shutil.copy(r["mask"], msk)
        rows.append((rel(img), rel(msk), int(r.label), "test"))
    pd.DataFrame(rows, columns=["image", "mask", "label", "split"]).to_csv(OUT / "pv_demo.csv", index=False)
    print(len(rows), "lab test images")

    fcsv = ROOT / "data" / "plantdoc.csv"
    if fcsv.exists():
        fd = pd.read_csv(fcsv).groupby("label", group_keys=False).apply(lambda g: g.sample(min(per_field, len(g)), random_state=seed))
        rows = []
        for i, (_, r) in enumerate(fd.iterrows()):
            d = OUT / "field"
            d.mkdir(parents=True, exist_ok=True)
            dst = d / f"{i:02d}_{r.label}{Path(r['image']).suffix}"
            shutil.copy(r["image"], dst)
            rows.append((rel(dst), int(r.label)))
        pd.DataFrame(rows, columns=["image", "label"]).to_csv(OUT / "plantdoc_demo.csv", index=False)
        print(len(rows), "farm photos")
    print("demo set written to", OUT)


if __name__ == "__main__":
    main()
