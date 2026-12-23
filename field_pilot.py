"""Field pilot: run all 6 models (3 architectures x baseline/BG-Suppress) on the Kolhapur farm photos.

Run from the project folder with the venv active:
    python field_pilot.py

What it measures
  Part 1 - ALL leaf/plant photos (661):
      prediction + confidence for every model, how often baseline and BG-Suppress agree,
      which classes the models predict, and
      ACCURACY against expert labels, for every photo whose `label_disease` column in
      inventory_and_labels.csv has been filled in by the expert (empty until then).
      Agreement with the AI draft labels is also reported, but that is NOT accuracy.
  Part 2 - young-plant close-ups on soil / mulch (F03, F04):
      the background is soil and silver mulch, so a green-plant mask is reliable here.
      Plant Focus Score = share of Grad-CAM attention on the plant (same maths as LFS).
      Healthy rate = % predicted "Healthy" (provisional: these plants look healthy,
      expert still to confirm).
Outputs go to results/field_pilot/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, SHORT_NAMES
from models import CamModel, grad_cam, lesion_focus_score

ROOT = Path(__file__).parent
FIELD = Path(r"D:\Field_visit_pics\_processed")
ARCHS = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "vit_small": "ViT-S/16"}
MODES = {"baseline": "Normal", "bgsuppress": "BG-Suppress"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
HEALTHY = SHORT_NAMES.index("Healthy")


def to_class(s):
    """Map a written label (expert or draft) to a class index, or None if it is not one of the 10."""
    if not isinstance(s, str) or not s.strip():
        return None
    t = s.strip().lower()
    alias = {"yellow leaf curl virus": "yellow leaf curl", "tylcv": "yellow leaf curl",
             "septoria leaf spot": "septoria", "two-spotted spider mite": "spider mites",
             "spider mite": "spider mites", "mosaic": "mosaic virus", "leaf mould": "leaf mold"}
    t = alias.get(t, t)
    for i, n in enumerate(SHORT_NAMES):
        if t == n.lower():
            return i
    return None


def center_224(img):
    """Short side to 256, centre crop 224 - the same as the app and the test pipeline."""
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - IMG_SIZE) // 2, (h - IMG_SIZE) // 2
    return img.crop((l, t, l + IMG_SIZE, t + IMG_SIZE))


def box_mean(a, k=5):
    """k x k moving average (smooths the mask without needing OpenCV)."""
    p = k // 2
    a = np.pad(a, p, mode="edge")
    c = a.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def plant_mask(rgb):
    """Green-vegetation mask (ExG). Only used on young plants on soil/mulch, where it is reliable."""
    r, g, b = [rgb[..., i].astype(np.int16) for i in range(3)]
    m = ((2 * g - r - b) > 20).astype(np.float32)
    return (box_mean(m, 5) > 0.5).astype(np.float32)


def load(paths):
    xs, ms = [], []
    for p in paths:
        rgb = np.asarray(center_224(Image.open(p).convert("RGB")))
        ms.append(plant_mask(rgb))
        xs.append(rgb.astype(np.float32) / 255.0)
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2)
    return (x - MEAN) / STD, torch.from_numpy(np.stack(ms))[:, None]


def run_model(model, paths, bs=16):
    rows = []
    for i in range(0, len(paths), bs):
        chunk = paths[i:i + bs]
        x, m = load(chunk)
        x, m = x.to(DEVICE), m.to(DEVICE)
        with torch.enable_grad():
            logits = model(x)
            prob = logits.float().softmax(1)
            pred = prob.argmax(1)
            cam = grad_cam(model, logits, pred)
        pfs, _ = lesion_focus_score(cam.detach(), m, (IMG_SIZE, IMG_SIZE))
        top2 = prob.topk(2, dim=1)
        for j, p in enumerate(chunk):
            rows.append({"image": p.name, "pred": SHORT_NAMES[pred[j].item()],
                         "pred_idx": pred[j].item(), "conf": round(prob[j, pred[j]].item() * 100, 1),
                         "second": SHORT_NAMES[top2.indices[j, 1].item()],
                         "p_healthy": round(prob[j, HEALTHY].item() * 100, 1),
                         "plant_frac": round(m[j].mean().item(), 3),
                         "plant_focus": round(pfs[j].item(), 3)})
        model.zero_grad(set_to_none=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default=str(FIELD), help="the _processed folder")
    ap.add_argument("--runs", default="runs", help="runs (original) or runs_finetune (fine-tuned)")
    ap.add_argument("--out", default="results/field_pilot", help="where to save the results")
    a = ap.parse_args()
    field = Path(a.field)
    inv = pd.read_csv(field / "inventory_and_labels.csv")
    imgdir = field / "Field_visit_pics_processed"

    # Part 1 set: every leaf/plant photo listed in the inventory
    byname = {p.name: p for p in (imgdir / "leaf_plant").rglob("*.jpg")}
    leaf = inv[inv["category"].astype(str).str.contains("leaf", case=False)]
    leaf = leaf[leaf["new_name"].isin(byname)]
    p1 = [byname[n] for n in leaf["new_name"]]
    # Part 2 set: young-plant close-ups
    p2 = sorted((imgdir / "closeups" / "young_plants").rglob("*.jpg"))
    print(f"Models from: {a.runs} | Device: {DEVICE} | leaf/plant photos: {len(p1)} | young-plant close-ups: {len(p2)}")

    expert = {r.new_name: to_class(r.label_disease) for r in leaf.itertuples()} if "label_disease" in leaf else {}
    draft = {r.new_name: to_class(getattr(r, "draft_label_AI", None)) for r in leaf.itertuples()}
    farm = dict(zip(inv["new_name"], inv["farm"]))

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    per, summ = [], []
    for arch, aname in ARCHS.items():
        preds = {}
        for mode, mname in MODES.items():
            ck_path = ROOT / a.runs / f"{arch}_{mode}" / "best.pt"
            if not ck_path.exists():
                print("missing", ck_path)
                continue
            ck = torch.load(ck_path, map_location=DEVICE, weights_only=False)
            model = CamModel(arch, pretrained=False).to(DEVICE)
            model.load_state_dict(ck["model"])
            model.eval()
            r1 = pd.DataFrame(run_model(model, p1)); r1["set"] = "all_leaf_plant"
            r2 = pd.DataFrame(run_model(model, p2)); r2["set"] = "young_plants"
            for r in (r1, r2):
                r["model"], r["mode"] = aname, mname
            per += [r1, r2]
            preds[mode] = r1.set_index("image")["pred_idx"]

            ex = r1[r1["image"].map(lambda n: expert.get(n) is not None)]
            dr = r1[r1["image"].map(lambda n: draft.get(n) is not None)]
            counts = r1["pred"].value_counts()
            summ.append({
                "model": aname, "mode": mname,
                "n_all": len(r1),
                "mean_conf_all": round(r1["conf"].mean(), 1),
                "top_predicted": ", ".join(f"{k} {v}" for k, v in counts.head(4).items()),
                "n_classes_used": int((counts > 0).sum()),
                "n_expert_labelled": len(ex),
                "ACCURACY_vs_expert_%": round((ex["pred_idx"] == ex["image"].map(expert)).mean() * 100, 1) if len(ex) else None,
                "agree_with_AI_draft_%(not accuracy)": round((dr["pred_idx"] == dr["image"].map(draft)).mean() * 100, 1) if len(dr) else None,
                "young_n": len(r2),
                "young_healthy_rate_%": round((r2["pred_idx"] == HEALTHY).mean() * 100, 1) if len(r2) else None,
                "young_plant_focus": round(r2["plant_focus"].mean(), 3) if len(r2) else None,
                "young_plant_area": round(r2["plant_frac"].mean(), 3) if len(r2) else None,
                "young_focus_below_area_%": round((r2["plant_focus"] < r2["plant_frac"]).mean() * 100, 1) if len(r2) else None,
            })
        if len(preds) == 2:
            agree = (preds["baseline"] == preds["bgsuppress"]).mean() * 100
            for s in summ[-2:]:
                s["baseline_vs_bgs_agree_%"] = round(agree, 1)

    per = pd.concat(per, ignore_index=True)
    per["farm"] = per["image"].map(farm).fillna(per["image"].str[:3])
    per.to_csv(out / "per_image.csv", index=False)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"\n=== SUMMARY (also saved to {a.out}/summary.csv) ===")
    print(summ.T.to_string())
    print("\nPlant focus: share of Grad-CAM on the green plant (1 = all on the plant).")
    print("young_plant_area = how much of the photo is plant; focus below that = worse than random.")
    print("ACCURACY appears only after the expert fills label_disease in inventory_and_labels.csv.")


if __name__ == "__main__":
    main()
