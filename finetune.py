"""Fine-tune a trained model on field photos (PlantDoc) while keeping BG-Suppress on lab photos.

Every training step uses a MIXED batch:
  * 16 PlantVillage lab photos  -> cross-entropy, and in bgsuppress mode also the random
                                   background swap + off-leaf attention loss (they have masks)
  * 16 PlantDoc field photos    -> cross-entropy only (no masks exist for them)

PlantDoc (744 tomato photos) is split ONCE, stratified, seed 42:
  70% train  /  10% val (picks the best epoch)  /  20% test (touched only at the very end)
The split is saved to data/plantdoc_ft_split.csv so every run uses the same photos.

Your original models in runs/ are only READ. New models go to runs_finetune/,
results to results/finetune/.

Usage:  python finetune.py --model resnet50 --mode bgsuppress
        python finetune.py --all            (all 6 runs, then the summary table)
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from config import FIELD_CLASSES, IMG_SIZE, NUM_CLASSES, SEED
from data import PlantDoc, PlantVillage, normalize
from evaluate import boot_ci, eval_lab
from models import CamModel, grad_cam, off_leaf_loss

ROOT = Path(__file__).parent
ARCHS = ["resnet50", "efficientnet_b0", "vit_small"]
MODES = ["baseline", "bgsuppress"]
SPLIT_CSV = ROOT / "data" / "plantdoc_ft_split.csv"


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_split():
    if SPLIT_CSV.exists():
        return pd.read_csv(SPLIT_CSV)
    df = pd.read_csv(ROOT / "data" / "plantdoc.csv")
    tr, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    va, te = train_test_split(rest, test_size=2 / 3, stratify=rest.label, random_state=SEED)
    df = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")], ignore_index=True)
    df.to_csv(SPLIT_CSV, index=False)
    return df


class FieldTrain(Dataset):
    """PlantDoc training photos with field-style augmentation (no masks)."""

    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.t = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                             v2.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0), antialias=True),
                             v2.RandomHorizontalFlip(), v2.RandomRotation(15),
                             v2.ColorJitter(0.3, 0.3, 0.3, 0.02)])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return normalize(self.t(Image.open(r["image"]).convert("RGB"))), int(r["label"])


def subset_csv(df, split, path):
    df[df.split == split][["image", "label"]].to_csv(path, index=False)
    return path


def forever(loader):
    while True:
        for b in loader:
            yield b


@torch.no_grad()
def field_eval(model, loader, device):
    keep = torch.full((NUM_CLASSES,), float("-inf"), device=device)
    keep[FIELD_CLASSES] = 0
    ys, ps = [], []
    for x, y in loader:
        out = model(x.to(device)).float() + keep
        ys.append(y); ps.append(out.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y, p


def score(y, p):
    acc = (y == p)
    lo, hi = boot_ci(acc)
    return {"acc": acc.mean() * 100, "acc_lo": lo * 100, "acc_hi": hi * 100,
            "f1": f1_score(y, p, average="macro", labels=FIELD_CLASSES) * 100}


def load(path, arch, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CamModel(arch, pretrained=False).to(device)
    m.load_state_dict(ck["model"])
    return m


def lab_check(model, device, workers):
    """Lab test accuracy, LFS and shortcut gap after fine-tuning (did it forget? is BG-Suppress kept?)."""
    model.eval()
    tl = DataLoader(PlantVillage(ROOT / "data" / "pv_split.csv", "test"), 32, shuffle=False, num_workers=workers)
    r = eval_lab(model, tl, device)
    acc = (r["orig"] == r["y"]).mean() * 100
    mixed = (r["mixed"] == r["y"]).mean() * 100
    return {"lab_acc": acc, "lab_lfs": float(r["lfs"].mean()), "lab_gap": acc - mixed}


def run(arch, mode, a, device):
    seed_all(SEED)
    df = make_split()
    out_dir = ROOT / "runs_finetune" / f"{arch}_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "data"
    val_csv = subset_csv(df, "val", tmp / "_pd_val.csv")
    test_csv = subset_csv(df, "test", tmp / "_pd_test.csv")

    use_bgs = mode == "bgsuppress"
    pv = PlantVillage(ROOT / "data" / "pv_split.csv", "train", train=True, bg_rand_p=0.8 if use_bgs else 0.0)
    kw = dict(num_workers=a.workers, pin_memory=False, persistent_workers=a.workers > 0, drop_last=True)
    pv_it = forever(DataLoader(pv, a.half, shuffle=True, **kw))
    fd_it = forever(DataLoader(FieldTrain(df[df.split == "train"]), a.half, shuffle=True, **kw))
    vl = DataLoader(PlantDoc(val_csv), 64, shuffle=False, num_workers=0)
    tl = DataLoader(PlantDoc(test_csv), 64, shuffle=False, num_workers=0)

    src = ROOT / "runs" / f"{arch}_{mode}" / "best.pt"
    model = load(src, arch, device)

    # BEFORE fine-tuning, on the same held-out test photos
    model.eval()
    before = score(*field_eval(model, tl, device))

    base_lr = {"vit_small": 1e-4}.get(arch, 2e-4) * a.lr_scale
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.05)
    total, warm = a.epochs * a.steps, a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = device.type == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16

    best_f1, best_ep = -1.0, -1
    print(f"\n=== {arch} {mode}: lr {base_lr:g}, {a.epochs} epochs x {a.steps} steps, batch {a.half} lab + {a.half} field")
    print(f"    before fine-tuning, held-out field test: acc {before['acc']:.1f}%  F1 {before['f1']:.1f}")
    for ep in range(a.epochs):
        model.train()
        t0, s_ce, s_att, n = time.time(), 0.0, 0.0, 0
        for step in range(a.steps):
            xl, ml, yl = next(pv_it)
            xf, yf = next(fd_it)
            x = torch.cat([xl, xf]).to(device)
            y = torch.cat([yl, yf]).to(device)
            ml = ml.to(device)
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                out = model(x)
                ce = F.cross_entropy(out.float(), y, label_smoothing=0.1)
            if use_bgs:
                cam = grad_cam(model, out.float(), y, create_graph=True)
                att = off_leaf_loss(cam[:len(yl)], ml)      # only lab photos have leaf masks
            else:
                att = torch.zeros((), device=device)
            loss = ce + a.lam * att
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            s_ce += ce.item(); s_att += att.item(); n += 1
            if ep == 0 and step == 19:
                per = (time.time() - t0) / 20
                print(f"    ~{per * a.steps:.0f}s per epoch -> ~{per * a.steps * a.epochs / 60:.0f} min for this run")
        model.eval()
        vy, vp = field_eval(model, vl, device)
        vf1 = f1_score(vy, vp, average="macro", labels=FIELD_CLASSES) * 100
        flag = ""
        if vf1 > best_f1:
            best_f1, best_ep = vf1, ep + 1
            torch.save({"model": model.state_dict(), "name": arch, "mode": mode + "_ft", "epoch": ep, "val_f1": vf1},
                       out_dir / "best.pt")
            flag = "  *best"
        print(f"    ep {ep + 1:2d}/{a.epochs}  ce {s_ce / n:.3f}  att {s_att / n:.3f}  field-val F1 {vf1:.1f}  "
              f"{time.time() - t0:.0f}s{flag}")

    model = load(out_dir / "best.pt", arch, device)
    model.eval()
    after = score(*field_eval(model, tl, device))
    row = {"model": arch, "mode": mode, "best_epoch": best_ep, "test_n": int((df.split == "test").sum()),
           "field_acc_before": before["acc"], "field_acc_after": after["acc"],
           "after_ci_lo": after["acc_lo"], "after_ci_hi": after["acc_hi"],
           "field_f1_before": before["f1"], "field_f1_after": after["f1"]}
    if not a.skip_lab:
        row.update(lab_check(model, device, a.workers))
    (out_dir / "result.json").write_text(json.dumps(row, indent=1, default=float))
    print(f"    AFTER: field acc {before['acc']:.1f}% -> {after['acc']:.1f}% "
          f"(95% CI {after['acc_lo']:.1f}-{after['acc_hi']:.1f}), F1 {before['f1']:.1f} -> {after['f1']:.1f}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ARCHS)
    ap.add_argument("--mode", choices=MODES, default="bgsuppress")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=100, help="mixed batches per epoch")
    ap.add_argument("--half", type=int, default=16, help="lab photos and field photos per batch (each)")
    ap.add_argument("--lr-scale", type=float, default=0.2, help="fraction of the original learning rate")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-lab", action="store_true", help="skip the lab re-check (faster)")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    jobs = [(m, d) for m in ARCHS for d in MODES] if a.all else [(a.model, a.mode)]
    if not a.all and not a.model:
        ap.error("give --model or --all")
    rows = []
    for arch, mode in jobs:
        rows.append(run(arch, mode, a, device))
        out = ROOT / "results" / "finetune"
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).round(3).to_csv(out / "summary.csv", index=False)
    print("\n=== SUMMARY (results/finetune/summary.csv) ===")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
