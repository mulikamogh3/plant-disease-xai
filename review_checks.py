"""Reviewer checks: do the paper's claims survive harder tests?

Runs on the 6 trained models (runs/ by default) and the PlantVillage test set (2,724 images).
Your original models and results are only READ. Everything goes to results/review_checks/.

  Test A  Attention <-> behaviour   Do images with more background attention (low LFS) change their
                                     prediction more often when the background is swapped?
  Test B  Grad-CAM deletion test     Deleting the hottest Grad-CAM pixels should hurt far more than
                                     deleting the same amount of another image's hot region, or the
                                     coldest pixels. If so, the heatmaps show what the model uses.
  Test C  Mask-edge controls         Is the shortcut caused by the background itself, or by the
                                     artificial leaf edge / leftover leaf pixels the mask leaves?
            C1 background-only with the mask grown by 7 and 15 px (removes leftover leaf/lesion pixels)
            C2 swap with a SAME-class background (same compositing edge, no class clue)
            C3 different-class swap keeping a 7 px ring of the image's own background around the leaf
  Test D  Field per-class recall     PlantDoc (744 images), recall per class with 95% bootstrap CIs.
  Figure  examples.png               original / leaf removed / grown mask / Mixed-Rand / same-class swap,
                                     for random images and for the smallest masks (likely mask failures).

Usage:  python review_checks.py                 (all 6 models, ~15-30 min on the GPU)
        python review_checks.py --runs runs_finetune --out results/review_checks_finetuned
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import FIELD_CLASSES, IMG_SIZE, NUM_CLASSES, SEED, SHORT_NAMES
from data import PlantDoc, PlantVillage, background_only, denormalize, mixed_rand
from evaluate import boot_ci
from models import CamModel, grad_cam, lesion_focus_score

ROOT = Path(__file__).parent
ARCHS = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "vit_small": "ViT-S/16"}
MODES = {"baseline": "Normal", "bgsuppress": "BG-Suppress"}
FRACS = [0.1, 0.2, 0.3, 0.5]


def grow(m, r):
    """Grow (dilate) a 0/1 mask by r pixels."""
    return F.max_pool2d(m, 2 * r + 1, stride=1, padding=r)


def same_class_swap(xn, m, labels, gen):
    """Like mixed_rand, but the donor is a DIFFERENT image of the SAME class (control)."""
    b = xn.shape[0]
    perm = torch.arange(b)
    for i in range(b):
        c = ((labels == labels[i]) & (torch.arange(b) != i)).nonzero().flatten()
        if len(c):
            perm[i] = c[torch.randint(len(c), (1,), generator=gen)].item()
    dx, dm = xn[perm], m[perm]
    area = (1 - dm).sum(dim=(2, 3), keepdim=True).clamp_min(1)
    mean = (dx * (1 - dm)).sum(dim=(2, 3), keepdim=True) / area
    bg = dx * (1 - dm) + mean * dm
    return xn * m + bg * (1 - m), (perm != torch.arange(b))


def load(path, arch, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = CamModel(arch, pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def run_model(model, loader, device, n_del):
    gen = torch.Generator().manual_seed(SEED)
    rows, dele, seen = [], [], 0
    for x, m, y in loader:
        x, m = x.to(device), m.to(device)
        yc = y
        m7, m15 = grow(m, 7), grow(m, 15)
        with torch.no_grad():
            p = lambda z: model(z).argmax(1).cpu()
            bg0, bg7, bg15 = p(background_only(x, m)), p(background_only(x, m7)), p(background_only(x, m15))
            mix = p(mixed_rand(x, m, yc, gen))
            mix_ring = p(mixed_rand(x, m7, yc, gen))
            xs, swapped = same_class_swap(x, m, yc, gen)
            same = p(xs)
        with torch.enable_grad():
            out = model(x)
            pred = out.argmax(1)
            cam = grad_cam(model, out.float(), pred)
        lfs, c = lesion_focus_score(cam.detach(), m, (IMG_SIZE, IMG_SIZE))
        prob0 = out.detach().float().softmax(1).gather(1, pred[:, None])[:, 0]
        for i in range(len(y)):
            rows.append({"y": int(y[i]), "orig": int(pred[i]), "lfs": float(lfs[i]), "area": float(m[i].mean()),
                         "bg0": int(bg0[i]), "bg7": int(bg7[i]), "bg15": int(bg15[i]), "mixed": int(mix[i]),
                         "mixed_ring": int(mix_ring[i]), "same": int(same[i]), "same_ok": bool(swapped[i])})
        # Test B on the first n_del images
        if seen < n_del:
            k = min(len(y), n_del - seen)
            xb, cb, pb, p0 = x[:k], c[:k].detach(), pred[:k], prob0[:k]
            other = cb.roll(1, dims=0)                      # another image's heatmap = a realistic "random" region
            with torch.no_grad():
                for f in FRACS:
                    for kind, score in (("top", cb), ("other_image", other), ("bottom", -cb)):
                        flat = score.flatten(1)
                        n = int(round(f * flat.shape[1]))     # exactly f of the pixels, ties broken by order
                        top_idx = flat.argsort(dim=1, descending=True)[:, :n]
                        dm = torch.zeros_like(flat).scatter_(1, top_idx, 1.0).view_as(score)[:, None]
                        o = model(xb * (1 - dm)).float().softmax(1)
                        pk = o.gather(1, pb[:, None])[:, 0]
                        for j in range(k):
                            dele.append({"frac": f, "kind": kind, "prob_drop": float(p0[j] - pk[j]),
                                         "kept": bool(o[j].argmax() == pb[j])})
            seen += k
        model.zero_grad(set_to_none=True)
    return pd.DataFrame(rows), pd.DataFrame(dele)


@torch.no_grad()
def field_recall(model, loader, device):
    keep = torch.full((NUM_CLASSES,), float("-inf"), device=device)
    keep[FIELD_CLASSES] = 0
    ys, ps = [], []
    for x, y in loader:
        ys.append(y); ps.append((model(x.to(device)).float() + keep).argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    out = []
    for c in FIELD_CLASSES:
        sel = y == c
        if sel.sum() == 0:
            continue
        ok = (p[sel] == c)
        lo, hi = boot_ci(ok)
        out.append({"class": SHORT_NAMES[c], "n": int(sel.sum()), "recall": ok.mean() * 100,
                    "ci_lo": lo * 100, "ci_hi": hi * 100})
    return out


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def examples_figure(ds, out_path, n_rand=3, n_small=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    areas = []
    for i in range(len(ds)):
        _, m, _ = ds[i]
        areas.append(float(m.mean()))
    areas = np.array(areas)
    rng = np.random.default_rng(SEED)
    idx = list(rng.choice(len(ds), n_rand, replace=False)) + list(np.argsort(areas)[:n_small])
    items = [ds[i] for i in idx]
    x = torch.stack([t[0] for t in items]); m = torch.stack([t[1] for t in items])
    y = torch.tensor([t[2] for t in items])
    # donors from the whole test set so every swap is real
    gen = torch.Generator().manual_seed(SEED)
    donors = [ds[int(i)] for i in rng.choice(len(ds), 40, replace=False)]
    dx = torch.cat([x, torch.stack([d[0] for d in donors])]); dm = torch.cat([m, torch.stack([d[1] for d in donors])])
    dy = torch.cat([y, torch.tensor([d[2] for d in donors])])
    mix = mixed_rand(dx, dm, dy, gen)[:len(idx)]
    same, _ = same_class_swap(dx, dm, dy, gen)
    same = same[:len(idx)]
    cols = [("Original", x), ("Leaf removed", background_only(x, m)), ("Mask grown 15 px", background_only(x, grow(m, 15))),
            ("Mixed-Rand (other class)", mix), ("Same-class swap", same)]
    fig, ax = plt.subplots(len(idx), len(cols), figsize=(2.6 * len(cols), 2.6 * len(idx)))
    for r in range(len(idx)):
        for c, (name, t) in enumerate(cols):
            img = denormalize(t[r]).clamp(0, 1).permute(1, 2, 0).numpy()
            ax[r, c].imshow(img); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(name, fontsize=10)
        tag = "random" if r < n_rand else "smallest mask"
        ax[r, 0].set_ylabel(f"{SHORT_NAMES[int(y[r])]}\n({tag}, leaf {areas[idx[r]] * 100:.0f}%)", fontsize=8)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/review_checks")
    ap.add_argument("--n-del", type=int, default=512, help="images used for the deletion test")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | models from {a.runs} | results to {a.out}")

    test = PlantVillage(ROOT / "data" / "pv_split.csv", "test")
    tl = DataLoader(test, a.batch, shuffle=False, num_workers=a.workers)
    fcsv = ROOT / "data" / "plantdoc.csv"
    fl = DataLoader(PlantDoc(fcsv), 64, shuffle=False, num_workers=0) if fcsv.exists() else None

    A, B, C, D = [], [], [], []
    for arch, aname in ARCHS.items():
        for mode, mname in MODES.items():
            ck = ROOT / a.runs / f"{arch}_{mode}" / "best.pt"
            if not ck.exists():
                print("missing", ck); continue
            print(f"\n=== {aname} {mname}")
            model = load(ck, arch, device)
            df, de = run_model(model, tl, device, a.n_del)
            df.to_csv(out / f"per_image_{arch}_{mode}.csv", index=False)
            acc = lambda col: (df[col] == df.y).mean() * 100
            lab = acc("orig")
            flip = (df.mixed != df.orig)
            # Test A
            q = pd.qcut(df.lfs.rank(method="first"), 4, labels=["Q1 lowest LFS", "Q2", "Q3", "Q4 highest LFS"])
            fr = flip.groupby(q, observed=True).mean() * 100
            A.append({"model": aname, "mode": mname, "spearman_LFS_vs_flip": round(spearman(df.lfs, flip.astype(float)), 3),
                      **{f"flip%_{k}": round(v, 1) for k, v in fr.items()}, "flip%_all": round(flip.mean() * 100, 1)})
            # Test C
            sm = df[df.same_ok]
            C.append({"model": aname, "mode": mname, "lab_acc": round(lab, 2),
                      "bgonly_acc": round(acc("bg0"), 1), "bgonly_grow7": round(acc("bg7"), 1), "bgonly_grow15": round(acc("bg15"), 1),
                      "gap_diff_class": round(lab - acc("mixed"), 2),
                      "gap_diff_class_ring7": round(lab - acc("mixed_ring"), 2),
                      "gap_same_class": round((sm.orig == sm.y).mean() * 100 - (sm.same == sm.y).mean() * 100, 2)})
            # Test B
            g = de.groupby(["frac", "kind"]).agg(prob_drop=("prob_drop", "mean"), kept=("kept", "mean")).reset_index()
            for r in g.itertuples():
                B.append({"model": aname, "mode": mname, "deleted_%": int(r.frac * 100), "region": r.kind,
                          "mean_prob_drop": round(r.prob_drop, 3), "prediction_kept_%": round(r.kept * 100, 1)})
            # Test D
            if fl is not None:
                for r in field_recall(model, fl, device):
                    D.append({"model": aname, "mode": mname, **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}})
            print(f"    lab {lab:.2f}%  bg-only {acc('bg0'):.1f}% -> grown15 {acc('bg15'):.1f}%  "
                  f"gap diff {lab - acc('mixed'):.2f} / same-class {C[-1]['gap_same_class']:.2f}  "
                  f"LFS-flip rho {A[-1]['spearman_LFS_vs_flip']}")
            del model; torch.cuda.empty_cache()

    pd.set_option("display.width", 250, "display.max_columns", 30)
    tA, tB, tC, tD = map(pd.DataFrame, (A, B, C, D))
    tA.to_csv(out / "A_attention_vs_behaviour.csv", index=False)
    tB.to_csv(out / "B_deletion_test.csv", index=False)
    tC.to_csv(out / "C_mask_edge_controls.csv", index=False)
    tD.to_csv(out / "D_field_per_class_recall.csv", index=False)
    try:
        examples_figure(test, out / "examples.png")
    except Exception as e:      # the figure is optional
        print("figure skipped:", e)

    lines = ["TEST A  Attention vs behaviour (does low LFS predict a flip under Mixed-Rand?)",
             "        Expect: a NEGATIVE Spearman rho and higher flip% in the lowest-LFS quarter.", tA.to_string(index=False),
             "", "TEST B  Grad-CAM deletion (prob drop when deleting the hottest pixels vs another image's hot region vs coldest)",
             "        Expect: 'top' drops much more than 'other_image' and 'bottom' -> the heatmap is faithful.",
             tB.pivot_table(index=["model", "mode", "deleted_%"], columns="region", values="mean_prob_drop").round(3).to_string(),
             "", "TEST C  Mask-edge controls",
             "        Expect: bgonly_grow15 stays above 10% chance (background really informative);",
             "        gap_same_class near 0 while gap_diff_class is large (the class clue is in the background, not the edge);",
             "        gap_diff_class_ring7 close to gap_diff_class (not caused by the paste edge).", tC.to_string(index=False),
             "", "TEST D  PlantDoc per-class recall (95% bootstrap CI)", tD.to_string(index=False)]
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved in {a.out}: report.txt, A/B/C/D csv files, per_image_*.csv, examples.png")


if __name__ == "__main__":
    main()
