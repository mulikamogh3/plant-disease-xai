"""Find the clearest Kolhapur examples for the poster and save print-quality figures.

For every Kolhapur photo, runs ResNet-50 Normal and ResNet-50 BG-Suppress, makes their Grad-CAM,
and measures plant focus (share of attention on the green plant; reliable where soil or mulch
is visible). Keeps photos where Normal looks OFF the plant and BG-Suppress looks ON it, and saves
clean 3-panel figures (photo | Normal | BG-Suppress) in high resolution, plus a contact sheet.

Only READS your models and photos. Output: results/poster_figures/

Usage:  python make_poster_figures.py                      (lab-trained models from runs/)
        python make_poster_figures.py --runs runs_finetune  (fine-tuned models)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from config import IMAGENET_MEAN, IMAGENET_STD, SHORT_NAMES
from models import CamModel, grad_cam

ROOT = Path(__file__).parent
FIELD = Path(r"D:\Field_visit_pics\_processed\Field_visit_pics_processed")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
JET = matplotlib.colormaps["jet"]


def crop(img, short, out):
    w, h = img.size
    s = short / min(w, h)
    img = img.resize((max(out, round(w * s)), max(out, round(h * s))), Image.LANCZOS)
    w, h = img.size
    l, t = (w - out) // 2, (h - out) // 2
    return img.crop((l, t, l + out, t + out))


def plant_mask(rgb):
    r, g, b = [rgb[..., i].astype(np.int16) for i in range(3)]
    m = ((2 * g - r - b) > 20).astype(np.float32)
    k = 5; p = k // 2
    a = np.pad(m, p, mode="edge").cumsum(0).cumsum(1)
    a = np.pad(a, ((1, 0), (1, 0)))
    return ((a[k:, k:] - a[:-k, k:] - a[k:, :-k] + a[:-k, :-k]) / (k * k) > 0.5).astype(np.float32)


def load(path, arch):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = CamModel(arch, pretrained=False).to(DEVICE)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def explain(model, x):
    with torch.enable_grad():
        out = model(x)
        prob = out.float().softmax(1)
        pred = out.argmax(1)
        cam = grad_cam(model, out.float(), pred)
    cam = F.interpolate(cam.detach()[:, None], size=(224, 224), mode="bilinear", align_corners=False)[:, 0]
    lo = cam.flatten(1).min(1)[0].view(-1, 1, 1); hi = cam.flatten(1).max(1)[0].view(-1, 1, 1)
    cam = (cam - lo) / (hi - lo + 1e-8)
    model.zero_grad(set_to_none=True)
    return pred.cpu(), prob.max(1)[0].detach().cpu(), cam.cpu()


def overlay(rgb_hi, cam224):
    size = rgb_hi.shape[0]
    c = np.asarray(Image.fromarray((cam224 * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) / 255.0
    heat = JET(c)[..., :3]
    return np.clip(0.55 * rgb_hi / 255.0 + 0.45 * heat, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--field", default=str(FIELD))
    a = ap.parse_args()
    out = ROOT / "results" / "poster_figures" / f"{a.runs}_{a.arch}"
    out.mkdir(parents=True, exist_ok=True)
    field = Path(a.field)
    paths = sorted((field / "leaf_plant").rglob("*.jpg")) + sorted((field / "closeups" / "young_plants").rglob("*.jpg"))
    print(f"Device {DEVICE} | {len(paths)} photos | models from {a.runs}")
    normal = load(ROOT / a.runs / f"{a.arch}_baseline" / "best.pt", a.arch)
    bgs = load(ROOT / a.runs / f"{a.arch}_bgsuppress" / "best.pt", a.arch)

    rows = []
    for i in range(0, len(paths), 16):
        chunk = paths[i:i + 16]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        small = np.stack([np.asarray(crop(im, 256, 224)) for im in imgs])
        x = (torch.from_numpy(small).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
        x = x.to(DEVICE)
        pn, cn, camn = explain(normal, x)
        pb, cb, camb = explain(bgs, x)
        for j, p in enumerate(chunk):
            m = plant_mask(small[j])
            area = m.mean()
            fn = float((camn[j].numpy() * m).sum() / (camn[j].numpy().sum() + 1e-8))
            fb = float((camb[j].numpy() * m).sum() / (camb[j].numpy().sum() + 1e-8))
            rows.append({"image": p.name, "path": str(p), "plant_area": round(float(area), 3),
                         "normal_pred": SHORT_NAMES[int(pn[j])], "normal_conf": round(float(cn[j]) * 100, 1),
                         "bgs_pred": SHORT_NAMES[int(pb[j])], "bgs_conf": round(float(cb[j]) * 100, 1),
                         "normal_focus": round(fn, 3), "bgs_focus": round(fb, 3), "gain": round(fb - fn, 3)})
    df = pd.DataFrame(rows)
    # background must be visible (plant 15-75% of the frame), Normal mostly off the plant, BG-S mostly on it
    ok = df[(df.plant_area.between(0.15, 0.75)) & (df.normal_focus < df.plant_area) & (df.bgs_focus > 0.6)]
    best = ok.sort_values("gain", ascending=False).head(a.top)
    df.sort_values("gain", ascending=False).to_csv(out / "all_photos_scored.csv", index=False)
    best.to_csv(out / "best_examples.csv", index=False)
    print(f"{len(ok)} photos pass the filter; saving the best {len(best)}")

    thumbs = []
    for k, r in enumerate(best.itertuples(), 1):
        img = Image.open(r.path).convert("RGB")
        hi = np.asarray(crop(img, 768, 672)).astype(np.float32)
        x = (torch.from_numpy(np.asarray(crop(img, 256, 224))).permute(2, 0, 1)[None].float() / 255 - MEAN) / STD
        _, _, cn = explain(normal, x.to(DEVICE)); _, _, cb = explain(bgs, x.to(DEVICE))
        panels = [(hi / 255.0, "Farm photo"), (overlay(hi, cn[0].numpy()), f"Normal: {r.normal_pred} {r.normal_conf:.0f}%"),
                  (overlay(hi, cb[0].numpy()), f"BG-Suppress: {r.bgs_pred} {r.bgs_conf:.0f}%")]
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
        for axi, (im, t) in zip(ax, panels):
            axi.imshow(im); axi.set_title(t, fontsize=13); axi.axis("off")
        fig.suptitle(f"{r.image}   plant focus: Normal {r.normal_focus:.2f}  vs  BG-Suppress {r.bgs_focus:.2f}  (plant area {r.plant_area:.2f})", fontsize=11)
        plt.tight_layout(); fig.savefig(out / f"{k:02d}_{Path(r.image).stem}.png", dpi=200); plt.close(fig)
        thumbs.append(out / f"{k:02d}_{Path(r.image).stem}.png")
        for name, im in zip(("photo", "normal", "bgs"), panels):     # separate high-res tiles for the poster
            Image.fromarray((im[0] * 255).astype(np.uint8)).save(out / f"{k:02d}_{Path(r.image).stem}_{name}.png")

    if thumbs:
        ims = [Image.open(t) for t in thumbs]
        w = 1200; hts = [int(im.height * w / im.width) for im in ims]
        sheet = Image.new("RGB", (w * 2, sum(hts[::2]) + 10), "white")
        y = 0
        for i in range(0, len(ims), 2):
            for j in range(2):
                if i + j < len(ims):
                    sheet.paste(ims[i + j].resize((w, hts[i + j])), (j * w, y))
            y += hts[i]
        sheet.save(out / "contact_sheet.jpg", quality=90)
    print(best[["image", "normal_pred", "normal_conf", "bgs_pred", "bgs_conf", "normal_focus", "bgs_focus", "gain"]].to_string(index=False))
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
