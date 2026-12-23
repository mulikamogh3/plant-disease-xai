"""Streamlit dashboard: Explainability Audit of Plant Disease Classifiers.

Run from the project folder (with the venv active):
    streamlit run app.py

Needs the trained checkpoints in runs/<model>_<mode>/best.pt. The test-image picker and the
Lesion Focus Score use data/pv_split.csv (from prepare_data.py) when it exists; otherwise the 20 leaves in samples/ are used.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, SHORT_NAMES
from models import CamModel, grad_cam, lesion_focus_score

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
PV_CSV = ROOT / "data" / "pv_split.csv"
FIELD_CSV = ROOT / "data" / "plantdoc.csv"
SAMPLES_CSV = ROOT / "samples" / "samples.csv"   # 20 PlantVillage test leaves + masks, so the online demo works without the dataset
MODEL_NAMES = {"ViT-S/16 (transformer)": "vit_small", "EfficientNet-B0 (light CNN)": "efficientnet_b0", "ResNet-50 (CNN)": "resnet50"}
VERSIONS = {"Original (trained on lab photos)": "runs", "Fine-tuned on field photos": "runs_finetune"}
MODES = {"baseline": "Normal training (baseline)", "bgsuppress": "BG-Suppress (our method)"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)
JET = matplotlib.colormaps["jet"]

st.set_page_config(page_title="Plant Disease XAI", page_icon="🌿", layout="wide", initial_sidebar_state="collapsed")


# ------------------------------------------------------------------ loading
# Checkpoints are too big for git. When a best.pt file is missing (e.g. on Streamlit Cloud),
# it is downloaded once from the GitHub Release below. Asset names: <model>_<mode>.pt for runs/,
# finetune_<model>_<mode>.pt for runs_finetune/ (PREPARE_RELEASE.bat makes these copies).
RELEASE_URL = "https://github.com/mulikamogh3/plant-disease-xai/releases/download/models-v1"


def ensure_checkpoint(path, runs_dir, name, mode):
    if path.exists():
        return
    prefix = "" if runs_dir == "runs" else "finetune_"
    url = f"{RELEASE_URL}/{prefix}{name}_{mode}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        torch.hub.download_url_to_file(url, str(tmp), progress=False)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()


@st.cache_resource(show_spinner="Loading model…")
def load_model(name, mode, runs_dir="runs"):
    path = ROOT / runs_dir / f"{name}_{mode}" / "best.pt"
    ensure_checkpoint(path, runs_dir, name, mode)
    if not path.exists():
        return None, None
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    model = CamModel(name, pretrained=False).to(DEVICE)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, int(ck.get("epoch", -1)) + 1


@st.cache_data
def read_csv(path):
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    for col in ("image", "mask"):
        if col in df:
            df[col] = df[col].map(lambda s: str(s) if Path(s).is_absolute() else str(ROOT / s))
    return df


# ------------------------------------------------------------------ image helpers
def center_224(img: Image.Image) -> Image.Image:
    """Resize the short side to 256 then centre-crop 224, matching the test pipeline."""
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - IMG_SIZE) // 2, (h - IMG_SIZE) // 2
    return img.crop((l, t, l + IMG_SIZE, t + IMG_SIZE))


def to_tensor01(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)


def to_mask(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy((np.asarray(img.convert("L"), dtype=np.float32) / 255.0 > 0.5).astype(np.float32))[None]


def swap_background(x01, m, donor01, donor_m):
    """Paste this leaf onto the donor's background; donor's own leaf area -> its mean background colour."""
    bg_pixels = donor01[:, donor_m[0] < 0.5]
    fill = bg_pixels.mean(dim=1).view(3, 1, 1) if bg_pixels.numel() else torch.full((3, 1, 1), 0.5)
    donor_bg = donor01 * (1 - donor_m) + fill * donor_m
    return x01 * m + donor_bg * (1 - m)


def overlay(x01, cam01, alpha=0.45):
    img = x01.permute(1, 2, 0).numpy()
    heat = JET(cam01)[..., :3]
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)


def explain(model, x01, mask=None):
    """Prediction, top-3, Grad-CAM overlay and (if a mask is given) the Lesion Focus Score."""
    xn = ((x01 - MEAN) / STD)[None].to(DEVICE)
    with torch.enable_grad():
        logits = model(xn).float()
        probs = logits.softmax(1)[0].detach().cpu()
        pred = logits.argmax(1)
        cam = grad_cam(model, logits, pred)
    up = F.interpolate(cam[:, None], size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    up = ((up - up.min()) / (up.max() - up.min() + 1e-8)).detach().cpu().numpy()
    lfs = None
    if mask is not None:
        lfs = float(lesion_focus_score(cam, mask[None].to(DEVICE), (IMG_SIZE, IMG_SIZE))[0][0])
    top = probs.topk(3)
    return {"pred": int(pred), "conf": float(probs.max()), "top": [(SHORT_NAMES[i], float(p)) for p, i in zip(top.values, top.indices)],
            "overlay": overlay(x01, up), "lfs": lfs}


def comparison_strip(x01, results, true_label):
    """Photo | normal | BG-Suppress as ONE picture, so it stays side by side on a phone screen."""
    from PIL import ImageDraw, ImageFont
    T, PAD, HEAD, FOOT = 448, 16, 84, 150
    tiles = [x01.permute(1, 2, 0).numpy()] + [results[m]["overlay"] for m in MODES]
    heads = ["Photo", "Normal training", "BG-Suppress (ours)"]
    W = 3 * T + 4 * PAD
    canvas = Image.new("RGB", (W, HEAD + T + FOOT), "white")
    d = ImageDraw.Draw(canvas)
    try:
        f_head, f_big, f_small = ImageFont.load_default(46), ImageFont.load_default(50), ImageFont.load_default(40)
    except TypeError:   # very old Pillow
        f_head = f_big = f_small = ImageFont.load_default()
    for i, (tile, head) in enumerate(zip(tiles, heads)):
        x = PAD + i * (T + PAD)
        canvas.paste(Image.fromarray((tile * 255).astype(np.uint8)).resize((T, T), Image.BILINEAR), (x, HEAD))
        d.text((x + T / 2, HEAD / 2), head, fill="#1C2328", font=f_head, anchor="mm")
        if i == 0:
            if true_label is not None:
                d.text((x + T / 2, HEAD + T + 44), f"True: {SHORT_NAMES[true_label]}", fill="#55616B", font=f_small, anchor="mm")
            continue
        r = results[list(MODES)[i - 1]]
        colour = "#1C2328" if true_label is None else ("#1E7A46" if r["pred"] == true_label else "#C0392B")
        d.text((x + T / 2, HEAD + T + 44), SHORT_NAMES[r["pred"]], fill=colour, font=f_big, anchor="mm")
        if r["lfs"] is not None:
            d.text((x + T / 2, HEAD + T + 108), f"LFS {r['lfs']:.2f}", fill="#55616B", font=f_small, anchor="mm")
    return canvas


# ------------------------------------------------------------------ page
st.markdown("""<style>
@media (max-width: 640px) {
  h1 { font-size: 2rem !important; line-height: 1.15 !important; }
  [data-testid=stMetricValue] { font-size: 1.6rem !important; }
  h3 { font-size: 1.35rem !important; }
  .block-container { padding-left: 1rem !important; padding-right: 1rem !important; padding-top: 2.5rem !important; }
}
</style>""", unsafe_allow_html=True)
st.title("🌿 Leaf or background?")
st.caption("Plant disease models score 99% on lab photos. Do they look at the disease, or cheat with the background? "
           "Pick a leaf and compare normal training with our BG-Suppress method.")

pv = read_csv(PV_CSV)
field = read_csv(FIELD_CSV)
samples = read_csv(SAMPLES_CSV)
tab_pred, tab_res, tab_about = st.tabs(["🔍 Try it", "📊 Results", "ℹ️ About"])

with tab_pred:
    c1, c2 = st.columns(2)
    model_label = c1.selectbox("Model", list(MODEL_NAMES))
    model_name = MODEL_NAMES[model_label]
    version = c2.selectbox("Model version", list(VERSIONS))
    run_dir = VERSIONS[version]
    PD_TEST = ROOT / "data" / "_pd_test.csv"
    if run_dir == "runs_finetune" and PD_TEST.exists():
        field = read_csv(PD_TEST)   # only the 150 held-out photos the fine-tuned models never trained on

    sources = ["Sample leaf", "Upload photo", "Take photo"]
    if pv is not None:
        sources.insert(1, "Lab test set")
    if field is not None:
        sources.append("Farm photo (PlantDoc)")
    source = st.radio("Image", sources, horizontal=True)
    x01, mask, true_label, caption = None, None, None, ""
    test_mode = "Original"

    if source in ("Sample leaf", "Lab test set"):
        pool_all = samples if source == "Sample leaf" else pv[pv.split == "test"].reset_index(drop=True)
        if pool_all is None:
            st.warning("Sample leaves not found (samples/samples.csv). Upload a photo instead.")
        else:
            p1, p2 = st.columns([3, 1], vertical_alignment="bottom")
            cls = p1.selectbox("Disease", SHORT_NAMES)
            pool = pool_all[pool_all.label == SHORT_NAMES.index(cls)].reset_index(drop=True)
            key = f"{source}|{cls}"
            if st.session_state.get("idx_key") != key:
                st.session_state.idx, st.session_state.idx_key = 0, key
            if p2.button("🎲 Another", width="stretch"):
                st.session_state.idx = (st.session_state.idx + 1) if source == "Sample leaf" else int(np.random.randint(len(pool)))
            row = pool.iloc[st.session_state.idx % len(pool)]
            x01 = to_tensor01(center_224(Image.open(row["image"])))
            mask = to_mask(center_224(Image.open(row["mask"])))
            true_label, caption = int(row["label"]), Path(row["image"]).name
            test_mode = st.radio("Test", ["Original", "Swap background", "Remove leaf"], horizontal=True,
                                 help="Swap background: this leaf on another class's background. Remove leaf: only the background is left.")
            if test_mode == "Swap background":
                donors = pool_all[pool_all.label != true_label].reset_index(drop=True)
                d = donors.iloc[st.session_state.idx * 7919 % len(donors)]
                x01 = swap_background(x01, mask, to_tensor01(center_224(Image.open(d["image"]))), to_mask(center_224(Image.open(d["mask"]))))
                caption += f" · background from a {SHORT_NAMES[int(d['label'])]} image"
            elif test_mode == "Remove leaf":
                x01 = x01 * (1 - mask) + MEAN * mask
                caption += " · leaf removed"
    elif source in ("Upload photo", "Take photo"):
        up = (st.file_uploader("Tomato leaf photo", type=["jpg", "jpeg", "png"]) if source == "Upload photo"
              else st.camera_input("Point the camera at one tomato leaf"))
        if up is not None:
            x01 = to_tensor01(center_224(Image.open(up)))
            caption = getattr(up, "name", "camera photo")
            known = st.selectbox("True disease (optional)", ["Unknown"] + SHORT_NAMES)
            true_label = None if known == "Unknown" else SHORT_NAMES.index(known)
    else:
        p1, p2 = st.columns([3, 1], vertical_alignment="bottom")
        p1.markdown("A real farm photo from PlantDoc.")
        if p2.button("🎲 Another", width="stretch") or "fidx" not in st.session_state:
            st.session_state.fidx = int(np.random.randint(len(field)))
        row = field.iloc[st.session_state.fidx % len(field)]
        x01 = to_tensor01(center_224(Image.open(row["image"])))
        true_label, caption = int(row["label"]), Path(row["image"]).name

    st.divider()
    if x01 is None:
        st.info("Upload or take a photo of a tomato leaf to see where each model looks.")
    else:
        results = {}
        for mode in MODES:
            model, epoch = load_model(model_name, mode, run_dir)
            results[mode] = explain(model, x01, mask) if model is not None else None
        if any(r is None for r in results.values()):
            st.error("Could not load a model. Check the internet connection and refresh the page.")
        else:
            st.image(comparison_strip(x01, results, true_label), width="stretch",
                     caption=f"{caption} · red = where the model looked (Grad-CAM)")
            if test_mode == "Remove leaf":
                st.info("The leaf is gone, only background is left. A model that still names the right disease learned it from the background, not the leaf.")
            elif test_mode == "Swap background":
                st.info("Same leaf, background from another disease. A model that changes its answer was relying on the background.")
            cols = st.columns(2)
            for col, mode in zip(cols, MODES):
                r = results[mode]
                with col:
                    ok = "" if true_label is None else ("✅" if r["pred"] == true_label else "❌")
                    st.markdown(f"**{MODES[mode]}**  \n### {ok} {SHORT_NAMES[r['pred']]}")
                    m1, m2 = st.columns(2)
                    m1.metric("Confidence", f"{r['conf'] * 100:.1f}%")
                    if r["lfs"] is not None:
                        m2.metric("Lesion Focus Score", f"{r['lfs']:.2f}", help="Share of attention on the leaf. 1.0 = all on the leaf; about 0.52 = spread randomly.")
                    with st.expander("Top 3 classes"):
                        st.dataframe(pd.DataFrame(r["top"], columns=["Class", "Probability"]).style.format({"Probability": "{:.1%}"}),
                                     hide_index=True, width="stretch")
            if true_label is not None:
                st.markdown(f"**True class:** {SHORT_NAMES[true_label]}")
        st.caption("Confidence is for this one image. Accuracy is measured over the 2,724-image test set (see the Results tab). "
                   "The first prediction can take about 30 seconds while the models download.")

with tab_res:
    res = read_csv(RESULTS / "results.csv")
    if res is None:
        st.info("results/results.csv not found. Run evaluate.py --all first.")
    else:
        nice = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "vit_small": "ViT-S/16"}
        res = res.assign(Model=res.model.map(nice).fillna(res.model), Training=res["mode"].map({"baseline": "Baseline", "bgsuppress": "BG-Suppress"}).fillna(res["mode"]))
        main = res[res["mode"].isin(["baseline", "bgsuppress"])]
        c = st.columns(4)
        c[0].metric("Avg. lab accuracy", f"{main.acc.mean():.2f}%")
        c[1].metric("Avg. farm accuracy", f"{main.field_acc.mean():.1f}%" if "field_acc" in main else "–")
        c[2].metric("Leaf focus, baseline → ours", f"{main[main['mode'] == 'baseline'].lfs.mean():.2f} → {main[main['mode'] == 'bgsuppress'].lfs.mean():.2f}")
        c[3].metric("Worst shortcut gap → ours", f"{main[main['mode'] == 'baseline'].shortcut_gap.max():.1f} → {main[main['mode'] == 'bgsuppress'].shortcut_gap.max():.1f} pts")
        st.subheader("All runs")
        show = {"Model": "Model", "Training": "Training", "acc": "Lab acc. (%)", "macro_f1": "Macro-F1 (%)", "lfs": "LFS",
                "bgonly_acc": "BG-only acc. (%)", "shortcut_gap": "Shortcut gap (pts)", "field_acc": "Farm acc. (%)", "field_f1": "Farm F1 (%)"}
        st.dataframe(main[[k for k in show if k in main]].rename(columns=show).round(3), hide_index=True, width="stretch")
        g1, g2 = st.columns(2)
        piv = lambda col: main.pivot(index="Model", columns="Training", values=col)
        with g1:
            st.markdown("**Lesion Focus Score** (higher = looks at the leaf)")
            st.bar_chart(piv("lfs"), stack=False)
        with g2:
            st.markdown("**Shortcut gap** (points lost when the background is swapped)")
            st.bar_chart(piv("shortcut_gap"), stack=False)
        for f, cap in [("fig_gradcam_grid.png", "Grad-CAM for the same test images under every model"), ("fig_curves.png", "Training curves")]:
            if (RESULTS / f).exists():
                st.image(str(RESULTS / f), caption=cap, width="stretch")

with tab_about:
    st.markdown("""
**Problem.** Plant disease models score 99%+ on PlantVillage lab photos but fail on real farm photos. Are they looking at the disease, or cheating with the background?

**What we did.**
1. Trained ResNet-50, EfficientNet-B0 and ViT-S/16 for 30 epochs on PlantVillage tomato (18,155 images, 10 classes).
2. Measured attention with Grad-CAM and the **Lesion Focus Score** (share of attention on the leaf).
3. Proved the shortcut with **background-only** and **background-swap (Mixed-Rand)** tests.
4. Proposed **BG-Suppress**: random backgrounds + a loss that penalises attention outside the leaf.
5. Tested every model on 744 real farm photos (PlantDoc).

**Key results.** Leaf focus rose to 0.98–0.99 and the background-swap loss fell to ≤ 0.3 points, at ≤ 0.37 points of lab accuracy. Farm accuracy stayed at 25–29%: background is only one of the lab-to-field differences.
""")
    st.caption("Amogh Narendra Mulik · Smruti Abhijit Shinde · Atharv Sanjay Chendake  \nGuides: Prof. Prerna P. Nayakal · Prof. Ashvini Sandip Patil  \nDept. of CSE (AIML), RIT Rajaramnagar")
