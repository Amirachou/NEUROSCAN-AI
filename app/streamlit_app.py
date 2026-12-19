"""NEUROSCAN AI interactive research demo: classification, Grad-CAM and U-Net segmentation."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.models.classifier import build_classifier
from src.models.gradcam import GradCAM
from src.models.unet import UNet

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER_PATH = Path(os.getenv("NEUROSCAN_CLASSIFIER_MODEL", ROOT / "artifacts/classifier/best.pt"))
SEGMENTATION_PATH = Path(os.getenv("NEUROSCAN_SEGMENTATION_MODEL", ROOT / "artifacts/segmentation/unet.pt"))
CLASSIFIER_METRICS = ROOT / "reports/classifier/metrics.json"
SEGMENTATION_METRICS = ROOT / "reports/segmentation/metrics.json"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

st.set_page_config(page_title="NEUROSCAN AI", page_icon="🧠", layout="wide")

# Premium Streamlit presentation layer. All inference and model code below is unchanged.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#eaf1ff; --muted:#93a4bf; --panel:#111d32; --line:rgba(148,174,211,.16); --cyan:#63e6e2; --blue:#7798ff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, rgba(47,91,157,.24), transparent 38%), radial-gradient(ellipse at 92% 12%, rgba(33,173,174,.12), transparent 32%), #08111f; color:var(--ink); }
.block-container { max-width:1440px; padding-top:2.1rem; padding-bottom:4rem; }
[data-testid="stHeader"] { background:rgba(8,17,31,.72); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101d32,#0b1526); border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#dce8fb; }
h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; color:#f3f7ff; }
h2 { font-size:1.45rem !important; } h3 { font-size:1.12rem !important; }
p, label, .stCaption { color:#a9b9d1; }
.hero-shell { position:relative; overflow:hidden; padding:2.25rem 2.4rem; margin:.2rem 0 1.5rem; border:1px solid rgba(120,160,220,.25); border-radius:26px; background:linear-gradient(118deg,rgba(23,43,73,.97),rgba(12,30,48,.92) 58%,rgba(12,66,76,.78)); box-shadow:0 24px 70px rgba(0,0,0,.25); }
.hero-shell:after { content:""; position:absolute; width:290px; height:290px; right:-80px; top:-130px; border-radius:50%; border:1px solid rgba(99,230,226,.24); box-shadow:0 0 0 28px rgba(99,230,226,.035),0 0 0 58px rgba(99,230,226,.025); }
.hero-eyebrow,.section-eyebrow { color:#72e5df; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.hero-title { font:800 clamp(2rem,4vw,3.3rem)/1.08 'Manrope',sans-serif; color:#f5f8ff; margin:.65rem 0 .7rem; letter-spacing:-.055em; }
.hero-title span { color:#75e7e1; }
.hero-copy { max-width:700px; color:#b4c5dc; font-size:1.02rem; line-height:1.7; margin:0; }
.hero-tags { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.25rem; }
.hero-tag { border:1px solid rgba(130,175,220,.25); background:rgba(255,255,255,.055); border-radius:999px; padding:.38rem .72rem; color:#d5e5f8; font-size:.78rem; }
.section-intro { margin:1.6rem 0 .8rem; }
div[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(21,39,65,.95),rgba(14,27,46,.95)); border:1px solid var(--line); border-radius:17px; padding:1rem 1.1rem; box-shadow:0 10px 28px rgba(0,0,0,.12); }
div[data-testid="stMetricLabel"] { color:#9fb2cd; font-size:.78rem; }
div[data-testid="stMetricValue"] { color:#f2f7ff; font-family:'Manrope',sans-serif; font-weight:800; }
div[data-testid="stFileUploader"] { background:rgba(17,31,52,.78); border:1px dashed rgba(99,230,226,.48); border-radius:20px; padding:1rem; }
div[data-testid="stFileUploader"] section { background:transparent; }
.stButton>button { border-radius:12px; border:1px solid rgba(99,230,226,.45); background:linear-gradient(110deg,#176d78,#3156a5); color:white; font-weight:700; }
.stTabs [data-baseweb="tab-list"] { gap:.4rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { background:rgba(19,34,56,.72); border-radius:10px 10px 0 0; padding:.7rem 1rem; color:#b9c9df; }
.stTabs [aria-selected="true"] { color:#76e8e1 !important; border-bottom:2px solid #65e5df; }
div[data-testid="stExpander"], div[data-testid="stAlert"] { border-radius:14px; border:1px solid var(--line); }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
hr { border-color:var(--line); }
[data-testid="stImage"] img { border-radius:16px; border:1px solid var(--line); }
.small-note { color:#8499b7; font-size:.78rem; line-height:1.55; }
@media(max-width:700px) { .block-container{padding:1rem 1rem 3rem;} .hero-shell{padding:1.5rem;border-radius:19px;} .hero-title{font-size:2.1rem;} }
</style>
<div class="hero-shell">
  <div class="hero-eyebrow">AI-powered research workspace</div>
  <div class="hero-title">NEUROSCAN <span>AI</span></div>
  <p class="hero-copy">Explore brain MRI scans through deep-learning classification, visual explainability and tumor-region segmentation — in one focused research workspace.</p>
  <div class="hero-tags"><span class="hero-tag">✦ MRI classification</span><span class="hero-tag">◎ Grad-CAM explainability</span><span class="hero-tag">◈ U-Net segmentation</span></div>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Research and education only. This prototype is not a medical device and must not be used "
    "for diagnosis, screening, triage, treatment decisions, or patient management. "
    "Model scores are not calibrated clinical probabilities."
)


def _load_checkpoint(path: Path):
    if not path.is_file():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


@st.cache_resource
def load_classifier(path_string: str, modified_ns: int):
    checkpoint = _load_checkpoint(Path(path_string))
    if checkpoint is None:
        raise FileNotFoundError(path_string)
    classes = checkpoint["classes"]
    size = int(checkpoint.get("image_size", 224))
    model = build_classifier(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    return model, classes, preprocess


@st.cache_resource
def load_segmenter(path_string: str, modified_ns: int):
    checkpoint = _load_checkpoint(Path(path_string))
    if checkpoint is None:
        raise FileNotFoundError(path_string)
    size = int(checkpoint.get("image_size", 256))
    model = UNet(in_channels=3, out_channels=1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    preprocess = transforms.Compose([transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC), transforms.ToTensor()])
    return model, preprocess, size


def load_metrics(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def make_gradcam(model, tensor, class_index: int):
    cam = GradCAM(model, model.layer4[-1])
    try:
        with torch.enable_grad():
            heatmap, _ = cam(tensor, class_index)
        return heatmap
    finally:
        cam.close()


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Create a red RGB overlay for foreground pixels."""
    result = np.zeros((*mask.shape, 3), dtype=np.uint8)
    result[mask] = (255, 55, 70)
    return result


classifier = None
class_names = []
classifier_preprocess = None
segmenter = None
segmentation_preprocess = None
load_errors = []

if CLASSIFIER_PATH.is_file():
    try:
        classifier, class_names, classifier_preprocess = load_classifier(
            str(CLASSIFIER_PATH), CLASSIFIER_PATH.stat().st_mtime_ns
        )
    except Exception as exc:
        load_errors.append(f"Classifier could not be loaded: {exc}")
else:
    load_errors.append(f"Classifier checkpoint not found: {CLASSIFIER_PATH}")

if SEGMENTATION_PATH.is_file():
    try:
        segmenter, segmentation_preprocess, _ = load_segmenter(
            str(SEGMENTATION_PATH), SEGMENTATION_PATH.stat().st_mtime_ns
        )
    except Exception as exc:
        load_errors.append(f"Segmentation checkpoint could not be loaded: {exc}")
else:
    load_errors.append(f"Segmentation checkpoint not found: {SEGMENTATION_PATH}")

with st.sidebar:
    st.markdown('<div class="section-eyebrow">System overview</div><h3 style="margin-top:.25rem">Model status</h3>', unsafe_allow_html=True)
    st.write("**Classifier:**", "Loaded" if classifier is not None else "Unavailable")
    st.write("**U-Net segmenter:**", "Loaded" if segmenter is not None else "Unavailable")
    st.divider()
    st.caption("Expected model files")
    st.code("artifacts/classifier/best.pt\nartifacts/segmentation/unet.pt")
    if load_errors:
        for message in load_errors:
            st.warning(message)

st.markdown('<div class="section-intro"><div class="section-eyebrow">Start an analysis</div><h2 style="margin:.25rem 0">Upload your MRI scan</h2><p class="small-note">Supported formats: PNG, JPG, JPEG, BMP, TIFF. The selected image is processed locally by the research models.</p></div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)

# Keep the saved evaluation snapshot visible even before an image is uploaded.
classifier_snapshot = load_metrics(CLASSIFIER_METRICS)
segmentation_snapshot = load_metrics(SEGMENTATION_METRICS)
st.markdown('<div class="section-intro"><div class="section-eyebrow">Model evaluation</div><h2 style="margin:.25rem 0">BRISC 2025 · Test-set snapshot</h2></div>', unsafe_allow_html=True)
snapshot_cols = st.columns(5)
if classifier_snapshot:
    snapshot_cols[0].metric("Classifier accuracy", f"{classifier_snapshot['accuracy'] * 100:.2f}%")
    snapshot_cols[1].metric("Classifier macro-F1", f"{classifier_snapshot['macro_f1'] * 100:.2f}%")
if segmentation_snapshot:
    snapshot_cols[2].metric("Segmentation Dice", f"{segmentation_snapshot['dice'] * 100:.2f}%")
    snapshot_cols[3].metric("Segmentation IoU", f"{segmentation_snapshot['iou'] * 100:.2f}%")
    snapshot_cols[4].metric("Segmentation samples", str(segmentation_snapshot["sample_count"]))
st.caption("Metrics are from the supplied BRISC 2025 test partitions only; they are not evidence of clinical performance.")

if uploaded is None:
    st.info("Upload one MRI image to run the available research models.")
else:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("The uploaded file could not be read as an image. Please try a PNG or JPEG file.")
        st.stop()

    st.image(image, caption="Uploaded MRI image", use_container_width=True)
    tab_analysis, tab_metrics, tab_about = st.tabs(
        ["Image analysis", "Test-set metrics", "About this prototype"]
    )

    with tab_analysis:
        if classifier is not None:
            st.subheader("1. Image-level classification")
            class_tensor = classifier_preprocess(image).unsqueeze(0)
            with torch.inference_mode():
                logits = classifier(class_tensor)
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
            predicted_index = int(np.argmax(probabilities))
            c1, c2 = st.columns([1, 1.5])
            with c1:
                st.metric(
                    "Predicted dataset class",
                    class_names[predicted_index].replace("_", " ").title(),
                )
                st.caption("The label is a dataset category, not a diagnosis.")
            with c2:
                st.bar_chart(
                    {
                        name.replace("_", " "): float(probabilities[i])
                        for i, name in enumerate(class_names)
                    }
                )
            st.caption("Displayed values are softmax model scores; they are not calibrated probabilities.")

            with st.expander("Grad-CAM visualization", expanded=False):
                try:
                    heatmap = make_gradcam(classifier, class_tensor, predicted_index)
                    import matplotlib.cm as cm

                    heat = Image.fromarray(
                        np.uint8(np.clip(heatmap, 0, 1) * 255)
                    ).resize(image.size)
                    heat_rgb = (
                        cm.get_cmap("jet")(
                            np.asarray(heat, dtype=np.float32) / 255.0
                        )[..., :3]
                        * 255
                    ).astype(np.uint8)
                    original = np.asarray(image, dtype=np.float32)
                    cam_overlay = np.clip(
                        original * 0.55 + heat_rgb.astype(np.float32) * 0.45,
                        0,
                        255,
                    ).astype(np.uint8)
                    st.image(
                        cam_overlay,
                        caption="Grad-CAM heatmap overlay",
                        use_container_width=True,
                    )
                    st.caption(
                        "Grad-CAM highlights image regions associated with this model output. "
                        "It does not validate the prediction or establish clinical reasoning."
                    )
                except Exception as exc:
                    st.error(f"Grad-CAM could not be generated: {exc}")
        else:
            st.warning("Classification is unavailable because its checkpoint could not be loaded.")

        st.divider()
        if segmenter is not None:
            st.subheader("2. Tumor-region segmentation")
            threshold = st.slider(
                "Segmentation threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
            )
            seg_tensor = segmentation_preprocess(image).unsqueeze(0)
            with torch.inference_mode():
                mask_probability = torch.sigmoid(segmenter(seg_tensor))[0, 0].cpu().numpy()
            binary_small = mask_probability >= threshold
            binary_image = Image.fromarray(
                binary_small.astype(np.uint8) * 255
            ).resize(image.size, Image.Resampling.NEAREST)
            binary_mask = np.asarray(binary_image) > 0
            alpha = st.slider(
                "Overlay opacity",
                min_value=0.10,
                max_value=0.90,
                value=0.45,
                step=0.05,
            )
            base = np.asarray(image, dtype=np.float32)
            red = colorize_mask(binary_mask).astype(np.float32)
            overlay = base.copy()
            overlay[binary_mask] = (
                base[binary_mask] * (1.0 - alpha) + red[binary_mask] * alpha
            )
            m1, m2, m3 = st.columns(3)
            with m1:
                st.image(image, caption="Original image", use_container_width=True)
            with m2:
                st.image(
                    binary_mask.astype(np.uint8) * 255,
                    caption="Predicted binary mask",
                    clamp=True,
                    use_container_width=True,
                )
            with m3:
                st.image(
                    np.clip(overlay, 0, 255).astype(np.uint8),
                    caption="Segmentation overlay",
                    use_container_width=True,
                )
            st.caption(
                "The mask is a model-generated region proposal. It is not a verified tumor "
                "boundary or a clinical measurement."
            )
        else:
            st.warning("Segmentation is unavailable because its checkpoint could not be loaded.")

    with tab_metrics:
        st.subheader("Evaluation on the BRISC 2025 test partitions")
        classifier_metrics = load_metrics(CLASSIFIER_METRICS)
        segmentation_metrics = load_metrics(SEGMENTATION_METRICS)

        if classifier_metrics:
            st.markdown("**Classification · 1,000 test images**")
            a, b, c = st.columns(3)
            a.metric("Accuracy", f"{classifier_metrics['accuracy'] * 100:.2f}%")
            b.metric("Macro-F1", f"{classifier_metrics['macro_f1'] * 100:.2f}%")
            c.metric(
                "Balanced accuracy",
                f"{classifier_metrics['balanced_accuracy'] * 100:.2f}%",
            )
            per_class = classifier_metrics.get("per_class", {})
            if per_class:
                st.dataframe(
                    [
                        {
                            "Class": name.replace("_", " ").title(),
                            "Precision": round(values["precision"], 4),
                            "Recall": round(values["recall"], 4),
                            "F1-score": round(values["f1-score"], 4),
                            "Support": int(values["support"]),
                        }
                        for name, values in per_class.items()
                        if isinstance(values, dict) and "precision" in values
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
        else:
            st.info(f"Classification metrics file not found: {CLASSIFIER_METRICS}")

        if segmentation_metrics:
            st.markdown("**Segmentation · 860 test images**")
            a, b, c = st.columns(3)
            a.metric("Dice", f"{segmentation_metrics['dice'] * 100:.2f}%")
            b.metric("IoU", f"{segmentation_metrics['iou'] * 100:.2f}%")
            c.metric("Samples", str(segmentation_metrics["sample_count"]))
        else:
            st.info(f"Segmentation metrics file not found: {SEGMENTATION_METRICS}")

        st.caption(
            "These are the supplied test-set evaluation results. They do not establish performance "
            "on external hospitals, scanners, populations, or clinical workflows."
        )

    with tab_about:
        st.subheader("Model and data notes")
        st.markdown(
            "- **Classifier:** ResNet18, four BRISC dataset classes, 224×224 input.\n"
            "- **Segmenter:** U-Net, binary foreground mask, 256×256 input.\n"
            "- **Explainability:** Grad-CAM on the classifier's final ResNet block.\n"
            "- **Dataset:** BRISC 2025. The displayed metrics refer to the provided official test partitions."
        )
        st.info(
            "This application is a research and portfolio demonstration only. Do not upload "
            "identifiable patient information. Do not use its outputs to make medical decisions."
        )
