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
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#070d1b;--panel:#101a2d;--panel2:#14233b;--text:#f3f6ff;--muted:#9aabc5;--cyan:#5eead4;--blue:#7c9cff;--violet:#a78bfa;--line:rgba(160,184,224,.15)}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{color:var(--text);background:radial-gradient(ellipse at 15% 0%,rgba(42,91,170,.28),transparent 34%),radial-gradient(ellipse at 88% 18%,rgba(34,211,190,.13),transparent 28%),linear-gradient(180deg,#080f20 0%,#091323 52%,#070d1b 100%);background-attachment:fixed}
.block-container{max-width:1360px;padding:1.1rem 2.4rem 4rem}
[data-testid="stHeader"]{background:rgba(7,13,27,.72);backdrop-filter:blur(16px)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101c31,#091323);border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:#dce7fa}
h1,h2,h3{font-family:'Manrope',sans-serif;color:var(--text);letter-spacing:-.04em}
h2{font-size:1.55rem!important}h3{font-size:1.12rem!important}
p,label,.stCaption{color:#aab9d0}
#MainMenu,footer{visibility:hidden}
.topbar{display:flex;align-items:center;justify-content:space-between;padding:.5rem .1rem 1.2rem;border-bottom:1px solid var(--line);margin-bottom:1.2rem}
.brand{display:flex;align-items:center;gap:.65rem;font:800 1rem 'Manrope',sans-serif;letter-spacing:.08em;color:#f5f8ff}
.brand-mark{display:grid;place-items:center;width:34px;height:34px;border-radius:11px;background:linear-gradient(135deg,#55e4d1,#6489ff);color:#071326;font-size:1.1rem;box-shadow:0 0 24px rgba(94,234,212,.25)}
.navlinks{display:flex;gap:1.35rem;color:#9eafc9;font-size:.8rem}
.navlinks span:first-child{color:#70e8d8}
.live-pill{border:1px solid rgba(94,234,212,.25);background:rgba(94,234,212,.07);border-radius:999px;padding:.4rem .75rem;color:#8af0df;font:500 .72rem 'DM Mono',monospace}
.hero{position:relative;isolation:isolate;overflow:hidden;display:grid;grid-template-columns:1.3fr .7fr;align-items:center;gap:1rem;min-height:350px;padding:3rem 3.2rem;border:1px solid rgba(139,169,225,.2);border-radius:30px;background:linear-gradient(112deg,rgba(19,36,64,.97),rgba(13,31,51,.94) 58%,rgba(11,63,68,.86));box-shadow:0 28px 90px rgba(0,0,0,.25);margin-bottom:1.5rem}
.hero:before{content:"";position:absolute;z-index:-1;width:420px;height:420px;right:-100px;top:-210px;border-radius:50%;border:1px solid rgba(94,234,212,.2);box-shadow:0 0 0 35px rgba(94,234,212,.035),0 0 0 75px rgba(94,234,212,.025),0 0 0 115px rgba(94,234,212,.018);animation:orbit 22s linear infinite}
.hero:after{content:"";position:absolute;z-index:-1;width:260px;height:260px;right:8%;bottom:-190px;border-radius:50%;background:rgba(91,130,255,.22);filter:blur(75px);animation:pulse 7s ease-in-out infinite}
@keyframes orbit{to{transform:rotate(360deg)}}@keyframes pulse{0%,100%{opacity:.45;transform:scale(.9)}50%{opacity:.9;transform:scale(1.14)}}
@keyframes rise{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}
@keyframes scan{0%{transform:translateY(-110px);opacity:0}20%{opacity:.8}80%{opacity:.8}100%{transform:translateY(110px);opacity:0}}
.hero-copy-wrap{animation:rise .75s ease both}
.eyebrow,.section-kicker{font:500 .7rem 'DM Mono',monospace;letter-spacing:.17em;text-transform:uppercase;color:#71e8d9}
.hero h1{font:800 clamp(2.5rem,5vw,4.4rem)/1.02 'Manrope',sans-serif;letter-spacing:-.07em;margin:.8rem 0 1rem}
.hero h1 span{background:linear-gradient(95deg,#68edda,#91aaff 72%,#c1a5ff);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{max-width:650px;color:#b4c3d9;font-size:1.03rem;line-height:1.75;margin:0}
.hero-chips{display:flex;flex-wrap:wrap;gap:.55rem;margin-top:1.5rem}
.hero-chip{font-size:.75rem;color:#d5e4f8;border:1px solid rgba(161,190,230,.2);background:rgba(255,255,255,.055);padding:.48rem .75rem;border-radius:999px}
.brain-visual{position:relative;justify-self:center;width:230px;height:230px;border:1px solid rgba(94,234,212,.2);border-radius:50%;display:grid;place-items:center;background:radial-gradient(circle,rgba(94,234,212,.11),rgba(89,119,255,.05) 48%,transparent 70%);box-shadow:0 0 70px rgba(65,210,203,.1),inset 0 0 50px rgba(94,234,212,.06);animation:pulse 6s ease-in-out infinite}
.brain-core{font-size:5.8rem;filter:drop-shadow(0 0 22px rgba(94,234,212,.45));}
.brain-ring{position:absolute;inset:17px;border:1px dashed rgba(111,227,219,.35);border-radius:50%;animation:orbit 18s linear infinite}
.brain-ring:after{content:"";position:absolute;top:17px;right:23px;width:9px;height:9px;background:#67ead8;border-radius:50%;box-shadow:0 0 18px #67ead8}
.scanline{position:absolute;left:18%;right:18%;height:2px;background:linear-gradient(90deg,transparent,#6ff4df,transparent);box-shadow:0 0 15px #6ff4df;animation:scan 3.8s ease-in-out infinite}
.section-head{display:flex;align-items:end;justify-content:space-between;gap:1rem;margin:2.3rem 0 1rem}
.section-head h2{margin:.3rem 0 0}
.section-sub{font-size:.84rem;color:#91a4c0;max-width:560px}
div[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(21,38,64,.96),rgba(13,25,44,.96));border:1px solid var(--line);border-radius:18px;padding:1.05rem 1.15rem;box-shadow:0 12px 35px rgba(0,0,0,.13);transition:transform .25s,border-color .25s}
div[data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:rgba(94,234,212,.35)}
div[data-testid="stMetricLabel"]{color:#9fb2ce;font-size:.76rem}div[data-testid="stMetricValue"]{color:#f4f7ff;font:800 1.7rem 'Manrope',sans-serif}
.upload-panel{padding:1.2rem 1.35rem .4rem;border:1px solid rgba(94,234,212,.2);border-radius:22px;background:linear-gradient(145deg,rgba(17,34,57,.95),rgba(12,25,43,.95));box-shadow:0 18px 50px rgba(0,0,0,.16)}
div[data-testid="stFileUploader"]{background:rgba(6,15,29,.55);border:1px dashed rgba(94,234,212,.5);border-radius:16px;padding:1rem;transition:border-color .2s,background .2s}
div[data-testid="stFileUploader"]:hover{border-color:#74f0dc;background:rgba(36,83,92,.16)}
div[data-testid="stFileUploader"] section{background:transparent}
.stButton>button{border-radius:12px;border:1px solid rgba(94,234,212,.4);background:linear-gradient(110deg,#147c7a,#3c60b4);color:white;font-weight:700;transition:transform .2s,box-shadow .2s}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 25px rgba(63,196,190,.2);border-color:#7af1df;color:white}
.stTabs [data-baseweb="tab-list"]{gap:.45rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{background:rgba(19,34,56,.7);border:1px solid transparent;border-radius:12px 12px 0 0;padding:.75rem 1rem;color:#b9c9df}
.stTabs [aria-selected="true"]{color:#76e8e1!important;border-bottom:2px solid #65e5df}
div[data-testid="stExpander"],div[data-testid="stAlert"]{border-radius:14px;border:1px solid var(--line);background:rgba(15,29,49,.78)}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
hr{border-color:var(--line)}
[data-testid="stImage"] img{border-radius:17px;border:1px solid var(--line)}
[data-testid="stCaptionContainer"]{color:#8da1bd}
.footer{border-top:1px solid var(--line);margin-top:3.5rem;padding:1.3rem 0;color:#7f92ae;font-size:.76rem;display:flex;justify-content:space-between;gap:1rem}
@media(max-width:850px){.block-container{padding:1rem 1rem 3rem}.hero{grid-template-columns:1fr;padding:2rem;min-height:auto}.brain-visual{display:none}.navlinks{display:none}.hero h1{font-size:2.7rem}.section-head{display:block}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}}
</style>
<div class="topbar">
  <div class="brand"><span class="brand-mark">N</span> NEUROSCAN <span style="color:#65e8d8">/ AI</span></div>
  <div class="navlinks"><span>WORKSPACE</span><span>MODEL INSIGHTS</span><span>ABOUT</span></div>
  <div class="live-pill">● RESEARCH MODE</div>
</div>
<section class="hero">
  <div class="hero-copy-wrap">
    <div class="eyebrow">Intelligent brain imaging · Research workspace</div>
    <h1>Clarity begins<br/>with <span>better insight.</span></h1>
    <p>A unified workspace for exploring brain MRI scans with deep-learning classification, visual explainability and region segmentation.</p>
    <div class="hero-chips"><span class="hero-chip">✦ MRI classification</span><span class="hero-chip">◎ Grad-CAM insights</span><span class="hero-chip">◈ U-Net segmentation</span></div>
  </div>
  <div class="brain-visual"><div class="brain-ring"></div><div class="brain-core">🧠</div><div class="scanline"></div></div>
</section>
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

st.markdown('<div class="section-head"><div><div class="section-kicker">01 / Scan workspace</div><h2>Start with an MRI scan</h2></div><div class="section-sub">Upload a brain MRI image to generate a model classification, Grad-CAM visualization and segmentation mask.</div></div><div class="upload-panel"><div style="font:700 1rem Manrope;color:#edf5ff;margin:.2rem 0 .35rem">Drop your scan into the workspace</div><div style="font-size:.8rem;color:#91a5c1;margin-bottom:.8rem">PNG · JPG · JPEG · BMP · TIFF &nbsp; / &nbsp; Image files only</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Choose MRI image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    label_visibility="collapsed",
)
st.markdown('</div>', unsafe_allow_html=True)

# Keep the saved evaluation snapshot visible even before an image is uploaded.
classifier_snapshot = load_metrics(CLASSIFIER_METRICS)
segmentation_snapshot = load_metrics(SEGMENTATION_METRICS)
st.markdown('<div class="section-head"><div><div class="section-kicker">02 / Performance snapshot</div><h2>Research evaluation</h2></div><div class="section-sub">BRISC 2025 supplied test partitions · Reported metrics are dataset-specific, not clinical performance.</div></div>', unsafe_allow_html=True)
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
    st.markdown('<div style="margin:1rem 0 2rem;padding:1rem 1.2rem;border:1px solid rgba(124,156,255,.2);border-radius:14px;background:rgba(27,45,76,.35);color:#aebed5">✧ Your workspace is ready. Upload a scan above to reveal its analysis and visualizations.</div>', unsafe_allow_html=True)
else:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("The uploaded file could not be read as an image. Please try a PNG or JPEG file.")
        st.stop()

    st.markdown('<div class="section-head"><div><div class="section-kicker">03 / Analysis results</div><h2>Your scan workspace</h2></div><div class="section-sub">Review the model output and visual explanations below.</div></div>', unsafe_allow_html=True)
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

st.markdown('<div class="footer"><span>NEUROSCAN AI · BRAIN MRI RESEARCH WORKSPACE</span><span>Built for research and educational exploration · Not for clinical use</span></div>', unsafe_allow_html=True)
