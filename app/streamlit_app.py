"""Browser UI for local NEUROSCAN AI classifier inference."""
import os
from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from src.models.classifier import build_classifier
from src.models.gradcam import GradCAM

st.set_page_config(page_title="NEUROSCAN AI", page_icon="🧠", layout="wide")
st.title("🧠 NEUROSCAN AI")
st.caption("Brain MRI research demo · Classification + explainability")
st.warning("Research and education only. This prototype is not a medical device and must not be used for diagnosis, screening, triage, or treatment decisions.")
MODEL_PATH = Path(os.getenv("NEUROSCAN_MODEL", "artifacts/classifier/best.pt"))

@st.cache_resource
def load_model(path_string, modified):
    checkpoint = torch.load(path_string, map_location="cpu", weights_only=False)
    class_names = checkpoint["classes"]
    image_size = checkpoint.get("image_size", 224)
    model = build_classifier(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    preprocessing = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    return model, class_names, preprocessing

if not MODEL_PATH.is_file():
    st.info(f"No trained checkpoint found at {MODEL_PATH}. Download the dataset, train the classifier, then restart this app.")
    st.code("python scripts/download_dataset.py\npython scripts/audit_dataset.py --data-root data/raw/brisc2025\npython -m src.training.train_classifier --data-root data/raw/brisc2025/classification_task/train")
    st.stop()

model, class_names, preprocess = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
uploaded = st.file_uploader("Upload a brain MRI image (PNG/JPG)", type=["png", "jpg", "jpeg"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns(2)
    with left:
        st.image(image, caption="Input image", use_container_width=True)
    tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    predicted = int(probabilities.argmax())
    with right:
        st.subheader("Model output")
        st.metric("Predicted dataset class", class_names[predicted])
        st.bar_chart({name: float(probabilities[i]) for i, name in enumerate(class_names)})
        st.caption("Scores are model outputs, not calibrated clinical probabilities.")
    with st.expander("Explainability (Grad-CAM)"):
        try:
            cam = GradCAM(model, model.layer4[-1])
            heatmap, _ = cam(tensor, predicted)
            cam.close()
            import numpy as np
            import matplotlib.pyplot as plt
            from PIL import Image as PILImage
            heat = PILImage.fromarray(np.uint8(heatmap * 255)).resize(image.size)
            overlay = np.asarray(image).astype(np.float32) * 0.55
            color = plt.get_cmap("jet")(np.asarray(heat).astype(np.float32) / 255.0)[..., :3] * 255
            blended = np.clip(overlay + color * 0.45, 0, 255).astype(np.uint8)
            st.image(blended, caption="Grad-CAM attention visualization", use_container_width=True)
            st.caption("Grad-CAM is a visualization aid, not proof of model reasoning.")
        except Exception as exc:
            st.error(f"Could not create Grad-CAM visualization: {exc}")
