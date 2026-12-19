"""FastAPI inference service for the NEUROSCAN AI research prototype."""
import base64
import io
import os
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms

from src.models.classifier import build_classifier
from src.models.gradcam import GradCAM
from src.models.unet import UNet

app = FastAPI(
    title="NEUROSCAN AI API",
    version="0.2.0",
    description="Research and education prototype only; not for clinical diagnosis.",
)
_origins = os.getenv("NEUROSCAN_CORS_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in _origins.split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parents[2]
CLASSIFIER_PATH = Path(os.getenv("NEUROSCAN_CLASSIFIER_MODEL", ROOT / "artifacts/classifier/best.pt"))
SEGMENTATION_PATH = Path(os.getenv("NEUROSCAN_SEGMENTATION_MODEL", ROOT / "artifacts/segmentation/unet.pt"))
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

classifier = classes = classifier_preprocess = None
segmenter = segmentation_preprocess = None
model_errors = {}


def _load_models():
    global classifier, classes, classifier_preprocess, segmenter, segmentation_preprocess
    if CLASSIFIER_PATH.is_file():
        try:
            checkpoint = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=False)
            classes = checkpoint["classes"]
            size = int(checkpoint.get("image_size", 224))
            classifier = build_classifier(num_classes=len(classes), pretrained=False)
            classifier.load_state_dict(checkpoint["model_state_dict"])
            classifier.eval()
            classifier_preprocess = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        except Exception as exc:
            model_errors["classifier"] = str(exc)
            classifier = None
    else:
        model_errors["classifier"] = f"Checkpoint not found: {CLASSIFIER_PATH}"

    if SEGMENTATION_PATH.is_file():
        try:
            checkpoint = torch.load(SEGMENTATION_PATH, map_location="cpu", weights_only=False)
            size = int(checkpoint.get("image_size", 256))
            segmenter = UNet(in_channels=3, out_channels=1)
            segmenter.load_state_dict(checkpoint["model_state_dict"])
            segmenter.eval()
            segmentation_preprocess = transforms.Compose([
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ])
        except Exception as exc:
            model_errors["segmentation"] = str(exc)
            segmenter = None
    else:
        model_errors["segmentation"] = f"Checkpoint not found: {SEGMENTATION_PATH}"


@app.on_event("startup")
def load_models():
    _load_models()


def _encode_png(array: np.ndarray) -> str:
    image = Image.fromarray(array.astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": classifier is not None,
        "classifier_loaded": classifier is not None,
        "segmentation_loaded": segmenter is not None,
        "research_only": True,
        "model_errors": model_errors,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = 0.50,
    opacity: float = 0.45,
):
    if not 0.10 <= threshold <= 0.90:
        raise HTTPException(422, "Threshold must be between 0.10 and 0.90.")
    if not 0.10 <= opacity <= 0.90:
        raise HTTPException(422, "Opacity must be between 0.10 and 0.90.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Upload a JPEG, PNG or WebP image.")
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "Maximum upload size is 10 MB.")
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, "Invalid image file.") from exc

    response = {
        "research_only": True,
        "notice": "Research output only. Not a diagnosis or clinical risk estimate.",
        "predicted_class": None,
        "scores": {},
        "gradcam": None,
        "segmentation_mask": None,
        "segmentation_overlay": None,
        "available": {
            "classification": classifier is not None,
            "gradcam": classifier is not None,
            "segmentation": segmenter is not None,
        },
    }

    if classifier is not None:
        tensor = classifier_preprocess(image).unsqueeze(0)
        with torch.inference_mode():
            logits = classifier(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        predicted_index = int(np.argmax(probabilities))
        response["predicted_class"] = classes[predicted_index]
        response["scores"] = {
            name: round(float(probabilities[index]), 6)
            for index, name in enumerate(classes)
        }
        try:
            cam = GradCAM(classifier, classifier.layer4[-1])
            try:
                with torch.enable_grad():
                    heatmap, _ = cam(tensor, predicted_index)
            finally:
                cam.close()
            heat = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize(
                image.size, Image.Resampling.BILINEAR
            )
            heat_array = np.asarray(heat, dtype=np.float32) / 255.0
            # A restrained warm overlay keeps the original anatomy visible.
            original = np.asarray(image, dtype=np.float32)
            colour = np.stack((255 * heat_array, 70 * (1 - heat_array), 35 * (1 - heat_array)), axis=-1)
            cam_overlay = np.clip(original * 0.58 + colour * 0.42, 0, 255).astype(np.uint8)
            response["gradcam"] = _encode_png(cam_overlay)
        except Exception as exc:
            response["gradcam_error"] = str(exc)

    if segmenter is not None:
        seg_tensor = segmentation_preprocess(image).unsqueeze(0)
        with torch.inference_mode():
            mask_probability = torch.sigmoid(segmenter(seg_tensor))[0, 0].cpu().numpy()
        binary_small = mask_probability >= threshold
        binary = Image.fromarray(binary_small.astype(np.uint8) * 255).resize(
            image.size, Image.Resampling.NEAREST
        )
        mask = np.asarray(binary) > 0
        mask_rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        mask_rgb[mask] = (255, 64, 78)
        original = np.asarray(image, dtype=np.float32)
        overlay = original.copy()
        overlay[mask] = original[mask] * (1 - opacity) + mask_rgb[mask] * opacity
        response["segmentation_mask"] = _encode_png(np.repeat(mask[..., None], 3, axis=2) * 255)
        response["segmentation_overlay"] = _encode_png(np.clip(overlay, 0, 255).astype(np.uint8))

    return response
