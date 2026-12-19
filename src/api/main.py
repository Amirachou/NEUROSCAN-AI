""""FastAPI inference service. Research use only."""
import io, os
from pathlib import Path
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms
from src.models.classifier import build_classifier

app=FastAPI(title="NEUROSCAN AI API",version="0.1.0",
    description="Research prototype only; not for clinical diagnosis.")
_origins=os.getenv("NEUROSCAN_CORS_ORIGINS", "*")
app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in _origins.split(",") if x.strip()],
    allow_credentials=False, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])
MODEL_PATH=Path(os.getenv("NEUROSCAN_MODEL","artifacts/classifier/best.pt"))
model=classes=preprocess=None


@app.on_event("startup")
def load_model():
    global model,classes,preprocess
    if not MODEL_PATH.is_file(): return
    ckpt=torch.load(MODEL_PATH,map_location="cpu",weights_only=False)
    classes=ckpt["classes"]; size=ckpt.get("image_size",224)
    model=build_classifier(len(classes),pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    preprocess=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225))])


@app.get("/health")
def health():
    return {"status":"ok","model_loaded":model is not None,"research_only":True}


@app.post("/predict")
async def predict(file: UploadFile=File(...)):
    if model is None: raise HTTPException(503,"Model checkpoint unavailable; train the model first.")
    if file.content_type not in {"image/jpeg","image/png","image/webp"}:
        raise HTTPException(415,"Upload a JPEG, PNG or WebP image.")
    raw=await file.read()
    if len(raw)>10*1024*1024: raise HTTPException(413,"Maximum upload size is 10 MB.")
    try:
        image=Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400,"Invalid image file.") from exc
    with torch.no_grad(): probs=torch.softmax(model(preprocess(image).unsqueeze(0)),dim=1)[0]
    scores={name:round(float(probs[i]),6) for i,name in enumerate(classes)}
    return {"predicted_class":classes[int(probs.argmax())],"scores":scores,
        "notice":"Research output only; not a diagnosis or clinical risk estimate."}
