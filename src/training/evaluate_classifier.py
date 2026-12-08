"""Evaluate a checkpoint on a held-out folder-per-class split."""
import argparse, json
from pathlib import Path
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms
from src.data.datasets import BrainMRIFolderDataset
from src.models.classifier import build_classifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", default="reports/classifier"); p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    size, classes = ckpt.get("image_size",224), ckpt["classes"]
    tfm = transforms.Compose([transforms.Resize((size,size)), transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    ds = BrainMRIFolderDataset(a.data_root, tfm)
    if ds.classes != classes: raise ValueError(f"Class mismatch: {ds.classes} vs {classes}")
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_classifier(len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"]); model.to(device).eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x,y in dl:
            y_pred.extend(model(x.to(device)).argmax(1).cpu().tolist()); y_true.extend(y.tolist())
    report = {"accuracy": float(accuracy_score(y_true,y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true,y_pred)),
        "macro_f1": float(f1_score(y_true,y_pred,average="macro")),
        "per_class": classification_report(y_true,y_pred,target_names=classes,output_dict=True,zero_division=0),
        "confusion_matrix": confusion_matrix(y_true,y_pred).tolist(),"classes":classes,"sample_count":len(y_true)}
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="per_class"},indent=2))


if __name__ == "__main__": main()
