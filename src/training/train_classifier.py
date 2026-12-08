"""Train a ResNet18 classifier using a folder-per-class training split."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from src.data.datasets import BrainMRIFolderDataset
from src.models.classifier import build_classifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", default="artifacts/classifier")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = transforms.Compose([
        transforms.Resize((a.image_size, a.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406), (.229,.224,.225)),
    ])
    ds = BrainMRIFolderDataset(a.data_root, tfm)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                    pin_memory=device.type == "cuda")
    model = build_classifier(len(ds.classes), not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(a.epochs):
        model.train(); loss_sum = 0.0; correct = count = 0
        for images, labels in tqdm(dl, desc=f"Epoch {epoch+1}/{a.epochs}"):
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(images); loss = loss_fn(logits, labels)
            loss.backward(); opt.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item(); count += labels.size(0)
        avg = loss_sum / max(count, 1)
        print(f"epoch={epoch+1} loss={avg:.4f} accuracy={correct/max(count,1):.4f}")
        if avg < best:
            best = avg
            torch.save({"model_state_dict": model.state_dict(), "classes": ds.classes,
                        "image_size": a.image_size, "seed": a.seed}, out / "best.pt")
    (out / "training_config.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")


if __name__ == "__main__": main()
