"""Evaluate a saved U-Net checkpoint with Dice and IoU on paired masks."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.data.datasets import PairedSegmentationDataset
from src.models.unet import UNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="reports/segmentation/metrics.json")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    size = checkpoint.get("image_size", 256)
    dataset = PairedSegmentationDataset(args.image_dir, args.mask_dir, size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dice_total = iou_total = 0.0
    count = 0
    with torch.no_grad():
        for images, masks in loader:
            probabilities = torch.sigmoid(model(images.to(device)))
            predictions = probabilities >= 0.5
            targets = masks.to(device) >= 0.5
            dims = (1, 2, 3)
            intersection = (predictions & targets).sum(dims).float()
            pred_sum = predictions.sum(dims).float()
            target_sum = targets.sum(dims).float()
            union = (predictions | targets).sum(dims).float()
            dice = (2 * intersection + 1e-7) / (pred_sum + target_sum + 1e-7)
            iou = (intersection + 1e-7) / (union + 1e-7)
            dice_total += dice.sum().item()
            iou_total += iou.sum().item()
            count += len(images)
    report = {"dice": dice_total / count, "iou": iou_total / count, "sample_count": count}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
