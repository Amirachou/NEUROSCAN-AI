"""Folder-based classification and paired-mask segmentation datasets."""
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = ("glioma", "meningioma", "pituitary", "no_tumor")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class BrainMRIFolderDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = Path(root)
        self.transform = transform
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")
        self.classes = [name for name in CLASS_NAMES if (self.root / name).is_dir()]
        if not self.classes:
            raise ValueError(f"No class folders found under {self.root}")
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.samples = [
            (p, self.class_to_idx[name])
            for name in self.classes
            for p in sorted((self.root / name).rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not self.samples:
            raise ValueError(f"No supported images found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as im:
            image = im.convert("RGB")
        return (self.transform(image) if self.transform else image), label


class PairedSegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, size=256):
        self.image_dir, self.mask_dir, self.size = Path(image_dir), Path(mask_dir), size
        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError("Both image_dir and mask_dir must exist")
        images = {p.stem: p for p in self.image_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        masks = {p.stem: p for p in self.mask_dir.iterdir()
                 if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        keys = sorted(images.keys() & masks.keys())
        if not keys:
            raise ValueError("No image/mask pairs with matching filename stems")
        self.pairs = [(images[k], masks[k]) for k in keys]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        import numpy as np
        import torch
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as im:
            image = im.convert("RGB").resize((self.size, self.size))
        with Image.open(mask_path) as im:
            mask = im.convert("L").resize((self.size, self.size), Image.Resampling.NEAREST)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy() / 255.0).permute(2, 0, 1)
        y = torch.from_numpy((np.asarray(mask).copy() > 0).astype(np.float32)).unsqueeze(0)
        return x, y
