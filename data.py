import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class TissueImages(Dataset):
    def __init__(self, root, split, size=64, augment=False):
        self.augment = augment and split == "train"
        root = Path(root)
        with (root / "split.csv").open() as f:
            self.files = [root / "images" / r["file"] for r in csv.DictReader(f) if r["split"] == split]
        if not self.files:
            raise ValueError(f"No images for split {split!r}")
        self.transform = transforms.Compose([
            transforms.Resize((size, size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            x = self.transform(image.convert("RGB"))
        if self.augment:
            symmetry = torch.randint(8, ()).item()
            x = x.rot90(symmetry % 4, (-2, -1))
            if symmetry >= 4:
                x = x.flip((-1,))
        return x
