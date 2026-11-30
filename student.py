"""Student model and Stage 4 training dataset."""

import json
import random
import sys
from collections import abc
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


# timm 0.3.2 imports this alias, which PyTorch 1.13 no longer provides.
try:
    import torch._six as torch_six
except ImportError:
    pass
else:
    if not hasattr(torch_six, "container_abcs"):
        torch_six.container_abcs = abc


ROOT = Path(__file__).resolve().parent
REFERENCE_ROOT = ROOT / "third_party" / "ucod_mkd_student"
sys.path.insert(0, str(REFERENCE_ROOT))
from net import Net  # noqa: E402


class Config:
    def __init__(self, backbone_path=None, mode="train"):
        self.mode = mode
        self.load_backbone = backbone_path is not None
        self.snapshot = None
        self.backbone_path = str(backbone_path) if backbone_path else None


class Stage4Dataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        self.records = [json.loads(line) for line in (self.root / "manifest.jsonl").read_text().splitlines()]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        stem = record["image"]
        image_path = next((self.root / "train" / "Images").glob(f"{stem}.*"))
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        pseudo = cv2.imread(str(self.root / "train" / record["pseudo_label"]), cv2.IMREAD_GRAYSCALE)
        box_background = cv2.imread(str(self.root / "train" / record["reliable_background"]), cv2.IMREAD_GRAYSCALE)
        weight = cv2.imread(str(self.root / "train" / record["confidence_map"]), cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
        pseudo = cv2.resize(pseudo, (512, 512), interpolation=cv2.INTER_NEAREST)
        box_background = cv2.resize(box_background, (512, 512), interpolation=cv2.INTER_NEAREST)
        weight = cv2.resize(weight, (512, 512), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.5:
            image, pseudo, box_background, weight = (array[:, ::-1].copy() for array in (image, pseudo, box_background, weight))
        image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return (
            torch.from_numpy(image).permute(2, 0, 1),
            torch.from_numpy(pseudo == 1).float(),
            torch.from_numpy(box_background == 2).float(),
            torch.from_numpy(weight.astype(np.float32) / 255.0),
            torch.tensor(record["tier_value"], dtype=torch.long),
        )


def logits_from_model(model, image):
    output = model(image)
    return output[0] if isinstance(output, tuple) else output
