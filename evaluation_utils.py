"""Shared prediction encoding, MAE validation, and best-checkpoint saving."""
import math
import os
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from py_sod_metrics import MAE


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(str(tmp), str(path))


class EvalImages:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        image = cv2.imread(self.rows[index]['image_path'])
        if image is None:
            raise ValueError(self.rows[index]['image_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
        image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return torch.from_numpy(image).permute(2, 0, 1), index


def prediction_to_uint8(logits):
    """Shared prediction encoding for checkpoint selection and final evaluation."""
    pred = logits.sigmoid()
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    pred = pred.cpu().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError('Nonfinite prediction')
    return np.rint(pred * 255).astype(np.uint8)


class MAEValidator:
    def __init__(self, root, workers=2, expected_count=2026, dataset_name='COD10K'):
        root = Path(root)
        self.dataset_name = dataset_name
        images = {p.stem: p for p in (root / 'Imgs').iterdir()
                  if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        masks = {p.stem: p for p in (root / 'GT').glob('*.png')}
        if set(images) != set(masks) or len(images) != expected_count:
            raise ValueError(dataset_name + ' image/GT membership or count mismatch: ' + str(root))
        self.rows, self.ground_truths = [], []
        for stem in sorted(images):
            gt = cv2.imread(str(masks[stem]), cv2.IMREAD_GRAYSCALE)
            if gt is None:
                raise ValueError('Cannot read ' + dataset_name + ' GT: ' + str(masks[stem]))
            height, width = gt.shape
            self.rows.append({'image': stem, 'image_path': str(images[stem]),
                              'gt': str(masks[stem]), 'height': height, 'width': width})
            self.ground_truths.append(gt)
        # A private generator prevents validation loader creation from advancing
        # the training RNG or changing subsequent shuffles/augmentations.
        generator = torch.Generator().manual_seed(0)
        self.loader = DataLoader(EvalImages(self.rows), batch_size=1, shuffle=False,
                                 num_workers=workers, pin_memory=True, generator=generator)

    def __call__(self, model, device):
        was_training = model.training
        metric = MAE()
        try:
            model.eval()
            with torch.inference_mode():
                for image, index in self.loader:
                    index = int(index.item())
                    row = self.rows[index]
                    output = model(image.to(device), shape=(row['height'], row['width']))
                    logits = output[0] if isinstance(output, tuple) else output
                    pred = prediction_to_uint8(logits[0, 0])
                    metric.step(pred=pred, gt=self.ground_truths[index])
            value = float(metric.get_results()['mae'])
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite ' + self.dataset_name + ' MAE')
            return value
        finally:
            model.train(was_training)


class BestCheckpoint:
    def __init__(self, directory, dataset='COD10K'):
        self.dataset = dataset
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'best.pth'
        if list(self.directory.glob('*.pth')):
            raise FileExistsError('Use a fresh checkpoint directory: ' + str(self.directory))
        self.mae = float('inf')
        self.epoch = None

    def update(self, mae, checkpoint):
        if not math.isfinite(mae):
            raise FloatingPointError('Cannot select a checkpoint with nonfinite MAE')
        if mae >= self.mae:
            return False
        payload = dict(checkpoint)
        payload['selection'] = {'dataset': self.dataset, 'metric': 'MAE', 'mode': 'min',
                                'value': mae, 'epoch': checkpoint['epoch']}
        temporary = self.directory / 'best.pth.tmp'
        try:
            torch.save(payload, temporary)
            os.replace(str(temporary), str(self.path))
        finally:
            if temporary.exists():
                temporary.unlink()
        self.mae, self.epoch = mae, checkpoint['epoch']
        return True
