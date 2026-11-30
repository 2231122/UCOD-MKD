"""Evaluate the final student with the local PySODMetrics protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from settings import ROOT, TEST_ROOT
from evaluation_utils import save_json, EvalImages, prediction_to_uint8
DATASETS = [('CAMO', 'CAMO', 250), ('CHAMELEON', 'CHAMELEON', 76),
            ('COD10K', 'COD10K', 2026), ('NC4K', 'NC4K', 4121)]


def prepare_manifest(output, checkpoint, test_root, data_dir):
    training = [json.loads(line) for line in (data_dir / 'manifest.jsonl').read_text().splitlines()]
    train_names = {row['image'] for row in training}
    rows, overlaps = [], []
    for dataset, folder, count in DATASETS:
        if dataset == 'NC4K' and not (test_root / folder).is_dir():
            folder = 'HCK4'
        images = {p.stem: p for p in (test_root / folder / 'Imgs').iterdir()
                  if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        masks = {p.stem: p for p in (test_root / folder / 'GT').glob('*.png')}
        assert len(images) == len(masks) == count, dataset
        assert set(images) == set(masks), dataset
        (output / 'predictions' / dataset).mkdir(parents=True, exist_ok=True)
        for stem in sorted(images):
            with Image.open(images[stem]) as im:
                image_width, image_height = im.size
            with Image.open(masks[stem]) as gt:
                width, height = gt.size
            overlap = stem in train_names
            if overlap:
                train_image = next((data_dir / 'train/Images').glob(stem + '.*'))
                same = hashlib.sha256(train_image.read_bytes()).digest() == hashlib.sha256(images[stem].read_bytes()).digest()
                overlaps.append({'dataset': dataset, 'image': stem, 'identical_bytes': same})
            rows.append({'dataset': dataset, 'image': stem, 'image_path': str(images[stem]),
                         'gt': str(masks[stem]), 'height': height, 'width': width,
                         'image_height': image_height, 'image_width': image_width,
                         'training_overlap': overlap,
                         'prediction': str(output / 'predictions' / dataset / (stem + '.png'))})
    manifest = {'checkpoint': str(checkpoint),
                'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'input_size': 512, 'normalization': 'RGB / 255, ImageNet mean/std, same as training',
                'prediction_protocol': 'FP32; model.eval(); logits resized directly to GT dimensions as in legacy test.py; sigmoid; per-image min-max; round to uint8 PNG',
                'test_time_augmentation': False, 'training_overlaps': overlaps, 'images': rows}
    save_json(output / 'manifest.json', manifest)
    return rows


def inference(rows, checkpoint, output, expected_epoch=None):
    import torch
    from torch.utils.data import DataLoader
    from student import Config, Net
    torch.set_num_threads(4)
    cfg = Config(mode='test')
    model = Net(cfg)
    saved = torch.load(str(checkpoint), map_location='cpu')
    if expected_epoch is not None:
        assert saved['epoch'] == expected_epoch, (saved['epoch'], expected_epoch)
    manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['checkpoint_epoch'] = saved['epoch']
    manifest['checkpoint_selection'] = saved.get('selection')
    save_json(manifest_path, manifest)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model = model.cuda().eval()
    loader = DataLoader(EvalImages(rows), batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    start = time.monotonic()
    with torch.inference_mode():
        for i, (image, index) in enumerate(loader, 1):
            row = rows[int(index.item())]
            pred = model(image.cuda(non_blocking=True), shape=(row['height'], row['width']))
            pred = prediction_to_uint8(pred[0, 0])
            if not cv2.imwrite(row['prediction'], pred):
                raise IOError(row['prediction'])
            if i % 100 == 0 or i == len(rows):
                status = {'stage': 'inference', 'completed': i, 'total': len(rows),
                          'elapsed_seconds': round(time.monotonic() - start, 1)}
                save_json(output / 'status.json', status)
                print(json.dumps(status), flush=True)
    del model
    torch.cuda.empty_cache()


def metric_chunk(rows):
    import py_sod_metrics as metrics
    cv2.setNumThreads(1)
    groups = {}
    for row in rows:
        pred = cv2.imread(row['prediction'], cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(row['gt'], cv2.IMREAD_GRAYSCALE)
        if pred is None or gt is None or pred.shape != gt.shape:
            raise ValueError('Missing or mismatched mask: ' + row['image'])
        objects = {'mae': metrics.MAE(), 'sm': metrics.Smeasure(),
                   'wfm': metrics.WeightedFmeasure(), 'em': metrics.Emeasure(),
                   'fm': metrics.Fmeasure()}
        for obj in objects.values():
            obj.step(pred=pred, gt=gt)
        result = {name: obj.get_results()[name] for name, obj in objects.items()}
        values = np.concatenate((np.array([result['mae'], result['sm'], result['wfm'],
                                            result['em']['adp'], result['fm']['adp']]),
                                  result['em']['curve'], result['fm']['curve']))
        assert np.isfinite(values).all(), row['image']
        keys = [row['dataset']]
        if row['dataset'] == 'COD10K' and not row['training_overlap']:
            keys.append('COD10K_no_train_overlap')
        for key in keys:
            if key not in groups:
                groups[key] = {'count': 0, 'sums': np.zeros_like(values)}
            groups[key]['count'] += 1
            groups[key]['sums'] += values
    return groups


def evaluate(rows, output, workers):
    total = {}
    chunks = [rows[i:i + 32] for i in range(0, len(rows), 32)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(metric_chunk, chunk) for chunk in chunks]
        for i, future in enumerate(as_completed(futures), 1):
            for key, value in future.result().items():
                if key not in total:
                    total[key] = {'count': 0, 'sums': np.zeros_like(value['sums'])}
                total[key]['count'] += value['count']
                total[key]['sums'] += value['sums']
            if i % 10 == 0 or i == len(chunks):
                status = {'stage': 'metrics', 'completed_chunks': i, 'total_chunks': len(chunks)}
                save_json(output / 'status.json', status)
                print(json.dumps(status), flush=True)
    results = []
    for key in [d[0] for d in DATASETS] + ['COD10K_no_train_overlap']:
        count = total[key]['count']
        values = total[key]['sums'] / count
        ecurve, fcurve = values[5:261], values[261:517]
        results.append({'dataset': key, 'count': count, 'MAE': float(values[0]),
                        'Sm': float(values[1]), 'Fweighted': float(values[2]),
                        'Em_mean': float(ecurve.mean()), 'Em_max': float(ecurve.max()),
                        'Em_adaptive': float(values[3]), 'Fm_mean': float(fcurve.mean()),
                        'Fm_max': float(fcurve.max()), 'Fm_adaptive': float(values[4])})
    save_json(output / 'metrics.json', results)
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    save_json(output / 'status.json', {'stage': 'complete', 'predictions': len(rows), 'metric_groups': len(results)})
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-root', type=Path, default=TEST_ROOT)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'Stage_4_Data')
    parser.add_argument('--metrics-only', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'Stage_4_Checkpoints' / 'best.pth')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'evaluation' / 'best')
    parser.add_argument('--expected-epoch', type=int, default=None)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    if args.metrics_only:
        rows = json.loads((output / 'manifest.json').read_text())['images']
    else:
        rows = prepare_manifest(output, checkpoint, args.test_root, args.data_dir)
        print('Evaluating {} images with {}'.format(len(rows), checkpoint), flush=True)
        inference(rows, checkpoint, output, args.expected_epoch)
    evaluate(rows, output, args.workers)


if __name__ == '__main__':
    main()
