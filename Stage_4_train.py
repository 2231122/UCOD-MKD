"""Train the filtered CE + Normal L1/MSE model; select best.pth by COD10K MAE."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from student import Config, Net, Stage4Dataset, logits_from_model
from losses import LOSS_CONFIGURATION, per_sample_losses
from evaluation_utils import MAEValidator, BestCheckpoint, save_json
from settings import ROOT, BACKBONE_PATH, TEST_ROOT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'Stage_4_Data')
    parser.add_argument('--backbone-path', type=Path, default=BACKBONE_PATH)
    parser.add_argument('--test-root', type=Path, default=TEST_ROOT)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Stage_4_Checkpoints')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--val-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--log-every', type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.epochs, args.batch_size, args.log_every) < 1:
        raise ValueError('Epochs, batch size and logging interval must be positive')
    if not args.backbone_path.is_file():
        raise FileNotFoundError(args.backbone_path)
    if list(args.output_dir.glob('*.pth')):
        raise FileExistsError('Use a fresh checkpoint directory: ' + str(args.output_dir))
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        if args.device.startswith('cuda'):
            # Also seed explicitly for PyTorch1.13 with GPU UUID visibility.
            with torch.cuda.device(torch.device(args.device)):
                torch.cuda.manual_seed(args.seed)
    dataset = Stage4Dataset(args.data_dir)
    if not len(dataset):
        raise ValueError('Training dataset is empty')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=True)
    validator = MAEValidator(args.test_root / 'COD10K', workers=args.val_workers,
                             expected_count=2026, dataset_name='COD10K')
    device = torch.device(args.device)
    model = Net(Config(args.backbone_path)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    selector = BestCheckpoint(args.output_dir, dataset='COD10K')
    cuda_seed = None
    if device.type == 'cuda':
        with torch.cuda.device(device):
            cuda_seed = torch.cuda.initial_seed()
    metadata = {
        'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'loss_configuration': LOSS_CONFIGURATION,
        'training_samples': len(dataset),
        'training_tier_counts': {str(t): sum(r['tier_value'] == t for r in dataset.records) for t in (0,1,2)},
        'cuda_initial_seed': cuda_seed,
        'checkpoint_selection': {'dataset':'COD10K','samples':len(validator.rows),
                                 'metric':'MAE','mode':'min','every_epochs':1,'filename':'best.pth'},
        'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ('Stage_4_train.py','student.py','losses.py','evaluation_utils.py')},
    }
    save_json(args.output_dir / 'run_config.json', metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    history, optimizer_steps = [], 0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, samples = 0.0, 0
        for step, batch in enumerate(loader, 1):
            image, pseudo, background, weight, tier = [v.to(device) for v in batch]
            logits = logits_from_model(model, image).squeeze(1)
            augmented = torch.clamp(image + torch.randn_like(image) * 0.05, -3.0, 3.0)
            with torch.no_grad():
                augmented_probability = logits_from_model(model, augmented).squeeze(1).sigmoid()
            loss = per_sample_losses(logits, augmented_probability, pseudo, background, weight, tier).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            total += loss.item() * image.shape[0]
            samples += image.shape[0]
            if step == 1 or step % args.log_every == 0 or step == len(loader):
                print('epoch {:03d}/{}, batch {}/{}: loss={:.6f}'.format(
                    epoch, args.epochs, step, len(loader), loss.item()), flush=True)
        mae = validator(model, device)
        improved = selector.update(mae, {'epoch':epoch,'model':model.state_dict(),
                                         'optimizer':optimizer.state_dict(),
                                         'optimizer_steps':optimizer_steps,'metadata':metadata})
        history.append({'epoch':epoch,'train_loss':total/samples,'cod10k_mae':mae,
                        'selection_dataset':'COD10K','saved_best':improved,
                        'best_epoch':selector.epoch,'best_mae':selector.mae})
        save_json(args.output_dir / 'validation_history.json', history)
        print('COD10K epoch {:03d}: MAE={:.8f}, best={:.8f} at epoch {}, saved_best={}'.format(
            epoch, mae, selector.mae, selector.epoch, improved), flush=True)
    summary = {'status':'complete','epochs':args.epochs,'optimizer_steps':optimizer_steps,
               'last_epoch_loss':total/samples,'selection_dataset':'COD10K',
               'best_epoch':selector.epoch,'best_cod10k_mae':selector.mae,
               'best_checkpoint':str(selector.path)}
    if device.type == 'cuda':
        summary['peak_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 1024**3
    save_json(args.output_dir / 'training_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
