"""Run the original training/evaluation entry with portable dataset paths."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture', choices=['baseline','dr_hgblock','eca_geoseg'], default='eca_geoseg')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', default='runs/training')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--checkpoint')
    parser.add_argument('--test-only', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = Path(args.data_root).resolve()
    split = 'test' if args.test_only else 'val'
    updates = [f'train_dataloader.dataset.img_folder={data / "images/train"}',
               f'train_dataloader.dataset.ann_file={data / "annotations/instances_train.json"}',
               f'val_dataloader.dataset.img_folder={data / "images" / split}',
               f'val_dataloader.dataset.ann_file={data / "annotations" / ("instances_"+split+".json")}']
    command = [sys.executable, 'train.py', '-c', f'configs/training/{args.architecture}.yml',
               '--device', args.device, '--seed', str(args.seed), '--output-dir', str(Path(args.output).resolve())]
    if args.test_only:
        if not args.checkpoint: parser.error('--test-only requires --checkpoint')
        command += ['--test-only', '--resume', str(Path(args.checkpoint).resolve())]
    elif args.checkpoint:
        command += ['--tuning', str(Path(args.checkpoint).resolve())]
    command += ['--update', *updates]
    subprocess.run(command, cwd=root/'segmentation', check=True)


if __name__ == '__main__':
    main()
