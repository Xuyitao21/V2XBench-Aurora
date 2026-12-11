# Copyright (c) OpenMMLab. All rights reserved.
# Modified by Zhiqi Li and the AURORA contributors.
"""Evaluate AURORA perception and, when enabled, open-loop planning."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import DataParallel
from torch.nn.parallel import DistributedDataParallel

from adzoo.aurora.apis.test import custom_multi_gpu_test, single_gpu_test
from mmcv.datasets import build_dataloader, build_dataset
from mmcv.fileio import dump
from mmcv.models import build_model
from mmcv.utils import Config, DictAction, get_dist_info, init_dist, load_checkpoint, set_random_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--launcher', choices=('none', 'pytorch'), default='none')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--require-planning', action='store_true')
    parser.add_argument('--save-predictions', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Use a new or empty --output-dir; stale outputs are not reused.')
    cfg = Config.fromfile(args.config)
    cfg.merge_from_dict(args.cfg_options or {})
    distributed = args.launcher != 'none'
    if distributed:
        os.environ.setdefault('LOCAL_RANK', str(args.local_rank))
        init_dist(args.launcher, **cfg.dist_params)
    rank, _ = get_dist_info()
    set_random_seed(args.seed, deterministic=True)
    cfg.data.test.test_mode = True
    cfg.data.test.pop('samples_per_gpu', None)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
                              dist=distributed, shuffle=False,
                              nonshuffler_sampler=cfg.data.nonshuffler_sampler)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg')).cuda()
    checkpoint = load_checkpoint(model, str(args.checkpoint), map_location='cpu')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
        results = custom_multi_gpu_test(model, loader, args.output_dir / 'rank_predictions')
    else:
        results = single_gpu_test(DataParallel(model, device_ids=[0]), loader)
    if rank != 0:
        return
    if len(results) != len(dataset):
        raise RuntimeError(f'Expected {len(dataset)} predictions, got {len(results)}')
    if args.require_planning and not any(
        result.get('metric_results', {}).get('fut_valid_flag', False)
        and any(key.startswith('plan_') for key in result['metric_results'])
        for result in results
    ):
        raise RuntimeError('No valid open-loop planning predictions were returned.')
    if args.save_predictions:
        dump(results, str(args.output_dir / 'predictions.pkl'))
    metrics = dataset.evaluate(results, metric=['bbox'],
                               jsonfile_prefix=str(args.output_dir / 'detections'))
    dump(metrics, str(args.output_dir / 'metrics.json'))
    print(metrics, flush=True)


if __name__ == '__main__':
    main()
