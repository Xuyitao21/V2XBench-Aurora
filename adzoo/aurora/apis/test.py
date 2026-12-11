"""Ordered evaluation for the contiguous V2XBench test sampler."""

import os
from pathlib import Path
import pickle
import time

import torch

from mmcv.utils import ProgressBar, get_dist_info


def predict(model, data_loader, progress=False):
    model.eval()
    results = []
    bar = ProgressBar(len(data_loader)) if progress else None
    with torch.no_grad():
        for data in data_loader:
            batch = model(data, return_loss=False)
            results.extend(batch['bbox_results'] if isinstance(batch, dict) else batch)
            if bar is not None:
                bar.update()
    return results


def single_gpu_test(model, data_loader):
    return predict(model, data_loader, progress=True)


def read_rank_parts(directory, size, world_size):
    """Require a complete shard from every rank, discarding sampler padding only."""
    expected = (size + world_size - 1) // world_size
    results = []
    for rank in range(world_size):
        with (Path(directory) / f'part_{rank}.pkl').open('rb') as handle:
            part = pickle.load(handle)
        if not isinstance(part, list) or len(part) != expected:
            raise ValueError(f'Rank {rank}: expected {expected} predictions, got {len(part)}')
        results.extend(part)
    return results[:size]


def custom_multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=False):
    if gpu_collect or not tmpdir:
        raise ValueError('Specify a shared output directory for file-based collection.')
    rank, world_size = get_dist_info()
    directory = Path(tmpdir)
    directory.mkdir(parents=True, exist_ok=True)
    part = directory / f'part_{rank}.pkl'
    if part.exists():
        raise FileExistsError(f'Use a fresh evaluation directory: {part}')
    predictions = predict(model, data_loader, progress=(rank == 0))
    partial = part.with_suffix('.tmp')
    with partial.open('wb') as handle:
        pickle.dump(predictions, handle, protocol=pickle.HIGHEST_PROTOCOL)
    partial.replace(part)
    if rank != 0:
        return None
    deadline = time.monotonic() + float(os.getenv('AURORA_EVAL_TIMEOUT', '7200'))
    while True:
        missing = [i for i in range(world_size) if not (directory / f'part_{i}.pkl').is_file()]
        if not missing:
            return read_rank_parts(directory, len(data_loader.dataset), world_size)
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Evaluation shards missing for ranks: {missing}')
        time.sleep(1)
