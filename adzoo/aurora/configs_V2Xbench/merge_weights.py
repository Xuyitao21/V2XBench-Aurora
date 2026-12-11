"""Build the stage 1_3 initialization from trusted stage 1_1 and 1_2 checkpoints."""

import argparse
from pathlib import Path

import torch


LEGACY_ENCODERS = ('query_pos', 'time_embedding', 'position_encoder')
REQUIRED = ('img_backbone.', 'pts_bbox_head.', 'map_head.', 'position_encoder.')


def state_dict(checkpoint):
    weights = checkpoint.get('state_dict', checkpoint)
    normalized = {key.removeprefix('module.'): value for key, value in weights.items()}
    if len(normalized) != len(weights):
        raise ValueError('Duplicate checkpoint keys after removing module. prefix')
    return normalized


def merge_branches(ego, roadside):
    merged = {key: value for key, value in ego.items() if not key.startswith('roadside_')}
    merged.update({key: value for key, value in roadside.items() if key.startswith('roadside_')})
    for encoder in LEGACY_ENCODERS:
        native = 'roadside_' + encoder + '.'
        if not any(key.startswith(native) for key in merged):
            legacy = encoder + '.'
            merged.update({native + key[len(legacy):]: value for key, value in roadside.items()
                           if key.startswith(legacy)})
    prefixes = (*REQUIRED, *('roadside_' + prefix for prefix in REQUIRED),
                'roadside_query_pos.', 'roadside_time_embedding.')
    missing = [prefix for prefix in prefixes if not any(key.startswith(prefix) for key in merged)]
    if missing:
        raise ValueError(f'Missing required branch weights: {missing}')
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ego', type=Path, required=True)
    parser.add_argument('--roadside', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve() in {args.ego.resolve(), args.roadside.resolve()}:
        parser.error('--out must be a new checkpoint path')
    ego = torch.load(args.ego, map_location='cpu', weights_only=False)
    roadside = torch.load(args.roadside, map_location='cpu', weights_only=False)
    merged = merge_branches(state_dict(ego), state_dict(roadside))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': merged, 'meta': ego.get('meta', {})}, args.out)
    print(f'Wrote {len(merged)} tensors to {args.out}')


if __name__ == '__main__':
    main()
