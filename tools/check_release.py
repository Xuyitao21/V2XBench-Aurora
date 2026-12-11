"""Check source hygiene and reproduce the published schedule assertions."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'adzoo/aurora/configs_V2Xbench'
SCHEDULE = (
    ('1_1', 12, 4, 5e-5, False, 127067),
    ('1_2', 12, 4, 5e-5, False, 127067),
    ('1_3', 8, 4, 4e-5, False, 127067),
    ('2', 8, 6, 8e-5, True, 176993),
    ('3', 6, 4, 8e-5, True, 127067),
)
ROUTE_SHA256 = '2eb02841a7ff566727d69acfe8cb0501bd282f945d6860e9335fd3acf8b27adc'
SOURCE_SUFFIXES = {'.py', '.sh', '.cpp', '.cc', '.h', '.hpp', '.cu', '.cuh', '.xml'}
GENERATED_SUFFIXES = {'.so', '.pyc', '.pth', '.pt', '.pkl', '.npy', '.npz', '.bin', '.log', '.safetensors', '.zst'}
RUNTIME_DIRS = {'__pycache__', '.git', 'ckpts', 'outputs', 'infos', 'V2Xbench', 'build', 'dist'}


def check_tree(clean):
    han = re.compile(r'[\u3400-\u9fff\uf900-\ufaff]')
    legacy_name = re.compile(r'(?i)(?<![a-z])ori' r'on(?![a-z])')
    count = 0
    for path in sorted(ROOT.rglob('*')):
        relative = path.relative_to(ROOT)
        if any(part == '.git' for part in relative.parts):
            continue
        if clean and (path.is_symlink() or path.suffix in GENERATED_SUFFIXES
                      or any(part in RUNTIME_DIRS or part.startswith('work_dirs') for part in relative.parts)):
            raise AssertionError(f'Generated artifact in export: {relative}')
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        source = path.read_text()
        assert not han.search(source), relative
        assert not legacy_name.search(str(relative)) and not legacy_name.search(source), relative
        if path.suffix == '.py':
            compile(source, str(relative), 'exec')
        count += 1
    routes = ROOT / 'leaderboard_eval/data/V2Xbench_custom50_Town12.xml'
    assert hashlib.sha256(routes.read_bytes()).hexdigest() == ROUTE_SHA256
    entries = ET.parse(routes).getroot().findall('route')
    assert len(entries) == 50 and len({e.get('id') for e in entries}) == 50
    assert {entry.get('town') for entry in entries} == {'Town12'}
    split = json.loads((ROOT / 'data/splits/V2Xbench_base_train_val_split.json').read_text())
    assert len(set(split['val'])) == len(split['val']) == 40
    print(f'{count} source files checked; 40 validation IDs and the original 50 CARLA routes verified.')


def check_configs():
    from mmcv.utils import Config
    for stage, batch, epochs, lr, frozen, samples in SCHEDULE:
        cfg = Config.fromfile(str(CONFIGS / f'aurora_stage{stage}_train.py'))
        steps = samples // (8 * batch)
        assert (cfg.num_gpus, cfg.data.samples_per_gpu, cfg.num_epochs) == (8, batch, epochs)
        assert cfg.runner.max_iters == steps * epochs
        assert cfg.checkpoint_config.interval == steps
        assert cfg.model.type == 'AURORA'
        for backbone in ('img_backbone', 'roadside_img_backbone'):
            if cfg.model.get(backbone):
                assert cfg.model[backbone].frozen == frozen
        assert cfg.optimizer.type == 'AdamW'
        assert cfg.optimizer.lr == lr and cfg.optimizer.weight_decay == 1e-5
        assert cfg.optimizer.betas == (0.9, 0.999)
        assert cfg.lr_config.policy == 'CosineAnnealing'
        assert cfg.lr_config.warmup_iters == 500 and cfg.lr_config.warmup_ratio == 1 / 3
        assert cfg.optimizer_config.loss_scale == 'dynamic'
        if stage in ('1_1', '1_2'):
            assert cfg.load_from == 'ckpts/eva02_petr_proj.pth'
        if stage == '1_2':
            prefixes = ('img_backbone', 'pts_bbox_head', 'map_head')
            keys = [f'module.{prefix}.weight' for prefix in prefixes]
            unchanged = ['roadside_map_head.bias', 'position_encoder.weight']
            keys += unchanged
            for pattern, replacement in cfg.load_from_revise_keys:
                keys = [re.sub(pattern, replacement, key) for key in keys]
            assert keys == [f'roadside_{prefix}.weight' for prefix in prefixes] + unchanged
        else:
            assert 'load_from_revise_keys' not in cfg
        print(f'{stage}: {epochs} epochs, {steps} iterations per epoch, batch/device={batch}, lr={lr:g}')
    offline = Config.fromfile(str(CONFIGS / 'aurora_stage3_fused_eval.py'))
    closed = Config.fromfile(str(CONFIGS / 'aurora_custom50_agent.py'))
    assert offline.model.use_gen_token and not offline.model.use_diff_decoder
    assert closed.model.use_gen_token and not closed.model.use_diff_decoder
    for pipeline in (offline.data.test.pipeline, closed.inference_only_pipeline):
        prompt, = [step for step in pipeline if step['type'] == 'LoadAnnoatationCriticalVQATest']
        assert prompt.use_gen_token and not prompt.get('desc_qa', False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', action='store_true', help='Load the configs in an installed AURORA environment')
    parser.add_argument('--clean', action='store_true', help='Require a source-only staging tree')
    args = parser.parse_args()
    check_tree(args.clean)
    if args.runtime:
        check_configs()


if __name__ == '__main__':
    main()
