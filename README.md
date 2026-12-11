<div align="center">
  <h3>[🎉 AAAI 2027] Roadside-Cooperative Autonomous Driving:<br>
  From Data Platform to Vision-Language End-to-End Reasoning</h3>

  <p>Yitao Xu<sup>1</sup>, Tong Wu<sup>1</sup>, Yiyan Wu<sup>1</sup>, Guoji Xu<sup>2</sup>, Yanbo Jiang<sup>1</sup>,<br>
  Jiahao Wang<sup>1</sup>, Zehong Ke<sup>1</sup>, Junkai Jiang<sup>1</sup>, Fang Zhang<sup>3,*</sup>, Jianqiang Wang<sup>1</sup></p>

  <p><sup>1</sup> School of Vehicle and Mobility, Tsinghua University<br>
  <sup>2</sup> Suzhou Automotive Research Institute, Tsinghua University<br>
  <sup>3</sup> State Key Laboratory of Intelligent Vehicle and Mobility, Tsinghua University</p>

  <p><sup>*</sup> Corresponding author.</p>

  <p>
    <a href="https://arxiv.org/abs/2608.21032"><img src="https://img.shields.io/badge/arXiv-AURORA-red" alt="arXiv paper"></a>
    <a href="https://huggingface.co/datasets/Xuyt21/v2xbench"><img src="https://img.shields.io/badge/Dataset-V2XBench-blue" alt="V2XBench dataset"></a>
  </p>
</div>

## Abstract

Vehicle-to-Everything (V2X) cooperation enables beyond-line-of-sight perception, mitigating occlusions in single-vehicle sensing. However, existing V2X benchmarks provide limited support for closed-loop evaluation and language-grounded supervision, hindering the development of vision-language models (VLMs) for end-to-end cooperative driving. To address these limitations, we introduce V2XBench, a simulation platform featuring synchronized ego–roadside sensing and closed-loop evaluation, together with Chat-V2XBench, a progressively structured VQA dataset for cooperative reasoning. Building upon this benchmark infrastructure, we propose AURORA, an end-to-end cooperative driving framework. Equipped with a dual-view perception architecture, AURORA mitigates spatial and semantic discrepancies across ego and roadside viewpoints through a query-level Cross-View Query Alignment and Fusion (CQAF) module. Leveraging the resulting unified tokens, a LoRA-adapted VLM bridges semantic reasoning and generative trajectory planning. Extensive closed-loop evaluations on V2XBench demonstrate that AURORA achieves state-of-the-art performance in heavily occluded scenarios, with a Route Completion rate of 98.21% and a Driving Score of 76.02, while requiring low roadside communication bandwidth. Ultimately, this work pioneers an extensible V2X–VLM paradigm, paving the way for next-generation cooperative autonomous driving.

## Overview

**V2XBench data platform**

![V2XBench data collection, cooperative annotations, and closed-loop evaluation](assets/v2xbench.png)

**AURORA model**

![AURORA architecture from ego and roadside perception through CQAF to trajectory planning](assets/aurora.png)

## News

- **2026-12-10** · V2XBench and the AURORA training code released.
- **2026-12-01** · Paper accepted to AAAI 2027.
- **2026-08-21** · Paper released on [arXiv](https://arxiv.org/abs/2608.21032).

## Currently Supported Features

- ✅ V2XBench synchronized ego and roadside dataset
- ✅ Offline open-loop evaluation for cooperative perception and trajectory planning
- ✅ Online closed-loop driving evaluation on 50 CARLA routes
- ✅ Chat-V2XBench question–answer annotations
- ✅ AURORA model and five-stage training pipeline

## Installation

```bash
git clone https://github.com/Xuyitao21/V2XBench-Aurora.git
cd V2XBench-Aurora
conda create -n aurora python=3.10 pip -y
conda activate aurora
conda install -y -c nvidia/label/cuda-11.8.0 cuda-toolkit=11.8.0

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install -v -e .
```

## Dataset Preparation

Download [V2XBench](https://huggingface.co/datasets/Xuyt21/v2xbench) and the [CARLA HD lane maps](https://huggingface.co/datasets/rethinklab/Bench2Drive-Map). Arrange the extracted files as follows. The repository already includes `data/splits/`.

```text
data/
├── V2Xbench/
│   ├── data/
│   │   └── <scenario>/<route>/
│   └── maps/
│       └── Town{01,02,03,04,05,10HD,12,13}_HD_map.npz
└── splits/
    ├── V2Xbench_base_train_val_split.json
    └── resampling_routes/
```

The map converter accepts both `Town10HD_HD_map.npz` and `Town10_HD_map.npz`.
Generate the train, validation, and map PKLs and the resampling labels in `data/infos/`.

```bash
python mmcv/datasets/prepare_V2Xbench.py --workers 8
python tools/build_seq_resample_labels.py
```

## Training

AURORA uses pretrained weights from [OmniDrive](https://github.com/NVlabs/OmniDrive).

- [Language-model weights](https://huggingface.co/exiawsh/pretrain_qformer/tree/main) → `ckpts/pretrain_qformer/`
- [Vision encoder and projector weights](https://github.com/NVlabs/OmniDrive/releases/download/v1.0/eva02_petr_proj.pth) → `ckpts/eva02_petr_proj.pth`

We train the model in five stages using eight GPUs.

```bash
# Stage 1_1: Train ego-view object detection and map perception.
tools/train_stage.sh 1_1

# Stage 1_2: Train roadside perception from the same vision initialization.
tools/train_stage.sh 1_2

# Stage 1_3: Merge both perception branches, then train cross-view fusion and vision-language alignment.
WORK=adzoo/aurora/work_dirs_V2Xbench
python adzoo/aurora/configs_V2Xbench/merge_weights.py \
    --ego "$WORK/aurora_stage1_1_train/latest.pth" \
    --roadside "$WORK/aurora_stage1_2_train/latest.pth" \
    --out "$WORK/aurora_stage1_2_train/stage1_3_init_weights.pth"
tools/train_stage.sh 1_3

# Stage 2: Train the waypoint-conditioned trajectory planner.
tools/train_stage.sh 2

# Stage 3: Jointly fine-tune VQA and trajectory planning.
tools/train_stage.sh 3
```

## Open-Loop Evaluation

Evaluate fused perception and trajectory planning together on the V2XBench validation set. Both sets of scores are written to `outputs/open_loop/metrics.json`.

```bash
CKPT=adzoo/aurora/work_dirs_V2Xbench/aurora_stage3_train/latest.pth
tools/eval_open_loop.sh "$CKPT" outputs/open_loop
```

## Closed-Loop Evaluation

Install the Linux build of [CARLA 0.9.15 and its AdditionalMaps package](https://github.com/carla-simulator/carla/releases/tag/0.9.15) under `carla/CARLA_0.9.15/` with Town12 available. Install the matching CARLA Python API in the AURORA environment, then evaluate the final checkpoint on all 50 Town12 routes.

```bash
export CARLA_ROOT="$PWD/carla/CARLA_0.9.15"
python -m pip install -r requirements-carla.txt
python -m pip install carla==0.9.15
CKPT=adzoo/aurora/work_dirs_V2Xbench/aurora_stage3_train/latest.pth
leaderboard_eval/scripts/run_custom50.sh "$CKPT" outputs/custom50
python leaderboard_eval/scripts/efficiency_smoothness_benchmark.py \
    --file outputs/custom50/results.json --metric_dir outputs/custom50/records
```

Driving Efficiency and Driving Smoothness use the [Bench2Drive evaluation script and metric definitions](https://github.com/Thinklab-SJTU/Bench2Drive/blob/main/tools/efficiency_smoothness_benchmark.py).
