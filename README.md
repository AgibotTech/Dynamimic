<div align="center">

# DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking

<p align="center">
  <a href="https://xccyue.github.io/DynaMimic/">
    <img src="https://img.shields.io/badge/Project-Page-brightgreen.svg" alt="Project Page">
  </a>
  <a href="https://arxiv.org/abs/2611.32944">
    <img src="https://img.shields.io/badge/arXiv-2611.32944-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://arxiv.org/html/2611.32944">
    <img src="https://img.shields.io/badge/Paper-HTML-blue.svg" alt="Paper HTML">
  </a>
  <a href="https://arxiv.org/pdf/2611.32944">
    <img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF">
  </a>
  <a href="https://github.com/xccyue/DynaMimic/releases">
    <img src="https://img.shields.io/badge/Data-Releases-orange.svg" alt="Dataset Releases">
  </a>
  <a href="supermimic/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License">
  </a>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB.svg" alt="Python 3.13">
</p>

<p align="center">
  Chaoyue Xing, Linyi Huang, Yiting He, Yixuan Yin, Siqi Hou, Yi Zhang, Liyuan Pan, Miaomiao Liu, Daqi Liu
</p>

</div>

---

## Overview

Official A3 humanoid code and dataset release for [**DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking**](https://arxiv.org/html/2611.32944).

**DynaMimic** introduces a differentiable, physics-informed world model for humanoid whole-body motion tracking. Rather than relying purely on implicit neural state transitions, DynaMimic explicitly predicts contact wrenches at candidate support links together with residual generalized forces and integrates future states through **closed-form Lagrangian forward dynamics**.

This repository provides:
- Unified training and evaluation code for **DynaMimic** and the **SuperMimic** baseline on the 29-DoF **A3** humanoid robot.
- Preprocessed 50 Hz A3 motion and terrain datasets (**LAFAN**, **Parkour**, and **GRAIL**).
- Scripts for **Unseen LAFAN1 Subject-5** generalization and **off-policy A3 SONIC world model state-action rollout error** evaluation.

## Repository Structure

```text
DynaMimic/
├── docs/                        # Project webpage (GitHub Pages: main / docs)
│   ├── index.html
│   └── assets/                  # Paper figures & 1080p demo video
├── supermimic/                  # Training, world models (SuperMimic / DynaMimic), actor, A3 task & tests
├── mjlab/                       # MuJoCo Warp simulation & tracking environment
├── data/                        # Dataset documentation & SHA256 checksums
│   ├── README.md
│   └── SHA256SUMS.txt
└── scripts/
    ├── split_lafan_subject5.py  # LAFAN1 Subject 1–4 train / Subject 5 unseen test split
    ├── eval_lafan_subject5.py   # Unseen Subject-5 evaluation (Clean + DR/Noise + On-Policy WM)
    └── eval_sonic_wm_error.py   # Off-policy A3 SONIC state-action world model error evaluation
```

## Installation

Python 3.13 and [`uv`](https://docs.astral.sh/uv/) are recommended:

```bash
cd supermimic
uv sync
```

Verify the installation with the unit test suite:

```bash
cd supermimic
uv run pytest -q
```

## Datasets

Download the three release archives from [GitHub Releases](https://github.com/xccyue/DynaMimic/releases) and extract them under `data/` (see [`data/README.md`](data/README.md) for checksum verification):

```bash
tar -xzf a3_lafan_data.tar.gz -C data/
tar -xzf a3_parkour_data.tar.gz -C data/
tar -xzf a3_grail_data.tar.gz -C data/
```

| Dataset | Clips | Frames (50 Hz) | Terrain | Default `--env-input` |
|---|---:|---:|---|---|
| `lafan` | 60 | 639,361 | Flat ground | `none` |
| `parkour` | 22 | 9,018 | `terrain_atlas.npz` | `heightmap` |
| `grail` | 9,736 | 4,858,264 | `terrain_bank.npz` | `heightmap` |

## Training

Launch training with `supermimic/train.sh {supermimic|dynamimic} RUN_DIR [options]`:

```bash
# LAFAN (flat ground)
./supermimic/train.sh supermimic runs/lafan_supermimic --dataset lafan --runner.max-learner-cycles 40000
./supermimic/train.sh dynamimic  runs/lafan_dynamimic  --dataset lafan --runner.max-learner-cycles 40000

# Parkour (terrain heightmap)
./supermimic/train.sh supermimic runs/parkour_supermimic --dataset parkour --runner.max-learner-cycles 40000
./supermimic/train.sh dynamimic  runs/parkour_dynamimic  --dataset parkour --runner.max-learner-cycles 40000

# GRAIL (terrain heightmap)
./supermimic/train.sh supermimic runs/grail_supermimic --dataset grail --runner.max-learner-cycles 40000
./supermimic/train.sh dynamimic  runs/grail_dynamimic  --dataset grail --runner.max-learner-cycles 40000
```

## Unseen LAFAN1 Subject-5 Benchmark

### 1. Construct the Subject-5 Split

Split LAFAN1 into Subjects 1–4 for training (50 clips / 523,390 frames) and held-out Subject 5 for zero-shot testing (10 clips / 115,971 frames, 236 non-overlapping 10 s segments):

```bash
python scripts/split_lafan_subject5.py \
  --src data/lafan \
  --train-out data/lafan_train_s1234 \
  --test-out data/lafan_test_s5
```

### 2. Train on Subjects 1–4

```bash
./supermimic/train.sh supermimic runs/lafan_s1234_supermimic \
  --dataset lafan --motion-file data/lafan_train_s1234/motion_cache.json --runner.max-learner-cycles 40000

./supermimic/train.sh dynamimic runs/lafan_s1234_dynamimic \
  --dataset lafan --motion-file data/lafan_train_s1234/motion_cache.json --runner.max-learner-cycles 40000
```

### 3. Evaluate on Unseen Subject-5

Run Clean, 5-seed Domain Randomization + Observation Noise, and On-Policy World Model rollout evaluation on the held-out Subject-5 split:

```bash
PYTHONPATH=supermimic/src:mjlab/src python scripts/eval_lafan_subject5.py \
  --method dynamimic \
  --actor-ckpt runs/lafan_s1234_dynamimic/logs/<exp>/<run>/actor.pt \
  --wm-ckpt runs/lafan_s1234_dynamimic/logs/<exp>/<run>/world_model.pt \
  --test-manifest data/lafan_test_s5/motion_cache.json \
  --output results/eval_s5_dynamimic.json
```

(Pass `--method supermimic` with the SuperMimic checkpoints to evaluate the baseline.)

## Off-Policy World Model State-Action Error Evaluation (A3 SONIC)

To evaluate world model open-loop rollout error without policy bias, roll out a frozen external **A3 SONIC** tracking policy on the test motions to collect identical `(state, action)` windows and score both world models on the exact same trajectories:

```bash
# 1. Roll out frozen A3 SONIC, save (state, action) windows, and evaluate DynaMimic world model
PYTHONPATH=supermimic/src:mjlab/src python scripts/eval_sonic_wm_error.py \
  --method dynamimic \
  --wm-ckpt runs/lafan_s1234_dynamimic/logs/<exp>/<run>/world_model.pt \
  --test-manifest data/lafan_test_s5/motion_cache.json \
  --sonic-ckpt /path/to/a3_sonic/model_step_100000.pt \
  --sonic-code-root /path/to/a3_sonic_package \
  --horizon 7 --stride 8 \
  --save-windows results/sonic_s5_windows_h7.pt \
  --output results/wm_err_sonic_dynamimic_h7.json

# 2. Reuse the exact same A3 SONIC (state, action) windows to evaluate SuperMimic world model
PYTHONPATH=supermimic/src:mjlab/src python scripts/eval_sonic_wm_error.py \
  --method supermimic \
  --wm-ckpt runs/lafan_s1234_supermimic/logs/<exp>/<run>/world_model.pt \
  --test-manifest data/lafan_test_s5/motion_cache.json \
  --windows-file results/sonic_s5_windows_h7.pt \
  --horizon 7 \
  --output results/wm_err_sonic_supermimic_h7.json
```

> For long-horizon (32-step / 0.64 s) open-loop rollout evaluation on LAFAN, pass `--horizon 32 --stride 32` (and `--test-manifest data/lafan/motion_cache.json` or `data/lafan_test_s5/motion_cache.json`).

## Citation

If you find this repository or paper useful in your research, please cite:

```bibtex
@article{xing2026dynamimic,
  title={DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking},
  author={Xing, Chaoyue and Huang, Linyi and He, Yiting and Yin, Yixuan and Hou, Siqi and Zhang, Yi and Pan, Liyuan and Liu, Miaomiao and Liu, Daqi},
  journal={arXiv preprint arXiv:2611.32944},
  year={2026}
}
```

## Acknowledgements

This codebase builds upon [SuperMimic](https://arxiv.org/abs/2610.28480) and [mjlab](mjlab/README.md).

## License

Released under the [Apache License 2.0](supermimic/LICENSE).
