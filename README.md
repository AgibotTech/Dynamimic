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
  Chaoyue Xing<sup>1,2</sup>, Linyi Huang<sup>3</sup>, Yiting He<sup>2,3</sup>, Yixuan Yin<sup>2,4</sup>, Siqi Hou<sup>1</sup>, Yi Zhang<sup>2</sup>, Liyuan Pan<sup>4</sup>, Miaomiao Liu<sup>1</sup>, Daqi Liu<sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>The Australian National University &nbsp;&nbsp;
  <sup>2</sup>AgiBot &nbsp;&nbsp;
  <sup>3</sup>The Hong Kong University of Science and Technology (Guangzhou) &nbsp;&nbsp;
  <sup>4</sup>Beijing Institute of Technology
</p>

</div>

---

## Overview

Official A3 humanoid code and dataset release for [**DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking**](https://arxiv.org/html/2611.32944).

**DynaMimic** introduces a differentiable, physics-informed world model for humanoid whole-body motion tracking. Rather than relying purely on implicit neural state transitions, DynaMimic explicitly predicts contact wrenches at candidate support links together with residual generalized forces and integrates future states through **closed-form Lagrangian forward dynamics**.

This repository provides:
- Unified training code for **DynaMimic** and the **SuperMimic** baseline on the 29-DoF **A3** humanoid robot.
- Preprocessed 50 Hz A3 motion and terrain datasets (**LAFAN**, **Parkour**, and **GRAIL**).
- Shared-action 32-step world-model prediction evaluation under **A3 SONIC** (Supplementary Sec. C.2 / Table S4).

## Repository Structure

```text
DynaMimic/
├── docs/                       # Project webpage (GitHub Pages: main / docs)
│   ├── index.html
│   └── assets/                 # Paper figures & 1080p demo video
├── supermimic/                 # Training, world models (SuperMimic / DynaMimic), actor, A3 task & tests
├── mjlab/                      # MuJoCo Warp simulation & tracking environment
├── data/                       # Dataset documentation & SHA256 checksums
│   ├── README.md
│   └── SHA256SUMS.txt
└── scripts/
    └── eval_sonic_wm_error.py  # 32-step world-model evaluation on A3 SONIC trajectories (Supp. Sec. C.2)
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

## World-Model Evaluation under A3 SONIC (Supplementary Sec. C.2)

To compare world-model open-loop state prediction error over 32 control steps (0.64 s, 20 ms/step) on identical initial states and recorded actions from a frozen **A3 SONIC** policy on full 10-second LAFAN1 windows (Supplementary Sec. C.2, Table S4 / Figure S1):

```bash
# 1. Roll out frozen A3 SONIC on LAFAN1 full 10 s windows, save completed (state, action) windows,
#    and evaluate the DynaMimic world model over 32 steps (reporting horizons 1, 4, 7, 16, 32)
PYTHONPATH=supermimic/src:mjlab/src python scripts/eval_sonic_wm_error.py \
  --method dynamimic \
  --wm-ckpt runs/lafan_dynamimic/logs/<exp>/<run>/world_model.pt \
  --test-manifest data/lafan/motion_cache.json \
  --sonic-ckpt /path/to/a3_sonic/model_step_100000.pt \
  --sonic-code-root /path/to/a3_sonic_package \
  --horizon 32 \
  --save-windows results/sonic_lafan_windows_h32.pt \
  --output results/wm_err_sonic_dynamimic_h32.json

# 2. Reuse the exact same A3 SONIC (state, action) windows to evaluate SuperMimic
PYTHONPATH=supermimic/src:mjlab/src python scripts/eval_sonic_wm_error.py \
  --method supermimic \
  --wm-ckpt runs/lafan_supermimic/logs/<exp>/<run>/world_model.pt \
  --test-manifest data/lafan/motion_cache.json \
  --windows-file results/sonic_lafan_windows_h32.pt \
  --horizon 32 \
  --output results/wm_err_sonic_supermimic_h32.json
```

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
