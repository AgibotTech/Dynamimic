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
- Unified training code for **DynaMimic** and the **SuperMimic** baseline on the 29-DoF **A3** humanoid robot.
- Preprocessed 50 Hz A3 motion and terrain datasets (**LAFAN**, **Parkour**, and **GRAIL**).

> Checkpoints are not included in this repository. Large binary dataset archives (`a3_lafan_data.tar.gz`, `a3_parkour_data.tar.gz`, `a3_grail_data.tar.gz`) are distributed via [GitHub Releases](https://github.com/xccyue/DynaMimic/releases); see [`data/README.md`](data/README.md).

## Repository Structure

```text
DynaMimic/
├── docs/                  # Project webpage (GitHub Pages: main / docs)
│   ├── index.html
│   └── assets/            # Paper figures & 1080p demo video
├── supermimic/            # Training, world models (SuperMimic / DynaMimic), actor, A3 task & tests
├── mjlab/                 # MuJoCo Warp simulation & tracking environment
└── data/                  # Dataset documentation & SHA256 checksums
    ├── README.md
    └── SHA256SUMS.txt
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
