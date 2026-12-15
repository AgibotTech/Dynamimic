<div align="center">

# DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking

<p align="center">
  <a href="https://xccyue.github.io/DynaMimic-site/">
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
  <a href="https://github.com/AgibotTech/Dynamimic/releases/tag/v1.0.0">
    <img src="https://img.shields.io/badge/Data-Releases-orange.svg" alt="Dataset Releases">
  </a>
  <a href="LICENSE">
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
- Full-clip tracking and seven-step world-model evaluation on LAFAN1, Hard-18, Parkour, and GRAIL.
- Shared-action 32-step world-model prediction evaluation under **A3 SONIC** (Table S4).

## Repository Structure

```text
DynaMimic/
├── supermimic/                 # Training, world models (SuperMimic / DynaMimic), actor, A3 task & tests
├── mjlab/                      # MuJoCo Warp simulation & tracking environment
├── data/                       # Dataset documentation & SHA256 checksums
│   ├── README.md
│   └── SHA256SUMS.txt
└── scripts/
    ├── eval.py                 # A3 tracking and seven-step world-model evaluation
    └── eval_sonic_wm_error.py  # 32-step prediction on shared A3 SONIC trajectories
```

## Installation

Python 3.13 and [`uv`](https://docs.astral.sh/uv/) are recommended:

```bash
(cd supermimic && uv sync)
```

Verify the installation with the unit test suite:

```bash
(cd supermimic && uv run pytest -q)
```

## Datasets

Download the three release archives from [GitHub Releases](https://github.com/AgibotTech/Dynamimic/releases/tag/v1.0.0) and extract them under `data/` (see [`data/README.md`](data/README.md) for checksum verification):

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

## Evaluation

Run the following commands from the repository root after training. The release contains code and datasets. **Pretrained weights are not included.** The evaluator reads local checkpoints and writes a JSON summary and per-clip results under `results/`. It does not need W&B.

### Choose a checkpoint

Activate the environment once. Use `--checkpoint` to select a training run or the directory containing `actor.pt` and `world_model.pt`.

```bash
source supermimic/.venv/bin/activate
python scripts/eval.py --method dynamimic --dataset lafan --checkpoint runs/lafan_dynamimic
```

The evaluator looks under `logs/*/*/` when the run directory has no direct pair. If multiple pairs exist, it lists the candidates. Choose one directory, or specify the two files from the same training snapshot explicitly.

```bash
# Set CKPT to the exact checkpoint directory you want to evaluate.
CKPT=runs/lafan_dynamimic/logs/SuperMimic-GenCoord-A3-Vibe/YOUR_RUN
python scripts/eval.py --method dynamimic --dataset lafan \
  --actor-ckpt "$CKPT/actor.pt" --wm-ckpt "$CKPT/world_model.pt" \
  --output results/lafan_selected.json

# Tracking only. The report sets world-model errors to null.
python scripts/eval.py --method dynamimic --dataset lafan --actor-ckpt "$CKPT/actor.pt"
```

`--actor-pt` and `--wm-pt` are aliases for the file options. `--checkpoint "$CKPT/actor.pt"` uses the adjacent `world_model.pt` as well. The critic is unnecessary. Use the 10-frame proprioceptive policy configuration in `train.sh`.

### Evaluate the benchmarks

```bash
for method in dynamimic supermimic; do
  python scripts/eval.py --method "$method" --dataset lafan   --checkpoint "runs/lafan_${method}"
  python scripts/eval.py --method "$method" --dataset hard18  --checkpoint "runs/lafan_${method}"
  python scripts/eval.py --method "$method" --dataset parkour --checkpoint "runs/parkour_${method}"
  python scripts/eval.py --method "$method" --dataset grail   --checkpoint "runs/grail_${method}"
done
```

| `--dataset` | Motions | Evaluation scope |
|---|---:|---|
| `lafan` | 60 | Each complete LAFAN1 recording |
| `hard18` | 18 | Challenging intervals extracted from LAFAN1, with both endpoints included |
| `parkour` | 22 | Full clips on the Parkour terrain atlas |
| `grail` | 9,736 | Full clips with the corresponding terrain from the GRAIL bank |

Hard-18 uses the LAFAN checkpoint. The evaluator extracts the [18 intervals](supermimic/src/supermimic/evaluation.py) into a temporary cache (30,038 frames at 50 Hz). Each interval starts from its own first reference pose and velocity and runs until its last frame or an earlier failure. Intervals from the same recording are initialized independently. Hard-18 overlaps the LAFAN1 training motions.

Use `--data-root` to change the dataset location, `--device cuda:1` to choose a GPU, or reduce `--batch-size` (default 2048) to save GPU memory. Terrain observations follow the actor directory's `dataset.json` when available and otherwise use the dataset defaults above. For a SuperMimic baseline trained without heightmaps, pass `--env-input none` to keep the physical terrain while removing the heightmap input.

### Metrics

Following [Sections 4.1 and 4.2 of the paper](https://arxiv.org/html/2611.32944), tracking and world-model prediction use the same policy trajectory for each full motion or Hard-18 interval. Seven-step prediction windows do not reset the simulator.

- Each motion starts at its first reference pose and velocity with clean observations. Both methods record ground contacts. The evaluator seeds Python, NumPy and PyTorch at startup (default 901) and again before each batch using the base seed plus the zero-based index of its first clip. Keep the same batch size when comparing runs.
- Completion requires reaching the last frame without a simultaneous failure. Scoring stops at the first termination of each clip.
- **Normalized return** divides each accumulated reward by the maximum reward over the full planned duration. An early failure contributes zero reward for the remaining steps.
- **Tracking errors** use 14 links. Global MPJPE and pelvis-relative MPJPE are in mm. Velocity error is in mm/frame and acceleration error uses consecutive velocity differences in mm/frame². Errors average over the executed prefix, then equally across clips. Acceleration requires at least two transitions.
- **Seven-step world-model MSE** uses the same channel weights as training. Every eight steps, the model starts from a measured state and recursively predicts seven states using the policy's recorded actions. Windows containing a terminal transition are excluded. Each valid window and horizon has equal weight.
- A nonfinite action, state or tracking value ends that clip with reason `nonfinite`. Only the finite prefix is scored. A nonfinite prediction removes the entire seven-step window from MSE. When either occurs, the summary reports `numeric_fault_clips` and `wm_nonfinite_windows`. Errors with no valid samples are `null`. Frame or terrain mismatches stop the evaluation.
- The JSON includes completion counts, per-horizon MSE, and each clip's executed length and termination reason. The evaluator respects the environment's `TORCH_COMPILE_DISABLE` setting. Compilation and GPU simulation can affect trajectories, especially on long motions. Use distinct `--output` paths to preserve repeated evaluations.

## World-Model Evaluation under A3 SONIC

This separate test compares open-loop predictions over 32 control steps (0.64 s) using identical initial states and recorded actions. Collect full 10-second LAFAN1 segments once with a frozen A3 SONIC policy, then reuse the same windows for both methods. The script reports MPJPE at steps 1, 4, 7, 16 and 32 (Table S4 and Figure S1).

Collection requires an external A3 SONIC checkpoint and a Python package providing `sonic_routes` and `sonic_global`. If you already have a windows file, pass `--windows-file` for each method to skip collection. Fresh simulations can produce a different set of successful segments.

```bash
# Set these paths to your own model files and SONIC package.
DYN_WM=/path/to/dynamimic/world_model.pt
SUP_WM=/path/to/supermimic/world_model.pt
SONIC_CKPT=/path/to/a3_sonic/model_step_100000.pt
SONIC_CODE=/path/to/a3_sonic_package

python scripts/eval_sonic_wm_error.py \
  --method dynamimic --wm-ckpt "$DYN_WM" \
  --test-manifest data/lafan/motion_cache.json \
  --sonic-ckpt "$SONIC_CKPT" --sonic-code-root "$SONIC_CODE" \
  --horizon 32 --save-windows results/sonic_lafan_windows_h32.pt \
  --output results/wm_err_sonic_dynamimic_h32.json

python scripts/eval_sonic_wm_error.py \
  --method supermimic --wm-ckpt "$SUP_WM" \
  --test-manifest data/lafan/motion_cache.json \
  --windows-file results/sonic_lafan_windows_h32.pt \
  --horizon 32 --output results/wm_err_sonic_supermimic_h32.json
```

## Generalization to Unseen Motions

We train on LAFAN1 Subjects 1–4 and evaluate on all 10 recordings from Subject 5.
Across five training seeds, DynaMimic reduces global tracking error by **15.0%**
on clean segments and **12.4%** with domain randomization and observation noise.

We also evaluate both world models on Subject 5 using a frozen **A3 SONIC** policy
that neither model encountered during training. Both models start from the same
initial states and replay the same recorded actions across 11,678 seven-step windows.
Compared with SuperMimic, DynaMimic reduces mean prediction MPJPE over all seven
steps by **38.6%** and final-step MPJPE by **44.3%**.

| Evaluation | Metric (mm) ↓ | SuperMimic | DynaMimic |
|---|---|---:|---:|
| Clean tracking | Global MPJPE | 691.56 ± 86.16 | **588.04 ± 37.67** |
| Randomized tracking | Global MPJPE | 698.82 ± 89.22 | **611.83 ± 35.90** |
| Shared A3 SONIC actions | Mean MPJPE over steps 1–7 | 3.439 ± 0.066 | **2.113 ± 0.015** |
| Shared A3 SONIC actions | Step 7 MPJPE | 6.813 ± 0.151 | **3.793 ± 0.031** |

[Split, train and evaluate](docs/lafan_subject5.md)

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

Released under the [Apache License 2.0](LICENSE).
