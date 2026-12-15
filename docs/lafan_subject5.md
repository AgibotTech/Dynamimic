# LAFAN1 Subject 5

Train on the 50 recordings from Subjects 1–4 (523,390 frames) and evaluate on
the 10 recordings from Subject 5 (115,971 frames). Each recording starts a new
sequence of 500-step segments at 50 Hz. Including each shorter final segment
gives **236 evaluation episodes**.

## Split the data

Run from the repository root after [installation](../README.md#installation).
Extract [a3_lafan_data.tar.gz](https://github.com/AgibotTech/Dynamimic/releases/tag/v1.0.0)
under `data/`.

```bash
source supermimic/.venv/bin/activate
python scripts/split_lafan_subject5.py
```

The [split script](../scripts/split_lafan_subject5.py) writes
`data/lafan_train_s1234/` and `data/lafan_test_s5/`. It preserves the recording
order, frame rate and joint ordering of the released A3 cache.

## Train and evaluate

The [training launcher](../scripts/train_lafan_subject5.sh) runs the selected
method for 40,000 learner cycles. The [evaluator](../scripts/eval_lafan_subject5.py)
loads the actor and world model from that run. For a single run, use the following commands.

```bash
./scripts/train_lafan_subject5.sh dynamimic 42
python scripts/eval_lafan_subject5.py --method dynamimic \
  --checkpoint runs/lafan_s1234_dynamimic_s42 \
  --output results/s5/dynamimic_s42.json
```

To reproduce the full comparison from scratch, run both methods across five seeds.

```bash
set -e
for seed in 42 43 44 45 46; do
  for method in supermimic dynamimic; do
    ./scripts/train_lafan_subject5.sh "$method" "$seed"
    python scripts/eval_lafan_subject5.py --method "$method" \
      --checkpoint "runs/lafan_s1234_${method}_s${seed}" \
      --output "results/s5/${method}_s${seed}.json"
  done
done
python scripts/summarize_lafan_subject5.py results/s5 > results/s5_summary.json
```

For existing checkpoints, run just the evaluation and summary commands.
The evaluator also accepts `--actor-ckpt` and `--wm-ckpt` together.

## Tracking results

Each entry gives the mean ± sample standard deviation over the five training seeds.
Global and pelvis-relative MPJPE use millimeters. The [results JSON](../results/lafan_subject5_40k.json)
includes the individual clean scores and paired comparisons.

| Setting | Method | Completion (%) ↑ | Return ↑ | Global MPJPE ↓ | Pelvis-relative MPJPE ↓ |
|---|---|---:|---:|---:|---:|
| Clean | SuperMimic | **95.85 ± 0.82** | 0.7538 ± 0.0075 | 691.56 ± 86.16 | 53.75 ± 1.30 |
| Clean | DynaMimic | 95.42 ± 1.63 | **0.7621 ± 0.0082** | **588.04 ± 37.67** | **52.93 ± 0.63** |
| DR + noise | SuperMimic | 95.03 ± 1.05 | 0.7418 ± 0.0082 | 698.82 ± 89.22 | 55.00 ± 1.41 |
| DR + noise | DynaMimic | **95.41 ± 0.87** | **0.7518 ± 0.0075** | **611.83 ± 35.90** | **54.12 ± 0.38** |

- **Clean** uses friction 1.0, zero center-of-mass and encoder offsets, and clean observations.
- **DR + noise** uses five trials per segment (1,180 episodes per training seed).
  Friction ranges from 0.3 to 1.2, encoder bias spans ±0.01 rad, and torso
  center-of-mass offsets span ±2.5, ±5 and ±5 cm along the three axes.
  The actor also receives noisy proprioception and motion goals.
- **Completion** requires finishing the segment with absolute root height error
  at most 0.25 m and absolute root rotation matrix element error |ΔRzz| at most 0.8.
  The evaluator pools position errors over executed frames and normalizes total
  reward by the maximum reward over all planned steps.
- **Paired evaluation** uses segments both methods complete for the same training
  seed and trial. Clean global MPJPE is 676.32 ± 83.76 mm for SuperMimic and
  572.03 ± 39.01 mm for DynaMimic. With DR and noise, the corresponding values
  are 689.54 ± 91.14 mm and 597.06 ± 32.26 mm.

## World-model prediction

Each model predicts seven steps (140 ms) from a measured state and seven
recorded actions. Windows start every eight steps and end before the segment
boundary or failure. Errors are whole-body MPJPE in mm.

| Action source | World model | Step 1 ↓ | Mean over steps 1–7 ↓ | Step 7 ↓ |
|---|---|---:|---:|---:|
| Own policy | SuperMimic | **0.522 ± 0.017** | 3.133 ± 0.139 | 6.099 ± 0.281 |
| Own policy | DynaMimic | 0.602 ± 0.010 | **2.484 ± 0.027** | **4.498 ± 0.048** |
| Shared A3 SONIC | SuperMimic | 0.547 ± 0.004 | 3.439 ± 0.066 | 6.813 ± 0.151 |
| Shared A3 SONIC | DynaMimic | **0.546 ± 0.003** | **2.113 ± 0.015** | **3.793 ± 0.031** |

The tracking evaluation above includes own-policy prediction. For the shared
comparison, a frozen A3 SONIC policy (`a3_fast`, step 100,000) generated
**11,678 windows**. Every model received the same states, actions and simulation
context. Set `SONIC_CODE` to the external package providing `sonic_routes` and
`sonic_global` and `SONIC_CKPT` to its checkpoint. Collect once using the A3
simulation configuration, then replay the saved windows across models.

```bash
python scripts/eval_lafan_subject5.py --method supermimic \
  --checkpoint runs/lafan_s1234_supermimic_s42 \
  --sonic-code-root "$SONIC_CODE" --sonic-ckpt "$SONIC_CKPT" \
  --save-windows results/s5_sonic.pt --output results/s5_sonic_rollout.json

for seed in 42 43 44 45 46; do
  for method in supermimic dynamimic; do
    run="runs/lafan_s1234_${method}_s${seed}"
    python scripts/eval_sonic_wm_error.py --method "$method" \
      --wm-ckpt "$run"/logs/*/*/world_model.pt \
      --test-manifest data/lafan_test_s5/motion_cache.json \
      --windows-file results/s5_sonic.pt --horizon 7 \
      --output "results/sonic_${method}_s${seed}.json"
  done
done
```

Use the first, mean and last values of `per_step_global_mpjpe_mm` in each
replay report, then compute the mean and sample standard deviation across seeds.
