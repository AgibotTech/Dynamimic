"""Evaluate a frozen A3 policy and its world model on complete motions."""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "supermimic/src"), str(ROOT / "mjlab/src")]


def parse_args():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--method", choices=["dynamimic", "supermimic"], required=True)
  parser.add_argument(
    "--dataset", choices=["lafan", "hard18", "parkour", "grail"], required=True
  )
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument(
    "--checkpoint",
    type=Path,
    help="Run, checkpoint directory or actor.pt with sibling world_model.pt",
  )
  source.add_argument(
    "--actor-ckpt",
    "--actor-pt",
    type=Path,
    help="Policy file. Omit --wm-ckpt for tracking only",
  )
  parser.add_argument(
    "--wm-ckpt", "--wm-pt", type=Path, help="World-model file paired with --actor-ckpt"
  )
  parser.add_argument(
    "--data-root",
    type=Path,
    default=Path(os.getenv("DYNAMIMIC_DATA_ROOT", ROOT / "data")),
  )
  parser.add_argument(
    "--env-input", choices=["auto", "none", "heightmap"], default="auto"
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=901)
  parser.add_argument(
    "--batch-size", type=int, default=2048, help="Maximum number of parallel clips"
  )
  parser.add_argument(
    "--output", type=Path, help="Default: results/<dataset>_<method>.json"
  )
  args = parser.parse_args()
  if args.checkpoint and args.wm_ckpt:
    parser.error("Use --wm-ckpt together with --actor-ckpt")
  if args.batch_size < 1:
    parser.error("--batch-size must be positive")
  if args.output is None:
    suffix = "_tracking" if args.actor_ckpt and not args.wm_ckpt else ""
    args.output = Path("results") / f"{args.dataset}_{args.method}{suffix}.json"
  if args.output.suffix != ".json":
    parser.error("--output must be a JSON path")
  return args


def seed_rngs(seed):
  import numpy as np
  import torch

  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)


def evaluate(args, tmp):
  import numpy as np
  import supermimic.tasks  # noqa: F401
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.torch import configure_torch_backends
  from supermimic.evaluation import hard18_cache, rollout, select_checkpoints, summarize
  from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
  )
  from supermimic.tasks.dataset import DatasetOptions, resolve_dataset
  from supermimic.tasks.phys_contacts import configure_phys_contacts
  from supermimic.tasks.terrain_tracking import configure_terrain

  actor_path, wm_path = select_checkpoints(
    args.checkpoint, args.actor_ckpt, args.wm_ckpt
  )
  print(f"Actor: {actor_path}\nWorld model: {wm_path or 'tracking only'}", flush=True)
  dataset = "lafan" if args.dataset == "hard18" else args.dataset
  settings = actor_path.parent / "dataset.json"
  training = json.loads(settings.read_text()) if settings.is_file() else {}
  if training.get("dataset") not in (None, dataset):
    raise ValueError("Checkpoint dataset does not match the requested benchmark")
  env_input = (
    training.get("env_input", "auto") if args.env_input == "auto" else args.env_input
  )
  options = DatasetOptions(
    dataset=dataset, data_root=args.data_root, env_input=env_input
  )
  source, atlas, observe = resolve_dataset(
    options, str(args.data_root / dataset / "motion_cache.json")
  )
  motion = Path(source).resolve(strict=True)
  if args.dataset == "hard18":
    motion = hard18_cache(motion, tmp)
  meta = json.loads(motion.read_text())
  total = len(meta["names"])
  expected = {
    "lafan": (60, 639361),
    "hard18": (18, 30038),
    "parkour": (22, 9018),
    "grail": (9736, 4858264),
  }
  lengths = np.load(motion.parent / meta["arrays"]["clip_len"], allow_pickle=False)
  if (
    (total, int(lengths.sum())) != expected[args.dataset]
    or meta["control_dt"] != 0.02
    or not np.array_equal(lengths, meta.get("clip_lens", lengths))
  ):
    raise ValueError("Expected the complete 50 Hz A3 benchmark cache")
  configure_torch_backends()
  torch.set_grad_enabled(False)
  if args.device.startswith("cuda"):
    torch.backends.cuda.preferred_linalg_library("cusolver")
  seed_rngs(args.seed)
  cfg = load_env_cfg("SuperMimic-GenCoord-A3-Vibe", play=True)
  cfg.scene.num_envs = batch = min(total, args.batch_size)
  cfg.seed = args.seed
  cfg.auto_reset = False
  cmd = cfg.commands["motion"]
  cmd.motion_file = str(motion)
  cmd.sampling_mode = "external"
  cmd.resampling_time_range = (1e9, 1e9)
  cmd.pose_range, cmd.velocity_range, cmd.joint_position_range = {}, {}, (0.0, 0.0)
  for group in cfg.observations.values():
    group.enable_corruption = False
  configure_terrain(cfg, atlas, observe)
  backend = "phys" if args.method == "dynamimic" else "mlp"
  # Both methods use the same simulator sensors, including ground contacts.
  configure_phys_contacts(cfg, terrain_body=atlas is not None)
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    runner = SuperMimicRunnerCfg(
      actor_obs="proprio",
      history_length=10,
      world_model_backend=backend,
      phys_max_contact_force_bw=float(training.get("phys_max_contact_force_bw") or 0),
    )
    wm = build_world_model(runner, RslRlVecEnvWrapper(env), args.device)
    if wm_path is not None:
      wm.load_bundle(torch.load(wm_path, map_location=args.device, weights_only=True))
    wm.dynamics.eval()
    actor = build_actor(runner, wm, args.device)
    actor.load_state_dict(
      torch.load(actor_path, map_location=args.device, weights_only=True), strict=True
    )
    actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})
    actor.eval()
    weights = (
      {
        k: 1.0 / getattr(runner.wm, field) ** 2
        for k, field in wm.representation.LOSS_WEIGHT_CONFIG.items()
      }
      if wm_path
      else None
    )
    rows = []
    totals = torch.zeros(7, dtype=torch.float64, device=args.device)
    windows = rejected = 0
    for first in range(0, total, batch):
      clip_ids = range(first, min(first + batch, total))
      # Each batch uses its first clip's zero-based index as the seed offset.
      seed_rngs(args.seed + first)
      clips, losses, n, skipped = rollout(env, actor, wm, weights, clip_ids)
      rows.extend(clips)
      totals += losses
      windows += n
      rejected += skipped
      print(f"Evaluated {len(rows)}/{total} clips", flush=True)
    return dict(
      method=args.method,
      dataset=args.dataset,
      seed=args.seed,
      batch_size=batch,
      env_input="heightmap" if observe else "none",
      actor_ckpt=str(actor_path),
      wm_ckpt=str(wm_path) if wm_path else None,
      summary=summarize(rows, totals.tolist() if wm_path else None, windows, rejected),
      per_clip=rows,
    )
  finally:
    env.close()


if __name__ == "__main__":
  args = parse_args()
  os.environ.setdefault("MUJOCO_GL", "egl")
  with TemporaryDirectory() as tmp:
    result = evaluate(args, Path(tmp))
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(json.dumps(result["summary"], indent=2))
  print(f"Saved {args.output}")
