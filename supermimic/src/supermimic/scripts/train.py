from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
  setup_device,
)
from supermimic.tasks.dataset import DatasetOptions, resolve_dataset
from supermimic.tasks.terrain_tracking import configure_terrain
from supermimic.tasks.phys_contacts import configure_phys_contacts


@dataclass
class TrainConfig(DatasetOptions):
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  run_dir: str | None = None
  num_envs: int = 4096
  device: str | None = None
  registry_name: str | None = "supermimic/wandb-registry-motions/lafan_run1_subject5"
  motion_file: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=SuperMimicRunnerCfg(),
    )


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task}")

  args.motion_file, atlas, observe = resolve_dataset(args, args.motion_file)
  if (args.dataset or atlas or observe) and chosen_task != "SuperMimic-GenCoord-A3-Vibe":
    raise ValueError("Terrain presets require the A3 VIBE task")
  if args.motion_file:
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        str(Path(p.strip()).expanduser().resolve()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = str(Path(args.motion_file).expanduser().resolve())
    args.registry_name = None
    print(f"[INFO] Using local motion file: {args.motion_file}")
  else:
    motion_file = download_registry_motions(args.registry_name)
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )

  if chosen_task == "SuperMimic-GenCoord-A3-Vibe":
    configure_terrain(args.env, atlas, observe)
    configure_phys_contacts(args.env, terrain_body=atlas is not None)
    print(f"[INFO] Dataset={args.dataset or 'custom'} terrain={atlas or 'plane'} env_input={'heightmap' if observe else 'none'}")
    if torch.device(device).type == "cuda":
      torch.backends.cuda.preferred_linalg_library("cusolver")
  elif args.runner.world_model_backend == "phys":
    raise ValueError("DynaMimic requires SuperMimic-GenCoord-A3-Vibe")

  if args.run_dir:
    Path(args.run_dir).mkdir(parents=True, exist_ok=True)
    os.chdir(args.run_dir)
  env = create_env(args.env, args.num_envs, device)

  if chosen_task == "SuperMimic-GenCoord-A3-Vibe":
    env.unwrapped.dataset_settings = {
      "dataset": args.dataset, "motion_file": args.env.commands["motion"].motion_file,
      "terrain_atlas": atlas, "env_input": "heightmap" if observe else "none",
    }

  runner = SuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    registry_name=args.registry_name,
    device=device,
  )

  runner.run()


if __name__ == "__main__":
  main()
