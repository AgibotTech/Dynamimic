"""Evaluate 32-step open-loop world-model prediction error under A3 SONIC (Table S4).

Supports two modes:
1. Roll out a frozen external A3 SONIC policy on full 10-second LAFAN1 windows (`--sonic-ckpt`
   and `--sonic-code-root`), keep the completed windows (matching Table S4), and optionally save
   the identical `(states, actions, context)` trajectories via `--save-windows`.
2. Load previously saved `(states, actions, context)` windows via `--windows-file` and score
   another world model (e.g., SuperMimic vs. DynaMimic) on the exact same trajectories.

Reports mean per-joint position error (MPJPE, mm) over the 14 tracked links across all forecast
steps 1..H, highlighting the Table S4 horizons (1, 4, 7, 16, 32).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "supermimic/src"), str(ROOT / "mjlab/src")]


def build_segments(
  manifest_path: Path, segment_steps: int, include_tails: bool
) -> list[tuple[int, str, int, int, int]]:
  meta = json.loads(manifest_path.read_text(encoding="utf-8"))
  lens = np.load(manifest_path.parent / meta["arrays"]["clip_len"], allow_pickle=False).astype("int64")
  segs: list[tuple[int, str, int, int, int]] = []
  offset = 0
  for cid, length in enumerate(lens):
    clip_end = offset + int(length) - 1
    cur = offset
    while cur < clip_end:
      end = min(cur + segment_steps, clip_end)
      steps = end - cur
      if steps == segment_steps or (include_tails and steps > 0):
        segs.append((cid, meta["names"][cid], cur, end, steps))
      cur += segment_steps
    offset += int(length)
  return segs


def collect_sonic_windows(
  env,
  sim_context,
  segs: list[tuple[int, str, int, int, int]],
  sonic_ckpt: Path,
  sonic_code_root: Path | None,
  horizon: int,
  start_step: int,
  segment_steps: int,
  completed_only: bool,
  device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
  if sonic_code_root is not None:
    sys.path.insert(0, str(sonic_code_root.resolve()))

  from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_inv, quat_mul
  from sonic_global.contracts import native_command, pack_history
  from sonic_routes.a3_robot import ACTION_SCALE as SONIC_SCALE
  from sonic_routes.a3_robot import BODY_JOINT_NAMES, DEFAULT_Q
  from sonic_routes.a3_sonic import FrozenA3Sonic

  sonic_policy = FrozenA3Sonic(checkpoint=str(sonic_ckpt), device=device)
  print(f"[SONIC] Loaded frozen A3 SONIC checkpoint: {sonic_policy.checkpoint}", flush=True)

  command = env.command_manager.get_term("motion")
  motion = command.motion
  robot = env.scene["robot"]
  tracked_names = list(command.cfg.body_names)
  pelvis = tracked_names.index("pelvis_link")
  torso = tracked_names.index("torso_Link")
  max_step_reward = env.step_dt * sum(t.weight for t in env.cfg.rewards.values() if t.weight > 0)

  sm_names = list(robot.joint_names)
  sm_to_sonic = torch.tensor(
    [sm_names.index(n) for n in BODY_JOINT_NAMES], device=device, dtype=torch.long
  )
  sonic_to_sm = torch.tensor(
    [BODY_JOINT_NAMES.index(n) for n in sm_names], device=device, dtype=torch.long
  )
  # SONIC constructs reference features and converts PD targets in float64,
  # then hands float32 inputs to the policy and simulator.
  default_sonic = torch.tensor(
    [DEFAULT_Q[n] for n in BODY_JOINT_NAMES], device=device, dtype=torch.float64
  )
  scale_sonic = torch.tensor(
    [SONIC_SCALE[n] for n in BODY_JOINT_NAMES], device=device, dtype=torch.float64
  )

  action_term = env.action_manager.get_term("joint_pos")
  sm_offset = action_term._offset
  sm_scale = action_term._scale
  if sm_offset.ndim == 2:
    sm_offset = sm_offset[0]
  if sm_scale.ndim == 2:
    sm_scale = sm_scale[0]

  n_envs = len(segs)
  starts = torch.tensor([s[2] for s in segs], device=device, dtype=torch.long)
  ends = torch.tensor([s[3] for s in segs], device=device, dtype=torch.long)
  planned = torch.tensor([s[4] for s in segs], device=device, dtype=torch.long)
  def select(env_ids):
    command.time_steps[env_ids] = starts[env_ids]

  command._external_sampling = select

  obs, _ = env.reset()
  command._fresh_reset.zero_()
  if not torch.equal(command.time_steps, starts):
    raise RuntimeError("A3 SONIC reset did not select the expected frames")
  context = sim_context.read(env).clone()

  gravity = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=torch.float64).expand(n_envs, -1)
  last_action_sonic = torch.zeros(n_envs, 29, device=device)

  def make_sonic_frame() -> torch.Tensor:
    d = robot.data
    inverse = quat_inv(torch.nn.functional.normalize(d.root_link_quat_w.double(), dim=-1))
    return torch.cat(
      (
        quat_apply(inverse, d.root_link_ang_vel_w.double()),
        d.joint_pos[:, sm_to_sonic] - default_sonic,
        d.joint_vel[:, sm_to_sonic],
        last_action_sonic,
        quat_apply(inverse, gravity),
      ),
      -1,
    ).float()

  history_sonic = make_sonic_frame()[:, None].repeat(1, 10, 1)
  win_offsets = torch.arange(10, device=device, dtype=torch.long)

  alive = torch.ones(n_envs, device=device, dtype=torch.bool)
  failed = torch.zeros(n_envs, device=device, dtype=torch.bool)
  observed = torch.zeros(n_envs, device=device, dtype=torch.long)
  sums = torch.zeros((n_envs, 5), device=device, dtype=torch.float64)

  win_states: list[torch.Tensor] = []
  win_actions: list[torch.Tensor] = []
  win_valid = torch.ones(n_envs, device=device, dtype=torch.bool)

  for step in range(segment_steps):
    current = torch.minimum(starts + step, ends)
    full = obs["full_state"]

    idx = torch.minimum(current[:, None] + win_offsets[None, :], ends[:, None])
    w_q = motion.joint_pos[idx][:, :, sm_to_sonic]
    w_dq = motion.joint_vel[idx][:, :, sm_to_sonic]
    w_quat = motion.root_quat_w[idx].double()
    qr = quat_mul(quat_inv(robot.data.root_link_quat_w.double())[:, None].expand(-1, 10, -1), w_quat)
    cmd = native_command(w_q, w_dq, matrix_from_quat(qr).float())
    h = pack_history(history_sonic)

    cmd_in = cmd.masked_fill(~alive[:, None, None], 0.0)
    h_in = h.masked_fill(~alive[:, None], 0.0)
    z = sonic_policy.encode(cmd_in)
    u_sonic = sonic_policy.decode(z, h_in)
    bad = ~torch.isfinite(u_sonic).all(-1)
    u_sonic = torch.where((alive & ~bad)[:, None], u_sonic.clamp(-20.0, 20.0), 0.0)
    last_action_sonic = u_sonic

    q_target_sonic = default_sonic + scale_sonic * u_sonic
    q_target_sm = q_target_sonic[:, sonic_to_sm]
    action_sm = ((q_target_sm - sm_offset) / sm_scale).float()
    action_sm = torch.where((alive & ~bad)[:, None], action_sm, 0.0)

    if step == start_step:
      win_states.append(full.clone().cpu())
      win_valid &= alive & ~bad
    if start_step <= step < start_step + horizon:
      win_actions.append(action_sm.clone().cpu())

    obs, rew, terminated, truncated, _ = env.step(action_sm)
    if (truncated & alive & (step + 1 < planned)).any():
      raise RuntimeError("Unexpected truncation inside a SONIC segment")
    history_sonic = torch.cat((history_sonic[:, 1:], make_sonic_frame()[:, None]), 1)

    successor = torch.minimum(starts + step + 1, ends)
    post = obs["full_state"]
    bp = command.robot_body_pos_w
    bq = command.robot_body_quat_w
    rp, rq, _, _ = motion.body_state(successor)
    finite = (
      torch.isfinite(post).all(-1)
      & torch.isfinite(bp).all((-1, -2))
      & torch.isfinite(bq).all((-1, -2))
      & torch.isfinite(rew)
    )
    numeric = alive & (bad | ~finite)
    use = alive & finite & ~bad
    b_rot = matrix_from_quat(bq)
    r_rot = matrix_from_quat(rq)
    delta = (bp - env.scene.env_origins[:, None]) - rp
    g_err = 1000.0 * delta.norm(dim=-1).mean(-1)
    l_err = 1000.0 * (delta - delta[:, pelvis : pelvis + 1]).norm(dim=-1).mean(-1)
    pv_err = 1000.0 * delta[:, pelvis].norm(dim=-1)
    al_ref = bp[:, torso : torso + 1] + (
      (b_rot[:, torso] @ r_rot[:, torso].transpose(-1, -2))[:, None]
      @ (rp - rp[:, torso : torso + 1]).unsqueeze(-1)
    ).squeeze(-1)
    al_err = 1000.0 * (al_ref - bp).norm(dim=-1).mean(-1)
    sums += torch.where(
      use[:, None], torch.stack([g_err, l_err, al_err, pv_err, rew], -1), 0.0
    ).double()
    observed += use.long()

    # Use the training environment's termination flags. Its reward and
    # termination managers run before the reference advances to the next frame.
    if numeric.any():
      raise FloatingPointError("Nonfinite A3 SONIC rollout")
    failed |= alive & terminated.bool()

    if start_step <= step < start_step + horizon:
      win_states.append(post.clone().cpu())
      win_valid &= alive & ~failed & (step + 1 <= planned)

    alive &= ~failed & (step + 1 < planned)
    if not bool(alive.any()):
      break
    reset = (terminated | truncated).nonzero().flatten()
    if len(reset):
      obs, _ = env.reset(env_ids=reset)

  if len(win_actions) != horizon or len(win_states) != horizon + 1:
    raise RuntimeError("No segments reached the requested forecast horizon")
  keep = (win_valid & ~failed) if completed_only else win_valid
  ix = keep.nonzero().flatten().cpu()
  if len(ix) == 0:
    raise RuntimeError("No valid A3 SONIC rollout windows were collected.")

  all_states = torch.stack(win_states, 1)[ix]   # [M, H+1, 71]
  all_actions = torch.stack(win_actions, 1)[ix] # [M, H, 29]
  all_ctx = context.cpu()[ix]                   # [M, C]

  ok_np = (~failed).cpu().numpy()
  s_np = sums.cpu().numpy()
  obs_np = observed.cpu().numpy()
  pl_np = planned.cpu().numpy()
  sonic_summary = {
    "episodes": n_envs,
    "completed_windows": int(ok_np.sum()),
    "selected_windows": int(len(ix)),
    "success_rate_pct": round(100.0 * float(ok_np.mean()), 2),
    "norm_return": round(float(s_np[:, 4].sum()) / (float(pl_np.sum()) * max_step_reward), 4),
    "global_mpjpe_mm": round(float(s_np[:, 0].sum()) / float(obs_np.sum()), 2),
    "local_root_rel_mpjpe_mm": round(float(s_np[:, 1].sum()) / float(obs_np.sum()), 2),
    "local_se3_mpjpe_mm": round(float(s_np[:, 2].sum()) / float(obs_np.sum()), 2),
  }
  return all_states, all_actions, all_ctx, sonic_summary


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Evaluate 32-step world-model prediction error under A3 SONIC (Table S4)."
  )
  parser.add_argument("--method", choices=("supermimic", "dynamimic"), required=True)
  parser.add_argument("--wm-ckpt", type=Path, required=True, help="Path to world_model.pt")
  parser.add_argument(
    "--test-manifest",
    type=Path,
    default=Path("data/lafan/motion_cache.json"),
    help="Path to LAFAN1 motion_cache.json",
  )
  parser.add_argument(
    "--sonic-ckpt",
    type=Path,
    default=None,
    help="Path to frozen A3 SONIC checkpoint (required unless --windows-file is given)",
  )
  parser.add_argument(
    "--sonic-code-root",
    type=Path,
    default=None,
    help="Optional path added to sys.path providing sonic_routes / sonic_global",
  )
  parser.add_argument(
    "--windows-file",
    type=Path,
    default=None,
    help="Load pre-collected (states, actions, context) windows from a .pt file",
  )
  parser.add_argument(
    "--save-windows",
    type=Path,
    default=None,
    help="Save collected A3 SONIC windows to a .pt file for reuse across models",
  )
  parser.add_argument("--horizon", type=int, default=32, help="Open-loop forecast horizon (default: 32)")
  parser.add_argument(
    "--start-step",
    type=int,
    default=0,
    help="Step offset within each 10 s segment where the H-step forecast window starts (default: 0)",
  )
  parser.add_argument("--segment-steps", type=int, default=500, help="Full window length in steps (500 = 10 s)")
  parser.add_argument(
    "--include-tails",
    action="store_true",
    help="Include shorter tail segments (< segment-steps); disabled by default to match Table S4",
  )
  parser.add_argument(
    "--all-valid-windows",
    action="store_true",
    help="Keep all segments surviving through start_step + horizon instead of only full completed 10 s segments",
  )
  parser.add_argument("--batch-size", type=int, default=256)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
  args = parser.parse_args()

  if args.output.suffix != ".json":
    parser.error("--output must be a JSON path")
  if args.windows_file and (args.sonic_ckpt or args.save_windows):
    parser.error("Choose either window collection or --windows-file replay")
  if args.save_windows and args.save_windows.resolve() in {
      p.resolve() for p in (args.wm_ckpt, args.sonic_ckpt) if p
  }:
    parser.error("--save-windows cannot overwrite a checkpoint")
  if args.windows_file is None and args.sonic_ckpt is None:
    parser.error("Provide either --sonic-ckpt (to roll out A3 SONIC) or --windows-file (pre-recorded windows).")
  if args.horizon < 1 or args.batch_size < 1 or args.start_step < 0:
    parser.error("Horizon and batch size must be positive and start step nonnegative")
  if args.start_step + args.horizon > args.segment_steps:
    parser.error("--start-step + --horizon must be <= --segment-steps.")

  os.environ.setdefault("MUJOCO_GL", "egl")
  os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

  import mjlab.tasks  # noqa: F401
  import supermimic.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.torch import configure_torch_backends
  from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg,
    build_world_model,
  )
  from supermimic.tasks.phys_contacts import configure_phys_contacts
  from supermimic.tasks.terrain_tracking import configure_terrain

  configure_torch_backends(allow_tf32=False)
  if args.device.startswith("cuda"):
    torch.backends.cuda.preferred_linalg_library("cusolver")
  torch.set_grad_enabled(False)

  segs = build_segments(args.test_manifest, args.segment_steps, args.include_tails)
  if not segs and args.windows_file is None:
    raise ValueError("No complete segments found")
  cfg = load_env_cfg("SuperMimic-GenCoord-A3-Vibe", play=True)
  cfg.seed = 901
  torch.manual_seed(cfg.seed)
  cfg.sim.contact_sensor_maxmatch = 512
  cfg.scene.num_envs = 1 if args.windows_file is not None else len(segs)
  cfg.commands["motion"].motion_file = str(args.test_manifest)
  cfg.commands["motion"].sampling_mode = "external"
  cfg.commands["motion"].resampling_time_range = (1e9, 1e9)
  cfg.auto_reset = False
  for group in cfg.observations.values():
    group.enable_corruption = False
  configure_terrain(cfg, None, observe=False)
  configure_phys_contacts(cfg, terrain_body=False)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    vec_env = RslRlVecEnvWrapper(env)
    backend = "phys" if args.method == "dynamimic" else "mlp"
    rcfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=10, world_model_backend=backend)
    wm = build_world_model(rcfg, vec_env, args.device)
    wm.load_bundle(torch.load(args.wm_ckpt, map_location=args.device, weights_only=True))
    wm.dynamics.eval()

    command = env.command_manager.get_term("motion")
    pelvis = list(command.cfg.body_names).index("pelvis_link")

    sonic_summary = None
    if args.windows_file is not None:
      bundle = torch.load(args.windows_file, map_location="cpu", weights_only=True)
      all_states = bundle["states"]
      all_actions = bundle["actions"]
      all_ctx = bundle["context"]
      sonic_summary = bundle.get("sonic_rollout_summary")
      if (all_states.ndim != 3 or all_actions.ndim != 3 or all_ctx.ndim != 2
          or len(all_states) != len(all_actions) or len(all_states) != len(all_ctx)
          or not len(all_states) or all_states.shape[2] != 71
          or all_actions.shape[2] != 29 or all_ctx.shape[1] != wm.sim_context.output_dim):
        raise ValueError("Expected nonempty, matching A3 state/action/context windows")
      if all_actions.shape[1] < args.horizon or all_states.shape[1] < args.horizon + 1:
        raise ValueError(
          f"Windows file has horizon {all_actions.shape[1]}, smaller than --horizon {args.horizon}."
        )
    else:
      assert args.sonic_ckpt is not None
      all_states, all_actions, all_ctx, sonic_summary = collect_sonic_windows(
        env=env,
        sim_context=wm.sim_context,
        segs=segs,
        sonic_ckpt=args.sonic_ckpt,
        sonic_code_root=args.sonic_code_root,
        horizon=args.horizon,
        start_step=args.start_step,
        segment_steps=args.segment_steps,
        completed_only=not args.all_valid_windows,
        device=args.device,
      )
      if args.save_windows is not None:
        args.save_windows.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
          {
            "states": all_states,
            "actions": all_actions,
            "context": all_ctx,
            "horizon": args.horizon,
            "start_step": args.start_step,
            "test_manifest": str(args.test_manifest),
            "sonic_rollout_summary": sonic_summary,
          },
          args.save_windows,
        )
        print(f"[SAVED] {all_states.shape[0]} windows -> {args.save_windows}", flush=True)

    rep = wm.representation
    loss_weights = {k: 1.0 / getattr(rcfg.wm, v) ** 2 for k, v in rep.LOSS_WEIGHT_CONFIG.items()}

    n_windows = int(all_states.shape[0])
    horizon = args.horizon
    wm_g = np.zeros(horizon, dtype=np.float64)
    wm_l = np.zeros(horizon, dtype=np.float64)
    wm_sl = np.zeros(horizon, dtype=np.float64)
    wm_n = 0
    wm_bad = 0

    for start in range(0, n_windows, args.batch_size):
      stop = min(start + args.batch_size, n_windows)
      st = all_states[start:stop, : horizon + 1].to(args.device)
      ac = all_actions[start:stop, :horizon].to(args.device)
      cx = all_ctx[start:stop].to(args.device)

      truth = rep.represent(st)
      true_aux = rep.extract_aux_state(st)
      aux = true_aux[:, 0]
      pred = truth[:, 0]
      gm_l, lm_l, sl_l = [], [], []
      for j in range(horizon):
        aux, pred = wm.dynamics(pred, ac[:, j], aux, cx)
        pb = rep.loss_blocks(pred, aux)
        tb = rep.loss_blocks(truth[:, j + 1], true_aux[:, j + 1])
        width = sum(v.shape[-1] for v in pb.values())
        mse = sum(((pb[k] - tb[k]).square().sum(-1) * loss_weights[k]) for k in pb) / width
        pred_bp, _, _, _ = rep.world_frame_bodies(aux, pred)
        true_bp, _, _, _ = rep.world_frame_bodies(true_aux[:, j + 1], truth[:, j + 1])
        d = pred_bp - true_bp
        gm_l.append(1000.0 * d.norm(dim=-1).mean(-1))
        lm_l.append(1000.0 * (d - d[:, pelvis : pelvis + 1]).norm(dim=-1).mean(-1))
        sl_l.append(mse)
      gm = torch.stack(gm_l, 1)
      lm = torch.stack(lm_l, 1)
      sl = torch.stack(sl_l, 1)
      fin = torch.isfinite(gm).all(1) & torch.isfinite(lm).all(1) & torch.isfinite(sl).all(1)
      wm_n += int(fin.sum().item())
      wm_bad += int((~fin).sum().item())
      if fin.any():
        wm_g += gm[fin].double().sum(0).cpu().numpy()
        wm_l += lm[fin].double().sum(0).cpu().numpy()
        wm_sl += sl[fin].double().sum(0).cpu().numpy()

    if not wm_n or wm_bad:
      raise FloatingPointError(f"Scored {wm_n} finite and {wm_bad} invalid windows")
    report_steps = [h for h in (1, 4, 7, 16, 32) if h <= horizon]
    result = {
      "method": args.method,
      "backend": backend,
      "wm_ckpt": str(args.wm_ckpt),
      "test_manifest": str(args.test_manifest),
      "horizon": horizon,
      "wm_windows": wm_n,
      "wm_nonfinite": wm_bad,
      "sonic_rollout_summary": sonic_summary,
      "table_s4_mpjpe_mm": {str(h): round(float(wm_g[h - 1] / wm_n), 2) for h in report_steps},
      "table_s4_local_mpjpe_mm": {str(h): round(float(wm_l[h - 1] / wm_n), 2) for h in report_steps},
      "per_step_global_mpjpe_mm": [round(float(x / wm_n), 4) for x in wm_g],
      "per_step_local_mpjpe_mm": [round(float(x / wm_n), 4) for x in wm_l],
      "per_step_wm_state_loss": [round(float(x / wm_n), 6) for x in wm_sl],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
  finally:
    env.close()


if __name__ == "__main__":
  main()
