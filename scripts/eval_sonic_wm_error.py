"""Evaluate 32-step open-loop world-model prediction error under A3 SONIC (Supp. Sec. C.2 / Table S4).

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

  from mjlab.managers.event_manager import RecomputeLevel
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
  qlimits = robot.data.joint_pos_limits
  torso_id = int(robot.indexing.body_ids[robot.body_names.index("torso_Link")])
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
  default_sonic = torch.tensor(
    [DEFAULT_Q[n] for n in BODY_JOINT_NAMES], device=device, dtype=torch.float32
  )
  scale_sonic = torch.tensor(
    [SONIC_SCALE[n] for n in BODY_JOINT_NAMES], device=device, dtype=torch.float32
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
  ids = torch.arange(n_envs, device=device)
  command._external_sampling = lambda eids: command.time_steps.__setitem__(eids, starts[eids])

  env.reset()
  mu = torch.ones(n_envs, 1, device=device)
  offset_j = torch.zeros(n_envs, 29, device=device)
  com = torch.zeros(n_envs, 3, device=device)
  env.sim.model.geom_friction[:, :, 0] = mu
  env._a3_vibe_friction.copy_(mu)
  env._a3_vibe_com_offset.copy_(com)
  env.sim.model.body_ipos[:, torso_id] = env._a3_vibe_nominal_torso_com + com
  robot.data.encoder_bias.copy_(-offset_j)
  env._a3_vibe_joint_offset.copy_(offset_j)
  env.sim.recompute_constants(RecomputeLevel.set_const)

  q0 = motion.joint_pos[starts].clamp(qlimits[:, :, 0], qlimits[:, :, 1])
  robot.write_joint_state_to_sim(q0, motion.joint_vel[starts], env_ids=ids)
  robot.write_root_state_to_sim(
    torch.cat(
      (
        motion.root_pos_w[starts] + env.scene.env_origins,
        motion.root_quat_w[starts],
        motion.root_lin_vel_w[starts],
        motion.root_ang_vel_w[starts],
      ),
      -1,
    ),
    env_ids=ids,
  )
  robot.reset(env_ids=ids)
  robot.set_joint_position_target(q0, env_ids=ids)
  command.time_steps.copy_(starts)
  command.time_left.fill_(1e9)
  command._fresh_reset.zero_()
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()
  obs = env.observation_manager.compute(update_history=True)

  context = sim_context.read(env).clone()

  gravity = torch.tensor([0.0, 0.0, -1.0], device=device).expand(n_envs, -1)
  last_action_sonic = torch.zeros(n_envs, 29, device=device)

  def make_sonic_frame() -> torch.Tensor:
    d = robot.data
    return torch.cat(
      (
        d.root_link_ang_vel_b,
        d.joint_pos[:, sm_to_sonic] - default_sonic,
        d.joint_vel[:, sm_to_sonic],
        last_action_sonic,
        quat_apply(quat_inv(d.root_link_quat_w), gravity),
      ),
      -1,
    )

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
    w_quat = motion.root_quat_w[idx]
    qr = quat_mul(quat_inv(robot.data.root_link_quat_w)[:, None].expand(-1, 10, -1), w_quat)
    cmd = native_command(w_q, w_dq, matrix_from_quat(qr))
    h = pack_history(history_sonic)

    cmd_in = cmd.masked_fill(~alive[:, None, None], 0.0)
    h_in = h.masked_fill(~alive[:, None], 0.0)
    z = sonic_policy.encode(cmd_in)
    u_sonic = sonic_policy.decode(z, h_in)
    bad = ~torch.isfinite(u_sonic).all(-1)
    u_sonic = torch.where((alive & ~bad)[:, None], u_sonic, 0.0)
    last_action_sonic = u_sonic

    q_target_sonic = default_sonic + scale_sonic * u_sonic
    q_target_sm = q_target_sonic[:, sonic_to_sm]
    action_sm = (q_target_sm - sm_offset) / sm_scale
    action_sm = torch.where((alive & ~bad)[:, None], action_sm, 0.0)

    if step == start_step:
      win_states.append(full.clone().cpu())
      win_valid &= alive & ~bad
    if start_step <= step < start_step + horizon:
      win_actions.append(action_sm.clone().cpu())

    obs, rew, _, _, _ = env.step(action_sm)
    history_sonic = torch.cat((history_sonic[:, 1:], make_sonic_frame()[:, None]), 1)

    successor = torch.minimum(starts + step + 1, ends)
    command.time_steps.copy_(successor)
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

    height_bad = (post[:, 2] - motion.root_pos_w[successor, 2]).abs() > 0.25
    tilt_bad = (
      matrix_from_quat(post[:, 3:7])[:, 2, 2]
      - matrix_from_quat(motion.root_quat_w[successor])[:, 2, 2]
    ).abs() > 0.8
    failed |= alive & (height_bad | tilt_bad | numeric)

    if start_step <= step < start_step + horizon:
      win_states.append(post.clone().cpu())
      win_valid &= alive & ~failed & (step + 1 <= planned)

    alive &= ~(height_bad | tilt_bad | numeric | (step + 1 >= planned))
    if not bool(alive.any()):
      break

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
    description="Evaluate 32-step world-model prediction error under A3 SONIC (Supp. Sec. C.2 / Table S4)."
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

  if args.windows_file is None and args.sonic_ckpt is None:
    parser.error("Provide either --sonic-ckpt (to roll out A3 SONIC) or --windows-file (pre-recorded windows).")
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
  from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
  from supermimic.tasks.phys_contacts import configure_phys_contacts
  from supermimic.tasks.terrain_tracking import configure_terrain

  configure_torch_backends()
  if args.device.startswith("cuda"):
    torch.backends.cuda.preferred_linalg_library("cusolver")
  torch.set_grad_enabled(False)

  segs = build_segments(args.test_manifest, args.segment_steps, args.include_tails)
  cfg = load_env_cfg("SuperMimic-GenCoord-A3-Vibe")
  cfg.scene.num_envs = 1 if args.windows_file is not None else len(segs)
  cfg.commands["motion"].motion_file = str(args.test_manifest)
  cfg.commands["motion"].disable_adaptive_sampling = True
  cfg.episode_length_s = int(1e9)
  cfg.terminations = {}
  configure_terrain(cfg, None, observe=False)
  configure_phys_contacts(cfg, terrain_body=False)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    vec_env = RslRlVecEnvWrapper(env)
    backend = "phys" if args.method == "dynamimic" else "mlp"
    rcfg = SuperMimicRunnerCfg(actor_obs="proprio", history_length=10, world_model_backend=backend)
    wm = build_world_model(rcfg, vec_env, args.device)
    wm.load_bundle(torch.load(args.wm_ckpt, map_location=args.device, weights_only=False))
    wm.dynamics.eval()

    command = env.command_manager.get_term("motion")
    pelvis = list(command.cfg.body_names).index("pelvis_link")

    sonic_summary = None
    if args.windows_file is not None:
      bundle = torch.load(args.windows_file, map_location="cpu", weights_only=False)
      all_states = bundle["states"]
      all_actions = bundle["actions"]
      all_ctx = bundle["context"]
      sonic_summary = bundle.get("sonic_rollout_summary")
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
