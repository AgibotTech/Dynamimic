from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def aggregate_rows(rows: list[list], max_step_reward: float) -> dict:
  n = len(rows)
  ok = sum(1 for r in rows if r[0])
  planned = sum(r[1] for r in rows)
  observed = sum(r[2] for r in rows)
  return {
    "episodes": n,
    "success_count": ok,
    "success_rate_pct": round(100.0 * ok / n, 2) if n else 0.0,
    "norm_return": round(sum(r[7] for r in rows) / (planned * max_step_reward), 4) if planned else 0.0,
    "global_mpjpe_mm": round(sum(r[3] for r in rows) / observed, 2) if observed else 0.0,
    "local_root_rel_mpjpe_mm": round(sum(r[4] for r in rows) / observed, 2) if observed else 0.0,
    "local_se3_mpjpe_mm": round(sum(r[5] for r in rows) / observed, 2) if observed else 0.0,
    "pelvis_mpjpe_mm": round(sum(r[6] for r in rows) / observed, 2) if observed else 0.0,
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--method", choices=("supermimic", "dynamimic"), required=True)
  parser.add_argument("--actor-ckpt", type=Path, required=True)
  parser.add_argument("--wm-ckpt", type=Path, required=True)
  parser.add_argument("--test-manifest", type=Path, default=Path("data/lafan_test_s5/motion_cache.json"))
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--num-dr-seeds", type=int, default=5)
  parser.add_argument("--segment-steps", type=int, default=500)
  args = parser.parse_args()

  os.environ.setdefault("MUJOCO_GL", "egl")
  os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

  import mjlab.tasks  # noqa: F401
  import supermimic.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import RecomputeLevel
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.lab_api.math import matrix_from_quat
  from mjlab.utils.torch import configure_torch_backends
  from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
  )
  from supermimic.tasks.phys_contacts import configure_phys_contacts
  from supermimic.tasks.task_spec import build_actor_obs_td
  from supermimic.tasks.terrain_tracking import configure_terrain

  configure_torch_backends()
  if args.device.startswith("cuda"):
    torch.backends.cuda.preferred_linalg_library("cusolver")
  torch.set_grad_enabled(False)

  meta = json.loads(args.test_manifest.read_text(encoding="utf-8"))
  lens = np.load(args.test_manifest.parent / meta["arrays"]["clip_len"], allow_pickle=False).astype("int64")
  segs = []
  offset = 0
  for cid, length in enumerate(lens):
    clip_end = offset + int(length) - 1
    cur = offset
    while cur < clip_end:
      end = min(cur + args.segment_steps, clip_end)
      if end > cur:
        segs.append((cid, meta["names"][cid], cur, end, end - cur))
      cur += args.segment_steps
    offset += int(length)

  n_envs = len(segs)
  cfg = load_env_cfg("SuperMimic-GenCoord-A3-Vibe")
  cfg.scene.num_envs = n_envs
  cfg.commands["motion"].motion_file = str(args.test_manifest)
  cfg.commands["motion"].disable_adaptive_sampling = True
  cfg.episode_length_s = int(1e9)
  cfg.terminations = {}
  configure_terrain(cfg, None, observe=False)
  configure_phys_contacts(cfg, terrain_body=False)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    runner_cfg = SuperMimicRunnerCfg(
      actor_obs="proprio",
      history_length=10,
      world_model_backend=("phys" if args.method == "dynamimic" else "mlp"),
    )
    wm = build_world_model(runner_cfg, RslRlVecEnvWrapper(env), args.device)
    wm.load_bundle(torch.load(args.wm_ckpt, map_location=args.device, weights_only=False))
    wm.dynamics.eval()

    actor = build_actor(runner_cfg, wm, args.device)
    actor.load_state_dict(torch.load(args.actor_ckpt, map_location=args.device, weights_only=True), strict=True)
    actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})
    actor.eval()

    rep = wm.representation
    loss_weights = {
      k: 1.0 / getattr(runner_cfg.wm, v) ** 2 for k, v in rep.LOSS_WEIGHT_CONFIG.items()
    }
    command = env.command_manager.get_term("motion")
    motion = command.motion
    robot = env.scene["robot"]
    qlimits = robot.data.joint_pos_limits
    torso_id = int(robot.indexing.body_ids[robot.body_names.index("torso_Link")])
    tracked_names = list(command.cfg.body_names)
    pelvis = tracked_names.index("pelvis_link")
    torso = tracked_names.index("torso_Link")
    max_step_reward = env.step_dt * sum(t.weight for t in cfg.rewards.values() if t.weight > 0)

    starts = torch.tensor([s[2] for s in segs], device=args.device, dtype=torch.long)
    ends = torch.tensor([s[3] for s in segs], device=args.device, dtype=torch.long)
    planned = torch.tensor([s[4] for s in segs], device=args.device, dtype=torch.long)
    ids = torch.arange(n_envs, device=args.device)
    command._external_sampling = lambda eids: command.time_steps.__setitem__(eids, starts[eids])

    def eval_wm_window(states, acts, ctx, valid):
      ix = valid.nonzero().flatten()
      if len(ix) == 0:
        return None
      stacked = torch.stack(states, 1)[ix]
      truth = rep.represent(stacked)
      true_aux = rep.extract_aux_state(stacked)
      c = ctx[ix]
      aux = true_aux[:, 0]
      pred = truth[:, 0]
      gm_l, lm_l, sl_l = [], [], []
      for j in range(7):
        aux, pred = wm.dynamics(pred, acts[j][ix], aux, c)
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
      return torch.stack(gm_l, 1), torch.stack(lm_l, 1), torch.stack(sl_l, 1)

    def run_trial(clean_mode: bool, trial_idx: int, do_wm: bool = False):
      env.reset()
      if clean_mode:
        mu = torch.ones(n_envs, 1, device=args.device)
        offset_j = torch.zeros(n_envs, 29, device=args.device)
        com = torch.zeros(n_envs, 3, device=args.device)
      else:
        dr_seed = 10000 + 100000 * trial_idx
        torch.manual_seed(dr_seed)
        np.random.seed(dr_seed)
        random.seed(dr_seed)
        mu = torch.empty(n_envs, 1, device=args.device).uniform_(0.3, 1.2)
        offset_j = torch.empty(n_envs, 29, device=args.device).uniform_(-0.01, 0.01)
        com = (2.0 * torch.rand(n_envs, 3, device=args.device) - 1.0) * torch.tensor(
          [0.025, 0.05, 0.05], device=args.device
        )

      env.sim.model.geom_friction[:, :, 0] = mu
      env._a3_vibe_friction.copy_(mu)
      env._a3_vibe_com_offset.copy_(com)
      env.sim.model.body_ipos[:, torso_id] = env._a3_vibe_nominal_torso_com + com
      robot.data.encoder_bias.copy_(-offset_j)
      env._a3_vibe_joint_offset.copy_(offset_j)
      env.sim.recompute_constants(RecomputeLevel.set_const)

      q = motion.joint_pos[starts].clamp(qlimits[:, :, 0], qlimits[:, :, 1])
      robot.write_joint_state_to_sim(q, motion.joint_vel[starts], env_ids=ids)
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
      robot.set_joint_position_target(q, env_ids=ids)
      command.time_steps.copy_(starts)
      command.time_left.fill_(1e9)
      command._fresh_reset.zero_()
      env.scene.write_data_to_sim()
      env.sim.forward()
      env.sim.sense()
      obs = env.observation_manager.compute(update_history=True)
      if not clean_mode:
        torch.manual_seed(20000 + 100000 * trial_idx)

      context = wm.sim_context.read(env)
      history = None
      alive = torch.ones(n_envs, device=args.device, dtype=torch.bool)
      failed = torch.zeros(n_envs, device=args.device, dtype=torch.bool)
      observed = torch.zeros(n_envs, device=args.device, dtype=torch.long)
      sums = torch.zeros((n_envs, 5), device=args.device, dtype=torch.float64)
      wm_g = np.zeros(7)
      wm_l = np.zeros(7)
      wm_sl = np.zeros(7)
      wm_n = 0
      wm_bad = 0
      states = acts = win_valid = win_ctx = None

      for step in range(args.segment_steps):
        current = torch.minimum(starts + step, ends)
        full = obs["full_state"]
        sensor = rep.compute_actor_sensor(
          rep.represent(full), context, sim_actor_obs=obs["actor"], noisy=(not clean_mode)
        )
        history = (
          sensor[:, None].repeat(1, 10, 1)
          if history is None
          else torch.cat((history[:, 1:], sensor[:, None]), 1)
        )
        _, goal = rep.compute_wm_goal(motion, current, rep.extract_aux_state(full))
        if not clean_mode:
          goal = rep.add_actor_goal_noise(goal)
        act = actor(build_actor_obs_td({"motion": goal}, history))
        bad = ~torch.isfinite(act).all(-1)
        if do_wm and step % 8 == 0:
          states = [full.clone()]
          acts = []
          win_valid = alive.clone()
          win_ctx = context.clone()
        action = torch.where((alive & ~bad)[:, None], act, 0.0)
        if do_wm and step % 8 < 7:
          acts.append(action.clone())
        obs, rew, _, _, _ = env.step(action)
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
        if do_wm and step % 8 < 7:
          states.append(post.clone())
          win_valid &= alive & ~failed & (step + 1 < planned)
          if step % 8 == 6:
            res = eval_wm_window(states, acts, win_ctx, win_valid)
            if res is not None:
              gm, lm, sl = res
              fin = (
                torch.isfinite(gm).all(1)
                & torch.isfinite(lm).all(1)
                & torch.isfinite(sl).all(1)
              )
              wm_n += int(fin.sum().item())
              wm_bad += int((~fin).sum().item())
              if fin.any():
                wm_g += gm[fin].double().sum(0).cpu().numpy()
                wm_l += lm[fin].double().sum(0).cpu().numpy()
                wm_sl += sl[fin].double().sum(0).cpu().numpy()
        alive &= ~(height_bad | tilt_bad | numeric | (step + 1 >= planned))
        if not bool(alive.any()):
          break

      ok_np = (~failed).cpu().numpy()
      s_np = sums.cpu().numpy()
      obs_np = observed.cpu().numpy()
      pl_np = planned.cpu().numpy()
      rows = [[bool(ok_np[i]), int(pl_np[i]), int(obs_np[i])] + s_np[i].tolist() for i in range(n_envs)]
      wm_info = None
      if do_wm:
        wm_info = {
          "wm_windows": wm_n,
          "wm_nonfinite": wm_bad,
          "state_mpjpe_1step_mm": float(wm_g[0] / wm_n) if wm_n else None,
          "state_mpjpe_7step_mean_mm": float(wm_g.mean() / wm_n) if wm_n else None,
          "state_mpjpe_7step_end_mm": float(wm_g[6] / wm_n) if wm_n else None,
          "local_state_mpjpe_1step_mm": float(wm_l[0] / wm_n) if wm_n else None,
          "local_state_mpjpe_7step_mean_mm": float(wm_l.mean() / wm_n) if wm_n else None,
          "wm_state_loss_7step_mean": float(wm_sl.mean() / wm_n) if wm_n else None,
        }
      return rows, wm_info

    clean_rows, wm_info = run_trial(True, 0, do_wm=True)
    dr_trials = [run_trial(False, t, do_wm=False)[0] for t in range(args.num_dr_seeds)]
    dr_flat = [row for trial in dr_trials for row in trial]

    payload = {
      "method": args.method,
      "num_segments": n_envs,
      "num_dr_seeds": args.num_dr_seeds,
      "max_step_reward": max_step_reward,
      "summary": {
        "clean_all": aggregate_rows(clean_rows, max_step_reward),
        "vibe_dr_noise_all": aggregate_rows(dr_flat, max_step_reward),
        "world_model_clean_7step": wm_info,
      },
      "clean_rows": clean_rows,
      "dr_trials": dr_trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
  finally:
    env.close()


if __name__ == "__main__":
  main()
