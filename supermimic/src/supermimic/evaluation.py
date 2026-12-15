"""A3 full-clip evaluation. Tracking is clip-weighted, prediction is window-weighted."""

import json
from pathlib import Path

import numpy as np
import torch

# OmniXtreme Table 5 intervals on the released 50 Hz A3 tracks. Both endpoints
# are included. Interval 40 extends past the available A3 motion.
HARD18 = (
  (39, "dance1_subject2", 4140, 5345),
  (41, "dance2_subject3", 8010, 11215),
  (42, "fightAndSports1_subject1", 8350, 8845),
  (43, "fightAndSports1_subject1", 0, 850),
  (44, "dance1_subject1", 5230, 5955),
  (45, "jumps1_subject1", 3515, 4380),
  (46, "jumps1_subject1", 4455, 6920),
  (47, "jumps1_subject1", 0, 3600),
  (48, "fightAndSports1_subject4", 7720, 10990),
  (49, "fightAndSports1_subject4", 3055, 4295),
  (50, "fightAndSports1_subject4", 1410, 3095),
  (51, "run1_subject2", 1020, 5050),
  (52, "run1_subject2", 4600, 6530),
  (53, "fallAndGetUp2_subject3", 1690, 2805),
  (54, "fightAndSports1_subject1", 865, 1360),
  (55, "jumps1_subject2", 9395, 9810),
  (56, "jumps1_subject2", 9800, 10290),
  (57, "jumps1_subject2", 10280, 12220),
)


def hard18_cache(source: Path, dest: Path) -> Path:
  """Slice before loading so goals and termination respect interval boundaries."""
  meta = json.loads(source.read_text())
  if not meta["complete"] or meta["control_dt"] != 0.02:
    raise ValueError("Hard-18 requires a complete 50 Hz LAFAN cache")
  arrays = meta["arrays"]
  lengths = np.load(source.parent / arrays["clip_len"], allow_pickle=False)
  clips = {Path(name).parent.name: i for i, name in enumerate(meta["names"])}
  if len(clips) != len(lengths) or len(lengths) != len(meta["names"]):
    raise ValueError("Expected unique LAFAN clip names")
  offsets = np.cumsum(lengths) - lengths
  names, spans = [], []
  for number, name, start, end in HARD18:
    if name not in clips or end >= lengths[clips[name]]:
      raise ValueError(f"Missing Hard-18 interval {number} in {name}")
    offset = int(offsets[clips[name]])
    spans.append(slice(offset + start, offset + end + 1))
    names.append(f"published_{number}/{name}/motion")
  lens = [s.stop - s.start for s in spans]
  files = {"clip_len": "clip_len.npy"}
  np.save(dest / files["clip_len"], np.array(lens, dtype=np.int64))
  for key in ("root_p", "root_R", "root_v", "root_w", "q", "qd"):
    src = np.load(source.parent / arrays[key], mmap_mode="r", allow_pickle=False)
    files[key] = f"{key}.npy"
    np.save(dest / files[key], np.concatenate([src[s] for s in spans]))
  cache = dest / "motion_cache.json"
  cache.write_text(json.dumps(dict(meta, names=names, clip_lens=lens, arrays=files)))
  return cache


def select_checkpoints(directory=None, actor=None, world_model=None):
  """Resolve a train.sh pair or explicitly chosen files without guessing a run."""
  if directory is not None:
    if actor is not None or world_model is not None:
      raise ValueError("Use --checkpoint or explicit files, not both")
    if directory.is_file():
      if directory.name == "actor.pt":
        directory = directory.parent
      else:
        raise ValueError("For a custom actor filename, use --actor-ckpt")
    if not (directory / "actor.pt").is_file():
      pairs = sorted(
        p.parent
        for p in directory.glob("logs/*/*/actor.pt")
        if p.with_name("world_model.pt").is_file()
      )
      if len(pairs) != 1:
        candidates = "".join(f"\n  {path}" for path in pairs)
        raise ValueError(
          f"Found {len(pairs)} checkpoint pairs under {directory}/logs."
          f" Pass a single checkpoint directory.{candidates}"
        )
      directory = pairs[0]
    actor, world_model = directory / "actor.pt", directory / "world_model.pt"
  if actor is None:
    raise ValueError("An actor checkpoint is required for tracking")
  for path in [actor, world_model]:
    if path is not None and not path.is_file():
      raise FileNotFoundError(f"Missing checkpoint: {path}")
  if actor.name == "critic.pt" or actor.name == "world_model.pt":
    raise ValueError("Expected a policy checkpoint for --actor-ckpt")
  if world_model is not None and actor.samefile(world_model):
    raise ValueError("Actor and world model must be distinct files")
  return actor, world_model


def tracking_terms(delta, dv, previous_dv, pelvis, dt):
  """Body-mean position and velocity errors, in mm and frames."""
  relative = delta - delta[:, pelvis : pelvis + 1]
  change = torch.zeros_like(dv) if previous_dv is None else dv - previous_dv
  return (
    1000 * delta.norm(dim=-1).mean(-1),
    1000 * relative.norm(dim=-1).mean(-1),
    1000 * dt * dv.norm(dim=-1).mean(-1),
    1000 * dt * change.norm(dim=-1).mean(-1),
  )


def score_windows(wm, weights, states, actions, context, *, pelvis=None):
  """Unroll without teacher forcing. Keep individual windows for finite checks."""
  rep = wm.representation
  truth = rep.represent(states)
  aux_truth = rep.extract_aux_state(states)
  pred, aux = truth[:, 0], aux_truth[:, 0]
  losses = []
  for j in range(7):
    aux, pred = wm.dynamics(pred, actions[:, j], aux, context)
    blocks = rep.loss_blocks(pred, aux)
    target = rep.loss_blocks(truth[:, j + 1], aux_truth[:, j + 1])
    # Same channel weighting as WorldModelLearner._compute_losses.
    width = sum(v.shape[-1] for v in blocks.values())
    loss = (
      sum((v - target[k]).square().sum(-1) * weights[k] for k, v in blocks.items())
      / width
    )
    if pelvis is not None:
      # Reject a window if its decoded body positions diverged, even when
      # the loss blocks alone are finite. Only MSE is reported.
      predicted = rep.world_frame_bodies(aux, pred)[0]
      actual = rep.world_frame_bodies(aux_truth[:, j + 1], truth[:, j + 1])[0]
      delta = predicted - actual
      relative = delta - delta[:, pelvis : pelvis + 1]
      valid = torch.isfinite(1000 * delta.norm(dim=-1).mean(-1))
      valid &= torch.isfinite(1000 * relative.norm(dim=-1).mean(-1))
      loss = loss.masked_fill(~valid, torch.nan)
    losses.append(loss)
  return torch.stack(losses, dim=1)


def clip_metrics(name, planned, n, success, totals, maximum):
  pos, rel, vel, acc, reward = totals
  if planned <= 0 or not 0 <= n <= planned or (success and n != planned):
    raise ValueError(f"Invalid episode length for {name}: {n}/{planned}")
  return dict(
    clip=name,
    planned=planned,
    executed=n,
    success=success,
    normalized_return=reward / (maximum * planned),
    global_mpjpe_mm=pos / n if n else None,
    root_relative_mpjpe_mm=rel / n if n else None,
    velocity_mm_frame=vel / n if n else None,
    acceleration_mm_frame2=acc / (n - 1) if n > 1 else None,
  )


def summarize(rows, totals, windows, rejected=0):
  successes = sum(row["success"] for row in rows)
  by_step = [v / windows for v in totals] if totals is not None and windows else None
  result = dict(
    clips=len(rows),
    successes=successes,
    completion_rate=successes / len(rows),
    executed_steps=sum(r["executed"] for r in rows),
    planned_steps=sum(r["planned"] for r in rows),
    wm_windows=windows,
    wm_mse_by_horizon=by_step,
    wm_mse_7step=sum(by_step) / 7 if by_step else None,
  )
  faults = sum("nonfinite" in r.get("termination", ()) for r in rows)
  if faults or rejected:
    result.update(numeric_fault_clips=faults, wm_nonfinite_windows=rejected)
  for key in (
    "normalized_return",
    "global_mpjpe_mm",
    "root_relative_mpjpe_mm",
    "velocity_mm_frame",
    "acceleration_mm_frame2",
  ):
    values = [r[key] for r in rows if r[key] is not None]
    result[key] = sum(values) / len(values) if values else None
  result["acceleration_clips"] = sum(r["executed"] > 1 for r in rows)
  return result


def rollout(env, actor, wm, weights, clip_ids):
  """Run each clip until its first termination, then mask that slot permanently."""
  from supermimic.tasks.task_spec import build_actor_obs_td

  device = env.device
  rep = wm.representation
  command = env.command_manager.get_term("motion")
  motion = command.motion
  pelvis = list(command.cfg.body_names).index("pelvis_link")
  size = len(clip_ids)
  # Fill the final batch without counting the repeated environments.
  ids = torch.arange(env.num_envs, device=device)
  clips = ids % size + clip_ids.start
  starts = motion.motion_starts[clips]
  planned = motion.motion_ends[clips] - 1 - starts

  def select(env_ids):
    command.time_steps[env_ids] = starts[env_ids]

  command._external_sampling = select
  obs, _ = env.reset()
  command._fresh_reset.zero_()
  if not torch.equal(command.time_steps, starts):
    raise RuntimeError("Simulator did not reset to the first reference frame")
  terrain = getattr(env, "_resident_terrain", None)
  if terrain is not None:
    scenes = terrain.scene_ids(motion.root_pos_w[starts, :2])
    if not torch.equal(scenes, clips):
      raise RuntimeError("GRAIL terrain bank and motion order disagree")
  context = wm.sim_context.read(env)

  def sensor(obs, ctx):
    return rep.compute_actor_sensor(
      rep.represent(obs["full_state"]), ctx, sim_actor_obs=obs["actor"], noisy=False
    )

  history = sensor(obs, context)[:, None].repeat(1, 10, 1)
  maximum = env.step_dt * sum(
    t.weight for t in env.cfg.rewards.values() if t.weight > 0
  )
  live = ids < size
  success = torch.zeros_like(live)
  numeric = torch.zeros_like(live)
  count = torch.zeros_like(ids)
  sums = torch.zeros((env.num_envs, 5), dtype=torch.float64, device=device)
  wm_sum = sums.new_zeros(7)
  windows = 0
  rejected = 0
  previous = None
  manager = env.termination_manager
  reasons = torch.zeros(
    (env.num_envs, len(manager.active_terms)), dtype=torch.bool, device=device
  )
  steps = int(planned.max())
  for step in range(steps):
    frames = command.time_steps.clone()
    _, goal = rep.compute_wm_goal(
      motion, frames, rep.extract_aux_state(obs["full_state"])
    )
    action = actor(build_actor_obs_td({"motion": goal}, history))
    bad_action = ~torch.isfinite(action).all(-1)
    action = torch.where((live & ~bad_action)[:, None], action, 0.0)
    if weights is not None and step % 8 == 0:
      states = [obs["full_state"].clone()]
      actions = []
      window_context = context.clone()
    if weights is not None and step % 8 < 7:
      actions.append(action.clone())
    obs, reward, term, trunc, _ = env.step(action)
    term, trunc = term.bool().clone(), trunc.bool().clone()
    if "invalid_physics" in manager.active_terms:
      term |= manager.get_term("invalid_physics").bool()
    at_end = manager.get_term("motion_end").bool()
    rp, _, rv, _ = motion.body_state(starts + torch.minimum(count + 1, planned))
    delta = command.robot_body_pos_w - env.scene.env_origins[:, None] - rp
    dv = command.robot_body_lin_vel_w - rv
    metrics = tracking_terms(delta, dv, previous, pelvis, env.step_dt)
    previous = dv
    vals = torch.stack((*metrics, reward), dim=-1)
    finite = torch.isfinite(vals).all(-1) & torch.isfinite(obs["full_state"]).all(-1)
    if (live & (frames != starts + count)).any():
      raise RuntimeError(f"Reference frame mismatch at step {step}")
    # Score only the finite prefix. A fault in one slot must not discard
    # independent clips or turn a simultaneous motion_end into a success.
    fault = bad_action | ~finite
    numeric |= live & fault
    valid = live & ~fault
    sums += torch.where(valid[:, None], vals, 0.0).double()
    count += valid.long()
    term |= fault
    success |= live & trunc & at_end & ~term & (count == planned)
    resets = (term | trunc).nonzero().flatten()
    if len(resets):
      first_done = resets[live[resets]]
      reasons[first_done] = torch.stack(
        [manager.get_term(k).bool() for k in manager.active_terms], -1
      )[first_done]
    live &= ~(term | trunc)
    if (live & (count >= planned)).any():
      raise RuntimeError("Motion did not terminate on its last frame")

    # A finished clip never becomes live again, even when the simulator resets
    # its slot. Thus live at step 7 excludes every terminal crossing.
    if weights is not None and step % 8 < 7:
      states.append(obs["full_state"].clone())
      if step % 8 == 6 and live.any():
        losses = score_windows(
          wm,
          weights,
          torch.stack(states, 1)[live],
          torch.stack(actions, 1)[live],
          window_context[live],
          pelvis=pelvis,
        )
        finite_windows = losses[torch.isfinite(losses).all(-1)]
        wm_sum += finite_windows.double().sum(0)
        windows += len(finite_windows)
        rejected += len(losses) - len(finite_windows)
    if not live.any():
      break
    if len(resets):
      obs, _ = env.reset(env_ids=resets)
      context = wm.sim_context.read(env)
    history = torch.cat((history[:, 1:], sensor(obs, context)[:, None]), 1)
    if (step + 1) % 1000 == 0:
      print(f"Step {step + 1}/{steps}, {int(live.sum())} motions active", flush=True)

  rows = [
    clip_metrics(motion.names[c], p, n, ok, values, maximum)
    for c, p, n, ok, values in zip(
      clip_ids,
      planned[:size].tolist(),
      count[:size].tolist(),
      success[:size].tolist(),
      sums[:size].tolist(),
      strict=True,
    )
  ]
  for row, mask, failed in zip(
    rows, reasons[:size].tolist(), numeric[:size].tolist(), strict=True
  ):
    row["termination"] = [
      name for name, flag in zip(manager.active_terms, mask, strict=True) if flag
    ]
    if failed:
      row["termination"].append("nonfinite")
  # A fault on transition eight leaves the first seven predictions valid.
  # Unlike other terminal transitions, the faulty step is not scored.
  expected = sum(
    (r["executed"] + int("nonfinite" in r["termination"])) // 8 for r in rows
  )
  if weights is not None and windows + rejected != expected:
    raise RuntimeError("Unexpected number of nonterminal prediction windows")
  return rows, wm_sum, windows, rejected
