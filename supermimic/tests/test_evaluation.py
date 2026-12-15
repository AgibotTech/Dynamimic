"""Regression tests for A3 evaluation without a simulator or checkpoints."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from supermimic.evaluation import (
  HARD18,
  clip_metrics,
  hard18_cache,
  score_windows,
  select_checkpoints,
  summarize,
  tracking_terms,
)
from supermimic.learners.wm_learner import WorldModelLearner


def test_select_checkpoint_paths(tmp_path):
  first = tmp_path / "logs" / "a3" / "one"
  first.mkdir(parents=True)
  actor, wm = first / "actor.pt", first / "world_model.pt"
  actor.touch()
  wm.touch()
  for path in (tmp_path, first, actor):
    assert select_checkpoints(path) == (actor, wm)
  second = first.with_name("two")
  second.mkdir()
  (second / "actor.pt").touch()
  (second / "world_model.pt").touch()
  with pytest.raises(ValueError, match="2 checkpoint pairs") as error:
    select_checkpoints(tmp_path)
  assert str(first) in str(error.value) and str(second) in str(error.value)
  custom = tmp_path / "policy_40000.pt"
  actor.rename(custom)
  assert select_checkpoints(actor=custom, world_model=wm) == (custom, wm)
  assert select_checkpoints(actor=custom) == (custom, None)
  with pytest.raises(FileNotFoundError):
    select_checkpoints(actor=actor)
  with pytest.raises(ValueError, match="distinct"):
    select_checkpoints(actor=custom, world_model=custom)


def test_hard18_inclusive_clip_boundaries(tmp_path):
  names = sorted({name for _, name, _, _ in HARD18})
  sizes = np.array([1 + max(e for _, n, _, e in HARD18 if n == name) for name in names])
  np.save(tmp_path / "sizes.npy", sizes)
  np.save(tmp_path / "indices.npy", np.arange(sizes.sum()))
  arrays = dict.fromkeys(
    ("root_p", "root_R", "root_v", "root_w", "q", "qd"), "indices.npy"
  )
  arrays["clip_len"] = "sizes.npy"
  src = tmp_path / "source.json"
  src.write_text(
    json.dumps(
      dict(
        complete=True,
        control_dt=0.02,
        arrays=arrays,
        names=[f"lafan/{n}/motion" for n in names],
      )
    )
  )
  target = tmp_path / "cache"
  target.mkdir()
  meta = json.loads(hard18_cache(src, target).read_text())
  assert len(meta["names"]) == 18
  assert sum(meta["clip_lens"]) == 30038
  assert sum((n - 1) // 8 for n in meta["clip_lens"]) == 3744
  indices = np.load(target / "q.npy")
  offset = sum(sizes[: names.index("dance1_subject2")])
  assert indices[0] == offset + 4140
  assert indices[1205] == offset + 5345
  assert indices[1206] == sum(sizes[: names.index("dance2_subject3")]) + 8010


def test_translation_and_velocity_units():
  delta = torch.tensor([[[0.003, 0.004, 0], [0.003, 0.004, 0]]])
  dv = torch.tensor([[[1.0, 0, 0], [0, 2.0, 0]]])
  pos, rel, vel, acc = tracking_terms(delta, dv, None, 1, 0.02)
  assert [pos.item(), rel.item(), vel.item(), acc.item()] == pytest.approx(
    [5, 0, 30, 0]
  )
  delta[0, 0, 0] += 0.01
  _, rel, _, acc = tracking_terms(delta, dv, dv / 2, 1, 0.02)
  assert (rel.item(), acc.item()) == pytest.approx((5, 15))


def test_clip_weighting_and_failed_prefix():
  short = clip_metrics("failure", 10, 1, False, [2, 1, 2, 0, 0.1], 0.1)
  full = clip_metrics("complete", 8, 8, True, [80, 8, 32, 21, 0.8], 0.1)
  result = summarize([short, full], [1, 2, 3, 4, 5, 6, 7], 1)
  assert result["normalized_return"] == pytest.approx(0.55)
  assert result["completion_rate"] == 0.5
  assert result["global_mpjpe_mm"] == 6
  assert result["acceleration_mm_frame2"] == 3
  assert result["acceleration_clips"] == 1
  assert result["wm_mse_7step"] == 4
  assert summarize([full], None, 0)["wm_mse_7step"] is None
  assert summarize([short], [0] * 7, 0)["wm_mse_7step"] is None


def test_first_step_fault_has_no_tracking_samples():
  row = clip_metrics("fault", 8, 0, False, [0.0] * 5, 0.1)
  row["termination"] = ["nonfinite"]
  result = summarize([row], [0] * 7, 0)
  assert result["numeric_fault_clips"] == 1
  assert result["completion_rate"] == result["normalized_return"] == 0
  assert result["global_mpjpe_mm"] is result["velocity_mm_frame"] is None
  assert result["acceleration_mm_frame2"] is None
  json.dumps(result, allow_nan=False)


def test_open_loop_matches_native_loss_at_every_horizon():
  rep = SimpleNamespace(
    represent=lambda s: s[..., :2],
    extract_aux_state=lambda s: s[..., 2:],
    loss_blocks=lambda x, a: {"pose": x, "root": a},
  )
  weights = {"pose": 4.0, "root": 9.0}
  learner = SimpleNamespace(representation=rep, loss_group_weights=weights)
  wm = SimpleNamespace(representation=rep, dynamics=lambda x, u, a, c: (a + c, x + u))
  states = torch.zeros(2, 8, 3)
  actions = torch.arange(28, dtype=torch.float32).view(2, 7, 2)
  context = torch.tensor([[1.0], [2.0]])
  losses = score_windows(wm, weights, states, actions, context)
  assert losses.shape == (2, 7)
  for j in range(7):
    native, _ = WorldModelLearner._compute_losses(
      learner,
      actions[:, : j + 1].sum(1),
      context * (j + 1),
      states[:, j + 1, :2],
      states[:, j + 1, 2:],
    )
    torch.testing.assert_close(losses[:, j].mean(), native)


@pytest.mark.parametrize(
  "with_model, fault",
  [
    (False, None),
    (True, None),
    (True, "action"),
    (True, "state"),
    (True, "loss"),
    (True, "pose"),
    (True, "first"),
  ],
)
def test_rollout_stops_at_first_failure_and_excludes_terminal_windows(
  with_model, fault
):
  """Three slots, two real clips. A failure on step seven invalidates that window."""
  from supermimic.evaluation import rollout

  zeros = torch.zeros(3, 1, 3)
  motion = SimpleNamespace(
    names=["short", "long"],
    motion_starts=torch.tensor([0, 11]),
    motion_ends=torch.tensor([11, 28]),
    body_state=lambda frames: (zeros, None, zeros, None),
  )
  command = SimpleNamespace(
    cfg=SimpleNamespace(body_names=["pelvis_link"]),
    motion=motion,
    time_steps=torch.zeros(3, dtype=torch.long),
    _fresh_reset=torch.zeros(3, dtype=torch.bool),
    robot_body_pos_w=zeros,
    robot_body_lin_vel_w=zeros,
  )
  terms = {}
  obs = {"full_state": torch.zeros(3, 3), "actor": torch.zeros(3, 1)}

  def reset(env_ids=None):
    command._external_sampling(torch.arange(3) if env_ids is None else env_ids)
    return obs, {}

  def actor(td):
    action = torch.ones(3, 2)
    if fault == "first":
      action[0] = torch.inf
    if fault == "action" and command.time_steps[1] == 18:
      action[1] = torch.nan
    return action

  def step(action):
    assert torch.isfinite(action).all()
    command.time_steps += 1
    if fault == "state" and command.time_steps[1] == 19:
      obs["full_state"][1] = torch.nan
    failed = command.time_steps == 7
    end = command.time_steps == 27
    terms.update(fall=failed, motion_end=end)
    return obs, torch.ones(3), failed, end, {}

  env = SimpleNamespace(
    device="cpu",
    step_dt=1.0,
    num_envs=3,
    cfg=SimpleNamespace(rewards={"r": SimpleNamespace(weight=1.0)}),
    command_manager=SimpleNamespace(get_term=lambda name: command),
    termination_manager=SimpleNamespace(
      get_term=terms.get, active_terms=["fall", "motion_end"]
    ),
    scene=SimpleNamespace(env_origins=torch.zeros(3, 3)),
    reset=reset,
    step=step,
  )

  def dynamics(x, u, a, c):
    pred = x + u
    if fault == "loss":
      pred[0] = torch.inf
    return a, pred

  def decode(a, x):
    position = torch.cat((x, a), -1).unsqueeze(1)
    if fault == "pose":
      position[0] = torch.nan
    return (position,)

  rep = SimpleNamespace(
    represent=lambda x: x[..., :2],
    extract_aux_state=lambda x: x[..., 2:],
    compute_wm_goal=lambda m, t, a: (None, a),
    compute_actor_sensor=lambda x, c, **kw: x,
    loss_blocks=lambda x, a: {"x": x},
    world_frame_bodies=decode,
  )
  model = SimpleNamespace(
    representation=rep,
    sim_context=SimpleNamespace(read=lambda env: torch.zeros(3, 1)),
    dynamics=dynamics,
  )
  rows, sums, n, rejected = rollout(
    env,
    actor,
    model,
    {"x": 1.0} if with_model else None,
    range(2),
  )
  assert len(rows) == 2
  assert not rows[0]["success"]
  if fault == "first":
    assert rows[0]["termination"] == ["nonfinite"]
    assert rows[0]["executed"] == rows[0]["normalized_return"] == 0
  else:
    assert rows[0]["termination"] == ["fall"]
    assert rows[0]["executed"] == 7
    assert rows[0]["normalized_return"] == 0.7
  if fault in ("action", "state"):
    assert not rows[1]["success"] and rows[1]["executed"] == 7
    assert rows[1]["termination"] == ["nonfinite"]
    assert (n, rejected) == (1, 0)
  else:
    assert rows[1]["success"] and rows[1]["executed"] == 16
    assert rows[1]["termination"] == ["motion_end"]
    assert n + rejected == (2 if with_model else 0)
    assert rejected == (2 if fault in ("loss", "pose") else 0)
  result = summarize(rows, sums.tolist() if with_model else None, n, rejected)
  assert result["velocity_mm_frame"] == result["acceleration_mm_frame2"] == 0
  assert result.get("wm_nonfinite_windows", 0) == rejected
  json.dumps(result, allow_nan=False)
  torch.testing.assert_close(sums, n * torch.arange(1, 8, dtype=torch.float64).square())
