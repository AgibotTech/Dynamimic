import math

import torch

from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg


def _sampler(
  num_envs: int = 1, bin_count: int = 4, frame_count: int = 40, **cfg
) -> ReturnSampler:
  return ReturnSampler(
    ReturnSamplerCfg(**cfg), bin_count, frame_count, num_envs, max_step_reward=1.0
  )


def _step(
  s: ReturnSampler, frame, reward, terminated=False, clip_end=False, timed_out=False
):
  n = s._frames.shape[0]
  return s.record(
    torch.full((n,), frame),
    torch.full((n,), float(reward)),
    torch.full((n,), terminated),
    torch.full((n,), clip_end),
    torch.full((n,), timed_out),
  )


def test_unmeasured_bins_read_v_max_and_sampling_starts_uniform() -> None:
  s = _sampler(horizon=1)
  assert torch.equal(s.value, torch.full((4,), 100.0))
  w = _step(s, 25, 1.0)
  assert torch.allclose(w, torch.full((4,), 0.25))


def test_record_returns_a_distribution_every_horizon_steps() -> None:
  s = _sampler(horizon=3)
  assert _step(s, 5, 1.0) is None
  assert _step(s, 6, 1.0) is None
  w = _step(s, 7, 1.0)
  assert w is not None and abs(float(w.sum()) - 1.0) < 1e-6


def test_a_fall_stops_after_its_own_reward() -> None:
  s = _sampler(horizon=1)
  _step(s, 5, 0.3, terminated=True)
  assert abs(float(s.value[0]) - 0.3) < 1e-5


def test_a_clip_end_bootstraps_from_the_mean_value() -> None:
  s = _sampler(horizon=1)
  s.value[:] = torch.tensor([20.0, 40.0, 60.0, 80.0])
  _step(s, 39, 0.3, clip_end=True)
  assert abs(float(s.value[3]) - (0.3 + 0.99 * 50.0)) < 1e-4


def test_a_time_out_and_the_buffer_end_bootstrap_from_the_next_bin() -> None:
  for flags in ({"timed_out": True}, {}):
    s = _sampler(horizon=1)
    s.value[1] = 20.0
    _step(s, 9, 0.3, **flags)
    assert abs(float(s.value[0]) - (0.3 + 0.99 * 20.0)) < 1e-4


def test_returns_discount_back_from_a_fall() -> None:
  s = _sampler(horizon=3)
  _step(s, 0, 1.0)
  _step(s, 1, 1.0)
  _step(s, 2, 1.0, terminated=True)
  expected = (1 + 0.99 * (1 + 0.99) + (1 + 0.99) + 1) / 3
  assert abs(float(s.value[0]) - expected) < 1e-5


def test_episodes_split_samples() -> None:
  s = _sampler(horizon=2)
  _step(s, 0, 1.0, terminated=True)
  _step(s, 1, 0.5, terminated=True)
  assert float(s.count[0]) == 2.0
  assert abs(float(s.value[0]) - 0.75) < 1e-6


def test_value_is_an_exact_mean_up_to_memory_then_an_average_over_memory() -> None:
  s = _sampler(horizon=1, memory=4)
  for reward in (1.0, 2.0, 3.0, 4.0):
    _step(s, 5, reward, terminated=True)
  assert abs(float(s.value[0]) - 2.5) < 1e-6
  _step(s, 5, 9.0, terminated=True)
  assert abs(float(s.value[0]) - (2.5 + (9.0 - 2.5) / 5)) < 1e-6
  _step(s, 5, 9.0, terminated=True)
  assert float(s.count[0]) == 5.0


def test_focus_concentrates_on_low_return() -> None:
  s = _sampler(horizon=1, explore=0.0, keep=0.0)
  s.value[1] = 70.0
  w = _step(s, 25, 1.0)
  assert abs(float(w[1] / w[0]) - math.exp(25 * 0.3)) / math.exp(7.5) < 1e-3


def test_keep_holds_a_solved_hard_part_of_a_long_clip() -> None:
  s = _sampler(horizon=1, bin_count=64, frame_count=640, keep=0.1)
  s.value[10:12] = 0.0
  _step(s, 600, 1.0)
  s.value[10:12] = 100.0
  w = _step(s, 600, 1.0)
  explore_and_focus = 0.5 / 64 + 0.4 / 64
  assert abs(float(w.sum()) - 1.0) < 1e-6
  assert float(w[10:12].sum()) - 2 * explore_and_focus > 0.09
  assert abs(float(w[30]) - explore_and_focus) < 1e-4


def test_focus_spread_thin_earns_almost_no_keep() -> None:
  s = _sampler(horizon=1, bin_count=1000, frame_count=10000, keep=0.1)
  s.value[7] = 0.0
  _step(s, 9000, 1.0)
  s.value[7] = 100.0
  for _ in range(50):
    w = _step(s, 9000, 1.0)
  assert float(s.effort.sum() - s.effort[7]) < 0.06
  assert float(w[7]) - (0.9 / 1000) > 0.09


def test_golden_stream() -> None:
  s = _sampler(num_envs=4, bin_count=16, frame_count=160)
  gen = torch.Generator().manual_seed(99)
  weights = None
  for _ in range(60):
    frames = torch.randint(0, 160, (4,), generator=gen)
    rewards = torch.rand(4, generator=gen)
    terminated = torch.rand(4, generator=gen) < 0.15
    clip_end = (torch.rand(4, generator=gen) < 0.05) & ~terminated
    timed_out = (torch.rand(4, generator=gen) < 0.05) & ~terminated & ~clip_end
    out = s.record(frames, rewards, terminated, clip_end, timed_out)
    if out is not None:
      weights = out
  assert weights is not None
  assert torch.allclose(weights, torch.tensor(GOLDEN), atol=1e-6)


GOLDEN = [
  0.03130187,
  0.03134733,
  0.03201599,
  0.03608831,
  0.04007206,
  0.31132525,
  0.03760373,
  0.03675647,
  0.07033682,
  0.0331141,
  0.03324675,
  0.05272575,
  0.05815605,
  0.03189738,
  0.0314665,
  0.13254566,
]
