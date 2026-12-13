import torch
from supermimic.models import MultiEncoderAE
from supermimic.runners.exporter import _SingleEncoderOnnx
from supermimic.tasks.dataset import DatasetOptions, resolve_dataset
from types import SimpleNamespace

from supermimic.phys_backend.model import PhysDynamics
from tensordict import TensorDict
from tests.conftest import make_actor_specs


def test_collision_asset_is_independent_of_observation(tmp_path):
  folder = tmp_path / "grail"
  folder.mkdir()
  for name in ("motion_cache.json", "terrain_bank.npz"):
    (folder / name).touch()
  blind = resolve_dataset(
    DatasetOptions(dataset="grail", data_root=str(tmp_path), env_input="none"), None
  )
  observed = resolve_dataset(
    DatasetOptions(dataset="grail", data_root=str(tmp_path)), None
  )
  assert blind[:2] == observed[:2]
  assert blind[2] is False and observed[2] is True


def test_link_clearance_queries_the_surface_at_world_xy():
  origin = torch.tensor([[4.0, -2.0, 1.0]])
  offsets = torch.tensor([[[1.25, 0.15, -0.3], [-0.23, 0.8, -0.6]]])
  velocity = torch.zeros(1, 1)
  kin = (offsets, None, None, None, torch.zeros(1, 6, 1))
  model = SimpleNamespace(
    dyn=SimpleNamespace(generalized_velocity=lambda *args: velocity),
    cb_chain=torch.ones(1, 2), cb_idx=[0, 1],
    terrain=SimpleNamespace(height=lambda xy: xy[..., 0] + 2 * xy[..., 1]),
  )
  state = (origin, torch.eye(3)[None], None, None, None, None)
  result = PhysDynamics.foot_features(model, state, kin, origin).reshape(1, 2, 7)
  points = origin[:, None] + offsets
  torch.testing.assert_close(result[..., 0], points[..., 2] - model.terrain.height(points[..., :2]))
  model.terrain = None
  flat = PhysDynamics.foot_features(model, state, kin, origin).reshape(1, 2, 7)
  torch.testing.assert_close(flat[..., 0], points[..., 2])


def test_exported_actor_uses_latest_heightmap_and_proprio_history():
  widths = [3, 3, 29, 29, 29, 441]
  batch, history_length = 2, 3
  tasks = make_actor_specs(velocity=False)
  actor = MultiEncoderAE(
    sum(widths),
    29,
    tasks,
    {"motion": 1.0},
    8,
    (32, 16),
    0.0,
    history_length,
    terrain_dim=441,
  ).eval()
  history = torch.randn(batch, history_length, sum(widths))
  goal = torch.randn(batch, tasks[0].goal_dim)
  obs = TensorDict({"history": history, "goal_motion": goal}, batch_size=[batch])
  term_major = torch.cat([v.flatten(1) for v in history.split(widths, dim=-1)], dim=-1)
  exported = _SingleEncoderOnnx(actor, "motion", widths)
  torch.testing.assert_close(
    actor(obs), exported(torch.cat((term_major, goal), dim=-1))
  )
  before = actor(obs).detach()
  history[:, :-1, -441:] += 10
  torch.testing.assert_close(before, actor(obs))
  history[:, -1, -441:] += 10
  assert not torch.allclose(before, actor(obs))
