from pathlib import Path

import numpy as np
from mjlab.managers import (
  EventTermCfg,
  MetricsTermCfg,
  ObservationTermCfg,
  TerminationTermCfg,
)
from mjlab.managers.event_manager import requires_model_fields
from supermimic.phys_backend.rotations import quat_to_mat

from .numerical_termination import invalid_physics, track_substep
from .terrain_bank import ResidentTerrain
from .terrain_heightmap import FlatTerrain, HeightmapTerrain


def _surface(env, atlas, resident):
  if resident:
    install_bank(env, None, atlas)
    return env._resident_terrain
  return (
    FlatTerrain(env.device) if atlas is None else HeightmapTerrain(atlas, env.device)
  )


def terrain_observation(env, atlas, resident):
  if not hasattr(env, "_tracking_terrain"):
    env._tracking_terrain = _surface(env, atlas, resident)
  robot = env.scene["robot"].data
  position = robot.root_link_pos_w - env.scene.env_origins
  return env._tracking_terrain.patch((position, quat_to_mat(robot.root_link_quat_w)))


@requires_model_fields("geom_dataid", "geom_pos")
def install_bank(env, env_ids, atlas):
  if not hasattr(env, "_resident_terrain"):
    env._resident_terrain = ResidentTerrain(atlas, env.device)
    env._resident_terrain.install(env)


def configure_terrain(cfg, atlas, observe):
  resident = False
  if atlas is not None:
    atlas = str(Path(atlas).expanduser().resolve(strict=True))
    with np.load(atlas, allow_pickle=False) as archive:
      resident = "bank_shapes" in archive
    surface = ResidentTerrain if resident else HeightmapTerrain
    original = cfg.scene.spec_fn

    def add_surface(spec):
      if original is not None:
        original(spec)
      surface(atlas, "cpu").add_to_scene(spec)

    cfg.scene.spec_fn = add_surface
    cfg.scene.env_spacing = 0.0
    if resident:
      cfg.events["resident_terrain"] = EventTermCfg(
        func=install_bank, mode="startup", params={"atlas": atlas}
      )
      cfg.terminations["invalid_physics"] = TerminationTermCfg(func=invalid_physics)
      cfg.metrics["invalid_physics_track"] = MetricsTermCfg(
        func=track_substep, per_substep=True
      )
      cfg.sim.contact_sensor_maxmatch = max(cfg.sim.contact_sensor_maxmatch, 512)
  if observe:
    cfg.observations["actor"].terms["terrain_heightmap"] = ObservationTermCfg(
      func=terrain_observation, params={"atlas": atlas, "resident": resident}
    )
