from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path

import mujoco
import torch

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_mul

from .env_cfgs import gencoord_env_cfg


ASSET_ROOT = Path(__file__).parent / "assets" / "a3_vibe"
META = json.loads((ASSET_ROOT / "meta.json").read_text())
JOINT_NAMES = tuple(META["joint_names"])
TRACKED_BODIES = tuple(META["tracked_bodies"])
ACTION_SCALE = dict(zip(JOINT_NAMES, META["action_scale"], strict=True))
RANDOMIZATION_PROFILE = "vibe_base"


def a3_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot.xml"))


def a3_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=a3_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 1.3), joint_pos={".*": 0.0}
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlActuatorCfg(target_names_expr=JOINT_NAMES),),
      soft_joint_pos_limit_factor=0.9,
    ),
  )


def _env_ids(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device)
  return env_ids


@requires_model_fields("geom_friction")
def vibe_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: tuple[float, float],
  asset_cfg: SceneEntityCfg,
  clean: bool = False,
) -> None:
  del asset_cfg
  ids = _env_ids(env, env_ids)
  mu = torch.ones((len(ids), 1), device=env.device)
  if not clean:
    mu.uniform_(*ranges)
  env.sim.model.geom_friction[ids, :, 0] = mu
  if not hasattr(env, "_a3_vibe_friction"):
    env._a3_vibe_friction = torch.empty(env.num_envs, 1, device=env.device)
  env._a3_vibe_friction[ids] = mu


@requires_model_fields("body_ipos", recompute=RecomputeLevel.set_const)
def vibe_torso_com(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: dict[int, tuple[float, float]],
  asset_cfg: SceneEntityCfg,
  clean: bool = False,
) -> None:
  ids = _env_ids(env, env_ids)
  robot = env.scene[asset_cfg.name]
  local_id = robot.body_names.index("torso_Link")
  body_id = int(robot.indexing.body_ids[local_id])
  if not hasattr(env, "_a3_vibe_nominal_torso_com"):
    env._a3_vibe_nominal_torso_com = env.sim.model.body_ipos[:, body_id].clone()
    env._a3_vibe_com_offset = torch.zeros(env.num_envs, 3, device=env.device)
  delta = torch.zeros((len(ids), 3), device=env.device)
  if not clean:
    for axis in range(3):
      delta[:, axis].uniform_(*ranges[axis])
  env._a3_vibe_com_offset[ids] = delta
  env.sim.model.body_ipos[ids, body_id] = (
    env._a3_vibe_nominal_torso_com[ids] + delta
  )


def vibe_joint_offset(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  bias_range: tuple[float, float],
  asset_cfg: SceneEntityCfg,
  clean: bool = False,
) -> None:
  ids = _env_ids(env, env_ids)
  robot = env.scene[asset_cfg.name]
  offset = torch.zeros((len(ids), robot.num_joints), device=env.device)
  if not clean:
    offset.uniform_(*bias_range)
  if not hasattr(env, "_a3_vibe_joint_offset"):
    env._a3_vibe_joint_offset = torch.zeros_like(robot.data.encoder_bias)
  env._a3_vibe_joint_offset[ids] = offset
  robot.data.encoder_bias[ids] = -offset


def rotation_vector_quaternion(vector: torch.Tensor) -> torch.Tensor:
  angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
  xyz = vector * (0.5 * torch.sinc(angle / (2.0 * torch.pi)))
  return torch.cat((torch.cos(angle / 2.0), xyz), dim=-1)


def a3_motion_end(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  command = env.command_manager.get_term(command_name)
  return command.time_steps + 1 >= (
    command.motion.clip_end_for_frames(command.time_steps) - 1
  )


class VibeMotionCommand(MotionCommand):

  def __init__(self, cfg: VibeMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._fresh_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._last_reset_frames = torch.full_like(self.time_steps, -1)
    self._reference_dt = 0.0

  def compute(self, dt: float) -> None:
    self._reference_dt = dt
    self._update_metrics()
    self.time_left -= dt
    resample_ids = (self.time_left <= 0.0).nonzero().flatten()
    if len(resample_ids) > 0:
      self._resample(resample_ids)
      self._env.sim.forward()
    self._update_command()

  def _update_command(self) -> None:
    if self._reference_dt > 0.0:
      last_valid = self.motion.clip_end_for_frames(self.time_steps) - 1
      next_frames = self.time_steps + (~self._fresh_reset).long()
      if self.cfg.sampling_mode == "external":
        next_frames = torch.minimum(next_frames, last_valid)
      self.time_steps.copy_(next_frames)
      escaped = torch.where(next_frames > last_valid)[0]
      if len(escaped) > 0:
        self._resample_command(escaped)
        self._env.sim.forward()
    self._fresh_reset.zero_()
    self.update_relative_body_poses()
    if self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1.0 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.cfg.sampling_mode == "external":
      self._external_sampling(env_ids)
    elif self.cfg.sampling_mode == "start":
      self.time_steps[env_ids] = self.motion.motion_starts[0]
    elif self.cfg.sampling_mode == "uniform":
      self._uniform_sampling(env_ids)
    else:
      self._adaptive_sampling(env_ids)

    terrain = getattr(self._env, '_resident_terrain', None)
    if terrain is not None:
      terrain.select(self._env, env_ids)
    self._fresh_reset[env_ids] = True
    self._last_reset_frames[env_ids] = self.time_steps[env_ids]

    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

    def noise(ranges: dict, keys: tuple[str, ...]) -> torch.Tensor:
      result = torch.empty((len(env_ids), len(keys)), device=self.device)
      for axis, key in enumerate(keys):
        result[:, axis].uniform_(*ranges.get(key, (0.0, 0.0)))
      return result

    root_pos += noise(self.cfg.pose_range, ("x", "y", "z"))
    rotation = noise(self.cfg.pose_range, ("roll", "pitch", "yaw"))
    root_ori = quat_mul(rotation_vector_quaternion(rotation), root_ori)
    root_lin_vel += noise(self.cfg.velocity_range, ("x", "y", "z"))
    root_ang_vel += noise(self.cfg.velocity_range, ("roll", "pitch", "yaw"))
    joint_pos = self.joint_pos[env_ids].clone()
    joint_pos += torch.empty_like(joint_pos).uniform_(*self.cfg.joint_position_range)
    limits = self.robot.data.joint_pos_limits[env_ids]
    joint_pos = torch.clamp(joint_pos, limits[:, :, 0], limits[:, :, 1])
    self.robot.write_joint_state_to_sim(
      joint_pos, self.joint_vel[env_ids], env_ids=env_ids
    )
    self.robot.write_root_state_to_sim(
      torch.cat((root_pos, root_ori, root_lin_vel, root_ang_vel), dim=-1),
      env_ids=env_ids,
    )
    self.robot.reset(env_ids=env_ids)
    self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)


@dataclass(kw_only=True)
class VibeMotionCommandCfg(MotionCommandCfg):
  profile: str = RANDOMIZATION_PROFILE
  motion_joint_names: tuple[str, ...] | None = JOINT_NAMES

  def build(self, env: ManagerBasedRlEnv) -> VibeMotionCommand:
    return VibeMotionCommand(self, env)


def a3_vibe_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = gencoord_env_cfg(play=play)
  cfg.scene.entities = {"robot": a3_robot_cfg()}
  cfg.scene.env_spacing = 0.0
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="pelvis_link", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="pelvis_link", entity="robot"),
      fields=("found", "force"), reduce="none", num_slots=1, history_length=4,
    ),
  )
  cfg.actions["joint_pos"].scale = ACTION_SCALE
  old = cfg.commands["motion"]
  values = {item.name: getattr(old, item.name) for item in fields(MotionCommandCfg)}
  values.update(
    anchor_body_name="pelvis_link", body_names=TRACKED_BODIES,
    motion_joint_names=JOINT_NAMES, joint_position_range=(0.0, 0.0) if play else (-0.1, 0.1),
  )
  cfg.commands["motion"] = VibeMotionCommandCfg(**values)
  cfg.events = {
    "foot_friction": EventTermCfg(
      func=vibe_friction, mode="startup",
      params=dict(ranges=(0.3, 1.2), asset_cfg=SceneEntityCfg("robot", geom_names=".*"), clean=play),
    ),
    "base_com": EventTermCfg(
      func=vibe_torso_com, mode="startup",
      params=dict(ranges={0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
                  asset_cfg=SceneEntityCfg("robot", body_names=("torso_Link",)), clean=play),
    ),
    "encoder_bias": EventTermCfg(
      func=vibe_joint_offset, mode="reset",
      params=dict(bias_range=(-0.01, 0.01), asset_cfg=SceneEntityCfg("robot"), clean=play),
    ),
  }
  sensor_names = {
    "robot/imu_ang_vel": "robot/pelvis-angular-velocity",
    "robot/imu_lin_vel": "robot/pelvis-linear-vel",
  }
  for group in cfg.observations.values():
    for term in group.terms.values():
      name = term.params.get("sensor_name")
      if name in sensor_names:
        term.params["sensor_name"] = sensor_names[name]
  cfg.viewer.body_name = "torso_Link"
  cfg.terminations["motion_end"].func = a3_motion_end
  cfg.sim.nconmax = 256
  cfg.sim.njmax = 2048
  assert cfg.sim.mujoco.timestep == 0.005 and cfg.decimation == 4
  assert cfg.sim.mujoco.iterations == 10 and cfg.sim.mujoco.ls_iterations == 20
  return cfg
