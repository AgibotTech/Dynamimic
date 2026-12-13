from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  subtract_frame_transforms,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.tracking.mdp.commands import MotionLoader
  from mjlab.utils.forward_kinematics import ForwardKinematics

  from supermimic.sim_context import SimContext

from supermimic.utils.analytic_ik import AnalyticIK
from supermimic.utils.gencoord_helpers import (
  compute_gencoord_state,
  decompose_rep_state,
  infer_num_joints_from_state_dim,
  rep_state_dim_from_num_joints,
)
from supermimic.utils.helpers import (
  quat_integrate,
  quat_to_rot6d,
  rodrigues_apply,
  rodrigues_precompute,
  rot6d_to_matrix,
)
from supermimic.utils.maxcoord_helpers import (
  compute_maxcoord_rep_state,
  decompose_maxcoord_rep_state,
  maxcoord_full_state_dim,
  maxcoord_prediction_dim,
  maxcoord_rep_state_dim,
  reconstruct_full_from_aux_and_rep,
  world_frame_bodies,
)
from supermimic.utils.tracking_reward import tracking_reward


def create_representation(
  name: str,
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
  actor_obs_mode: str,
) -> StateRepresentation:
  if name == "gencoord":
    num_joints = infer_num_joints_from_state_dim(full_state_dim)
    rep: StateRepresentation = GenCoordRepresentation(num_joints, default_joint_pos)
  elif name == "maxcoord":
    if full_state_dim % 13 != 0:
      raise ValueError(
        f"Maxcoord full_state_dim ({full_state_dim}) must be divisible by 13"
      )
    rep = MaxCoordRepresentation(full_state_dim // 13, default_joint_pos)
  else:
    raise ValueError(
      f"Unknown representation: {name}. Must be 'gencoord' or 'maxcoord'."
    )
  rep.actor_obs_mode = actor_obs_mode
  if actor_obs_mode == "proprio":
    rep.register_buffer(
      "_proprio_noise_bounds",
      rep.proprio_noise_bounds(num_actions, default_joint_pos.device),
      persistent=False,
    )
  rep.dt = dt
  rep.substep_coeff = (decimation + 1) / (2 * decimation)
  return rep


NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5

GOAL_REL_POS_DIM = 3 * NUM_GOAL_FRAMES
GOAL_REL_ORI_DIM = 6 * NUM_GOAL_FRAMES


def actor_goal_dim(num_goals: int) -> int:
  return num_goals - GOAL_REL_POS_DIM


PROPRIO_NOISE_HALF_WIDTHS: dict[str, float] = {
  "projected_gravity": 0.05,
  "base_ang_vel": 0.2,
  "joint_pos": 0.01,
  "joint_vel": 0.5,
  "actions": 0.0,
}


def term_major_to_temporal(
  flat: torch.Tensor, term_widths: list[int], history_length: int
) -> torch.Tensor:
  parts = []
  off = 0
  for w in term_widths:
    chunk = flat[..., off : off + history_length * w]
    parts.append(chunk.unflatten(-1, (history_length, w)))
    off += history_length * w
  return torch.cat(parts, dim=-1)


def extract_actor_goal(wm_goal: torch.Tensor) -> torch.Tensor:
  tail = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
  return torch.cat([wm_goal[..., :-tail], wm_goal[..., -GOAL_REL_ORI_DIM:]], dim=-1)


def _root_loss_blocks(aux_state: torch.Tensor) -> dict[str, torch.Tensor]:
  rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
  return {"root_pos": aux_state[..., :3], "root_ori": rot * math.sqrt(0.5)}


def _assemble_goal(
  content: torch.Tensor,
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  rel_pos, rel_ori = assemble_anchor_window(
    root_pos, root_quat, target_pos, target_quat
  )
  wm_goal = torch.cat([content, rel_pos, rel_ori], dim=-1)
  actor_goal = torch.cat([content, rel_ori], dim=-1)
  return wm_goal, actor_goal


def goal_window_indices(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  clip = torch.searchsorted(motion.motion_ends, motion_times, right=True)
  clip = clip.clamp(max=motion.motion_ends.numel() - 1)
  last_valid = motion.motion_ends[clip] - 1
  offsets = (
    torch.arange(NUM_GOAL_FRAMES, device=motion_times.device) * GOAL_FRAME_STRIDE
  )
  return torch.minimum(motion_times[:, None] + offsets, last_valid[:, None])


def motion_goal_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  idx = goal_window_indices(motion, motion_times)
  frames = torch.cat([motion.joint_pos[idx], motion.joint_vel[idx]], dim=-1)
  return frames.reshape(frames.shape[0], -1)


def motion_anchor_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  idx = goal_window_indices(motion, motion_times)
  return motion.root_pos_w[idx], motion.root_quat_w[idx]


def assemble_anchor_window(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  num_envs, num_frames = target_pos.shape[:2]
  root_pos = root_pos[:, None, :].expand(num_envs, num_frames, 3).reshape(-1, 3)
  root_quat = root_quat[:, None, :].expand(num_envs, num_frames, 4).reshape(-1, 4)
  rel_pos, rel_ori_w = subtract_frame_transforms(
    root_pos, root_quat, target_pos.reshape(-1, 3), target_quat.reshape(-1, 4)
  )
  rel_pos = rel_pos.reshape(num_envs, -1)
  rel_ori = quat_to_rot6d(rel_ori_w).reshape(num_envs, -1)
  return rel_pos, rel_ori


_compiled_assemble_goal = torch.compile(_assemble_goal)


class StateRepresentation(nn.Module, ABC):

  full_state_dim: int
  rep_state_dim: int
  prediction_dim: int
  num_joints: int
  actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state"

  LOSS_WEIGHT_CONFIG: dict[str, str] = {
    "root_pos": "nominal_error_root_pose_pos",
    "root_ori": "nominal_error_root_pose_ori",
  }

  substep_coeff: float = 1.0


  @abstractmethod
  def represent(self, full_state: torch.Tensor) -> torch.Tensor: ...

  @abstractmethod
  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    ...

  @abstractmethod
  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    ...

  @abstractmethod
  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    ...

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    self.terrain = getattr(env, "_tracking_terrain", None)
    if self.terrain is not None:
      if self.actor_obs_mode != 'proprio':
        raise ValueError('Heightmap input requires --runner.actor-obs proprio')
      from supermimic.terrain_encoder import HEIGHTMAP_DIM
      self._proprio_noise_bounds = torch.cat((self._proprio_noise_bounds, torch.zeros(HEIGHTMAP_DIM, device=env.device)))
    self._soft_joint_pos_limits = env.scene["robot"].data.soft_joint_pos_limits[0]
    self._vibe_base = hasattr(env, "_a3_vibe_joint_offset")
    if self._vibe_base:
      if not isinstance(self, GenCoordRepresentation):
        raise ValueError("The A3 VIBE adapter requires GenCoord observations")
      self._vibe_bias_columns = sim_context.find("encoder_bias")
      if self._vibe_bias_columns is None:
        raise ValueError("VIBE A3 requires the actual per-episode encoder bias context")
      self.register_buffer("_vibe_bias_scale", sim_context.scale[self._vibe_bias_columns].clone())
      self.register_buffer("_vibe_bias_mean", sim_context.mean[self._vibe_bias_columns].clone())
      bounds = [0.0] + [0.05] * 3 + [0.0] * 3 + [0.2] * 3
      bounds += [0.01] * self.num_joints + [0.5] * self.num_joints
      self.register_buffer("_vibe_rep_noise_bounds", torch.tensor(bounds, device=env.device))

  @abstractmethod
  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    ...

  @abstractmethod
  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    ...

  def proprio_obs_dim(self, num_actions: int) -> int:
    return sum(self.proprio_term_widths(num_actions))

  def proprio_term_widths(self, num_actions: int) -> list[int]:
    widths = [3, 3, self.num_joints, self.num_joints, num_actions]
    if getattr(self, 'terrain', None) is not None:
      widths.append(self.terrain.offset.shape[0])
    return widths

  def proprio_noise_bounds(
    self, num_actions: int, device: torch.device | str
  ) -> torch.Tensor:
    widths = self.proprio_term_widths(num_actions)
    halves = list(PROPRIO_NOISE_HALF_WIDTHS.values())
    if getattr(self, 'terrain', None) is not None:
      halves.append(0.0)
    return torch.cat(
      [torch.full((w,), h, device=device) for w, h in zip(widths, halves, strict=True)]
    )

  def actor_obs_dim(self, num_actions: int, num_goals: int, history_length: int) -> int:
    sensor_or_state = (
      self.rep_state_dim
      if self.actor_obs_mode == "rep_state"
      else self.proprio_obs_dim(num_actions)
    )
    return history_length * sensor_or_state + actor_goal_dim(num_goals)

  def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
    return obs + ((torch.rand_like(obs) * 2 - 1) * self._proprio_noise_bounds).detach()

  def compute_actor_sensor(
    self,
    rep_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    aux_state: torch.Tensor | None = None,
    joint_state: torch.Tensor | None = None,
    last_action: torch.Tensor | None = None,
    sim_actor_obs: torch.Tensor | None = None,
    noisy: bool = False,
  ) -> torch.Tensor:
    if self.actor_obs_mode == "rep_state":
      if getattr(self, "_vibe_base", False):
        z, gravity, velocity, omega, q, qdot = decompose_rep_state(rep_state)
        bias = sim_ctx[..., self._vibe_bias_columns] * self._vibe_bias_scale + self._vibe_bias_mean
        sensor = torch.cat([z, gravity, velocity, omega, q + bias, qdot], dim=-1)
        noise = ((torch.rand_like(sensor) * 2 - 1) * self._vibe_rep_noise_bounds).detach()
        return sensor + noise
      return rep_state
    if sim_actor_obs is not None:
      obs = sim_actor_obs
    else:
      if aux_state is None or joint_state is None or last_action is None:
        raise ValueError(
          "aux_state, joint_state and last_action are required to synthesize "
          "proprio obs (no sim_actor_obs provided)"
        )
      obs = self.compute_wm_obs(rep_state, aux_state, joint_state, sim_ctx)
      obs = torch.cat([obs, last_action], dim=-1)
      if getattr(self, 'terrain', None) is not None:
        patch = self.terrain.patch((aux_state[..., :3], matrix_from_quat(aux_state[..., 3:7])))
        obs = torch.cat((obs, patch), dim=-1)
    if noisy:
      obs = self.add_proprio_noise(obs)
    return obs

  def add_actor_goal_noise(self, actor_goal: torch.Tensor) -> torch.Tensor:
    if not getattr(self, "_vibe_base", False):
      return actor_goal
    current = actor_goal[..., -GOAL_REL_ORI_DIM : -GOAL_REL_ORI_DIM + 6]
    jitter = ((torch.rand_like(current) * 2 - 1) * 0.05).detach()
    return torch.cat([
      actor_goal[..., :-GOAL_REL_ORI_DIM], current + jitter,
      actor_goal[..., -GOAL_REL_ORI_DIM + 6 :],
    ], dim=-1)

  def build_actor_obs(
    self, sensor_history: torch.Tensor, actor_goal: torch.Tensor
  ) -> torch.Tensor:
    return torch.cat([sensor_history.flatten(start_dim=1), actor_goal], dim=-1)


  def compute_wm_goal(
    self,
    motion: MotionLoader,
    motion_times: torch.Tensor,
    aux_state: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    content = motion_goal_window(motion, motion_times)
    target_pos, target_quat = motion_anchor_window(motion, motion_times)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    return _compiled_assemble_goal(
      content, root_pos, root_quat, target_pos, target_quat
    )

  @abstractmethod
  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ...

  def compute_wm_reward_from_reference(
    self,
    next_rep_state: torch.Tensor,
    next_aux_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    target_body_pos_w: torch.Tensor,
    target_body_quat_w: torch.Tensor,
    target_body_lin_vel_w: torch.Tensor,
    target_body_ang_vel_w: torch.Tensor,
  ) -> torch.Tensor:
    return tracking_reward(
      next_aux_state,
      *self.world_frame_bodies(next_aux_state, next_rep_state),
      next_joint_state,
      action,
      last_action,
      target_body_pos_w,
      target_body_quat_w,
      target_body_lin_vel_w,
      target_body_ang_vel_w,
      self._soft_joint_pos_limits,
      self.dt,
    )

  @abstractmethod
  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    ...


class GenCoordRepresentation(StateRepresentation):

  LOSS_WEIGHT_CONFIG = {
    **StateRepresentation.LOSS_WEIGHT_CONFIG,
    "joint_pos": "nominal_error_joint_pos",
    "joint_vel": "nominal_error_joint_vel",
  }

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    super().__init__()
    self.num_joints = num_joints
    self.full_state_dim = 13 + 2 * num_joints
    self.rep_state_dim = rep_state_dim_from_num_joints(num_joints)
    self.prediction_dim = 6 + num_joints
    self._default_joint_pos = default_joint_pos
    self.fk: ForwardKinematics

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    super().bind(env, sim_context)
    self.fk = env.command_manager.get_term("motion").motion.fk

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    flat = full_state.reshape(-1, self.full_state_dim)
    rep = compute_gencoord_state(flat)
    return rep.reshape(*full_state.shape[:-1], -1)

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return full_state[..., :7]

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    N = self.num_joints
    c = self.substep_coeff
    _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6 : 6 + N]

    next_v_cur = v_b + dv_b
    next_w_cur = w_b + dw_b
    next_vj = vj + dvj
    next_qj = qj + (vj + c * dvj) * dt

    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, v_b + c * dv_b)
    w_pose = quat_apply(root_quat, w_b + c * dw_b)
    next_root_pos = root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)

    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    world_down = torch.zeros_like(v_global)
    world_down[..., 2] = -1.0
    next_g_b = quat_apply_inverse(next_root_quat, world_down)

    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat(
      [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
      dim=-1,
    )
    return next_aux, next_rep

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    z, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    root_pos = torch.cat([root_pos[..., :2], z], dim=-1)
    v_global = quat_apply(root_quat, v_b)
    w_global = quat_apply(root_quat, w_b)
    parts = [root_pos, root_quat, qj, v_global, w_global, vj]
    return torch.cat(parts, dim=-1)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    _, _, _, _, joint_pos, joint_vel = decompose_rep_state(rep_state)
    return {
      **_root_loss_blocks(aux_state),
      "joint_pos": joint_pos,
      "joint_vel": joint_vel,
    }

  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    pos, quat, lin_vel, ang_vel = self.fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )
    return pos, matrix_from_quat(quat), lin_vel, ang_vel

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    _, _, _, _, qj, vj = decompose_rep_state(rep_state)
    return torch.cat([qj, vj], dim=-1)

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    del aux_state
    _, g_b, _, w_b, _, _ = decompose_rep_state(rep_state)
    qj, vj = joint_state.chunk(2, dim=-1)
    joint_pos = qj - self._default_joint_pos
    if getattr(self, "_vibe_base", False) and self.actor_obs_mode == "proprio":
      bias = sim_ctx[..., self._vibe_bias_columns] * self._vibe_bias_scale + self._vibe_bias_mean
      joint_pos = joint_pos + bias
    return torch.cat([g_b, w_b, joint_pos, vj], dim=-1)


class MaxCoordRepresentation(StateRepresentation):

  LOSS_WEIGHT_CONFIG = {
    **StateRepresentation.LOSS_WEIGHT_CONFIG,
    "body_pos": "nominal_error_body_pos",
    "body_rot": "nominal_error_body_rot",
    "body_vel": "nominal_error_body_vel",
    "body_avel": "nominal_error_body_avel",
  }

  def __init__(self, num_bodies: int, default_joint_pos: torch.Tensor):
    super().__init__()
    self.num_bodies = num_bodies
    self.full_state_dim = maxcoord_full_state_dim(num_bodies)
    self.rep_state_dim = maxcoord_rep_state_dim(num_bodies)
    self.prediction_dim = maxcoord_prediction_dim(num_bodies)
    self.num_joints = default_joint_pos.shape[0]
    self.register_buffer("_default_joint_pos", default_joint_pos, persistent=False)
    self.register_buffer("_gravity_w", torch.tensor([0.0, 0.0, -1.0]), persistent=False)
    self.analytic_ik: AnalyticIK
    self._encoder_bias: tuple[slice, SimContext] | None = None

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    super().bind(env, sim_context)
    robot = env.scene["robot"]
    motion = env.command_manager.get_term("motion")
    self.analytic_ik = AnalyticIK(
      env.sim.mj_model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      motion.body_indexes,
      self._default_joint_pos.device,
      self._default_joint_pos.dtype,
    )
    columns = sim_context.find("encoder_bias")
    self._encoder_bias = None if columns is None else (columns, sim_context)

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    flat = full_state.reshape(-1, self.full_state_dim)
    rep = compute_maxcoord_rep_state(flat, self.num_bodies)
    return rep.reshape(*full_state.shape[:-1], -1)

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    B = self.num_bodies
    return torch.cat([full_state[..., :3], full_state[..., B * 3 : B * 3 + 4]], dim=-1)

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B = self.num_bodies
    c = self.substep_coeff
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]

    local_pos, local_rot_6d, local_vel, local_avel, _, _ = decompose_maxcoord_rep_state(
      curr_rep_state, B
    )

    dv_local = prediction[..., : B * 3].unflatten(-1, (B, 3))
    dw_local = prediction[..., B * 3 : B * 6].unflatten(-1, (B, 3))

    next_vel = local_vel + dv_local
    next_avel = local_avel + dw_local
    pose_vel = local_vel + c * dv_local
    pose_avel = local_avel + c * dw_local

    root_pos_local = local_pos[..., 0:1, :]
    rel_vel = pose_vel - pose_vel[..., 0:1, :]
    next_pos = (local_pos - root_pos_local) + rel_vel * dt
    k_body, cos_body, sin_body = rodrigues_precompute(pose_avel * dt)
    cols = local_rot_6d.unflatten(-1, (3, 2))
    c1_mid = rodrigues_apply(cols[..., 0], k_body, cos_body, sin_body)
    c2_mid = rodrigues_apply(cols[..., 1], k_body, cos_body, sin_body)

    next_root_pos = root_pos + quat_apply(
      root_quat,
      root_pos_local.squeeze(-2) + pose_vel[..., 0, :] * dt,
    )
    next_root_quat = quat_integrate(
      root_quat, quat_apply(root_quat, pose_avel[..., 0, :]), dt
    )

    frame_omega = -pose_avel[..., 0:1, :] * dt
    k_f, cos_f, sin_f = rodrigues_precompute(frame_omega)

    next_local_pos = rodrigues_apply(next_pos, k_f, cos_f, sin_f)
    next_local_vel = rodrigues_apply(next_vel, k_f, cos_f, sin_f)
    next_local_avel = rodrigues_apply(next_avel, k_f, cos_f, sin_f)
    next_local_rot_6d = torch.stack(
      [
        rodrigues_apply(c1_mid, k_f, cos_f, sin_f),
        rodrigues_apply(c2_mid, k_f, cos_f, sin_f),
      ],
      dim=-1,
    ).flatten(-2, -1)

    world_down = torch.zeros_like(next_root_pos)
    world_down[..., 2] = -1.0
    next_up_dir = quat_apply_inverse(next_root_quat, world_down)

    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat(
      [
        next_local_pos.flatten(-2, -1),
        next_local_rot_6d.flatten(-2, -1),
        next_local_vel.flatten(-2, -1),
        next_local_avel.flatten(-2, -1),
        next_root_pos[..., 2:3],
        next_up_dir,
      ],
      dim=-1,
    )
    return next_aux, next_rep

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    return reconstruct_full_from_aux_and_rep(aux_state, rep_state, self.num_bodies)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    pos, rot_6d, vel, avel, _, _ = decompose_maxcoord_rep_state(
      rep_state, self.num_bodies
    )
    return {
      **_root_loss_blocks(aux_state),
      "body_pos": pos[..., 1:, :].flatten(-2, -1),
      "body_rot": rot_6d[..., 1:, :].flatten(-2, -1),
      "body_vel": vel[..., 1:, :].flatten(-2, -1),
      "body_avel": avel[..., 1:, :].flatten(-2, -1),
    }

  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return world_frame_bodies(aux_state, rep_state, self.num_bodies)

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    _, rot6d, _, avel, _, _ = decompose_maxcoord_rep_state(rep_state, self.num_bodies)
    return torch.cat(self.analytic_ik(rot6d_to_matrix(rot6d), avel), dim=-1)

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    root_quat = aux_state[..., 3:7]
    g_w = self._gravity_w.expand(*aux_state.shape[:-1], 3)
    projected_gravity = quat_apply_inverse(root_quat, g_w)
    _, _, _, avel, _, _ = decompose_maxcoord_rep_state(rep_state, self.num_bodies)
    joint_pos, joint_vel = joint_state.chunk(2, dim=-1)
    joint_pos_rel = joint_pos - self._default_joint_pos
    if self._encoder_bias is not None:
      columns, sim_context = self._encoder_bias
      joint_pos_rel = joint_pos_rel + sim_context.denormalize(sim_ctx, columns)
    return torch.cat([projected_gravity, avel[..., 0, :], joint_pos_rel, joint_vel], -1)
