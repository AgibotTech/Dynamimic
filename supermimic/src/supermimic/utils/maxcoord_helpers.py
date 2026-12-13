from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

from supermimic.utils.helpers import (
  matrix_to_quat,
  quat_to_rot6d,
  rot6d_to_matrix,
  small_matmul,
)


def maxcoord_full_state_dim(num_bodies: int) -> int:
  return num_bodies * 13


def maxcoord_rep_state_dim(num_bodies: int) -> int:
  return num_bodies * 15 + 4


def maxcoord_prediction_dim(num_bodies: int) -> int:
  return num_bodies * 6


def _reshape_bodies(flat: torch.Tensor, num_bodies: int, feat: int) -> torch.Tensor:
  return flat.unflatten(-1, (num_bodies, feat))


def decompose_maxcoord_state(
  full_state: torch.Tensor, num_bodies: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  B = num_bodies
  body_pos = _reshape_bodies(full_state[..., : B * 3], B, 3)
  body_quat = _reshape_bodies(full_state[..., B * 3 : B * 7], B, 4)
  body_lin_vel = _reshape_bodies(full_state[..., B * 7 : B * 10], B, 3)
  body_ang_vel = _reshape_bodies(full_state[..., B * 10 : B * 13], B, 3)
  return body_pos, body_quat, body_lin_vel, body_ang_vel


def build_maxcoord_full_state(
  body_pos: torch.Tensor,
  body_quat: torch.Tensor,
  body_lin_vel: torch.Tensor,
  body_ang_vel: torch.Tensor,
) -> torch.Tensor:
  return torch.cat(
    [
      body_pos.flatten(-2, -1),
      body_quat.flatten(-2, -1),
      body_lin_vel.flatten(-2, -1),
      body_ang_vel.flatten(-2, -1),
    ],
    dim=-1,
  )


def compute_maxcoord_rep_state(
  full_state: torch.Tensor, num_bodies: int
) -> torch.Tensor:
  body_pos, body_quat, body_lin_vel, body_ang_vel = decompose_maxcoord_state(
    full_state, num_bodies
  )

  root_pos = body_pos[..., 0:1, :]
  root_quat = body_quat[..., 0:1, :]
  root_quat_inv = quat_inv(root_quat.reshape(-1, 4)).reshape(root_quat.shape)

  rel_pos_w = body_pos - root_pos
  local_pos = quat_apply_inverse(
    root_quat.expand_as(body_quat),
    rel_pos_w,
  )

  rel_quat = quat_mul(
    root_quat_inv.expand_as(body_quat),
    body_quat,
  )
  local_rot_6d = quat_to_rot6d(rel_quat)

  local_vel = quat_apply_inverse(
    root_quat.expand_as(body_quat),
    body_lin_vel,
  )
  local_avel = quat_apply_inverse(
    root_quat.expand_as(body_quat),
    body_ang_vel,
  )

  root_height = body_pos[..., 0, 2:3]

  world_down = torch.zeros_like(root_pos[..., 0, :])
  world_down[..., 2] = -1.0
  up_dir = quat_apply_inverse(root_quat[..., 0, :], world_down)

  return torch.cat(
    [
      local_pos.flatten(-2, -1),
      local_rot_6d.flatten(-2, -1),
      local_vel.flatten(-2, -1),
      local_avel.flatten(-2, -1),
      root_height,
      up_dir,
    ],
    dim=-1,
  )


def decompose_maxcoord_rep_state(
  rep_state: torch.Tensor, num_bodies: int
) -> tuple[
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
  torch.Tensor,
]:
  B = num_bodies
  off = 0
  local_pos = _reshape_bodies(rep_state[..., off : off + B * 3], B, 3)
  off += B * 3
  local_rot_6d = _reshape_bodies(rep_state[..., off : off + B * 6], B, 6)
  off += B * 6
  local_vel = _reshape_bodies(rep_state[..., off : off + B * 3], B, 3)
  off += B * 3
  local_avel = _reshape_bodies(rep_state[..., off : off + B * 3], B, 3)
  off += B * 3
  root_height = rep_state[..., off : off + 1]
  off += 1
  up_dir = rep_state[..., off : off + 3]
  return local_pos, local_rot_6d, local_vel, local_avel, root_height, up_dir


def world_frame_bodies(
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
  num_bodies: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  local_pos, local_rot_6d, local_vel, local_avel, _, _ = decompose_maxcoord_rep_state(
    rep_state, num_bodies
  )
  root_pos = aux_state[..., :3]
  root_mat = matrix_from_quat(aux_state[..., 3:7]).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(root_mat, vec.unsqueeze(-1))[..., 0]

  body_pos = root_pos.unsqueeze(-2) + rotate(local_pos)
  body_rot_mat = small_matmul(root_mat, rot6d_to_matrix(local_rot_6d))
  body_lin_vel = rotate(local_vel)
  body_ang_vel = rotate(local_avel)
  return body_pos, body_rot_mat, body_lin_vel, body_ang_vel


def reconstruct_full_from_aux_and_rep(
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
  num_bodies: int,
) -> torch.Tensor:
  body_pos, body_rot_mat, body_lin_vel, body_ang_vel = world_frame_bodies(
    aux_state, rep_state, num_bodies
  )
  body_quat = matrix_to_quat(body_rot_mat)
  return build_maxcoord_full_state(body_pos, body_quat, body_lin_vel, body_ang_vel)
