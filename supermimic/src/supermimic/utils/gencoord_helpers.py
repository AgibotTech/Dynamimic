import torch
from mjlab.utils.lab_api.math import quat_apply_inverse


def infer_num_joints_from_state_dim(state_dim: int) -> int:
  if state_dim < 13 or (state_dim - 13) % 2 != 0:
    raise ValueError(
      f"Invalid full-state dim {state_dim}: expected 13 + 2 * num_joints"
    )
  return (state_dim - 13) // 2


def rep_state_dim_from_num_joints(num_joints: int) -> int:
  return 10 + 2 * num_joints


def rep_state_dim_from_state_dim(state_dim: int) -> int:
  return rep_state_dim_from_num_joints(infer_num_joints_from_state_dim(state_dim))


def full_state_offsets(num_joints: int) -> tuple[int, int, int, int]:
  idx_qj = 7
  idx_lin = idx_qj + num_joints
  idx_ang = idx_lin + 3
  idx_vj = idx_ang + 3
  return idx_qj, idx_lin, idx_ang, idx_vj


def rep_state_offsets(num_joints: int) -> tuple[int, int]:
  idx_qj = 10
  idx_vj = idx_qj + num_joints
  return idx_qj, idx_vj


def decompose_state(
  full_state: torch.Tensor,
) -> tuple[
  torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
  num_joints = infer_num_joints_from_state_dim(full_state.shape[-1])

  idx_qj, idx_lin, idx_ang, idx_vj = full_state_offsets(num_joints)

  root_pos = full_state[..., 0:3]
  root_quat = full_state[..., 3:7]
  qj = full_state[..., idx_qj:idx_lin]
  root_lin_vel = full_state[..., idx_lin:idx_ang]
  root_ang_vel = full_state[..., idx_ang:idx_vj]
  vj = full_state[..., idx_vj : idx_vj + num_joints]
  return root_pos, root_quat, qj, root_lin_vel, root_ang_vel, vj


def decompose_rep_state(
  rep_state: torch.Tensor,
) -> tuple[
  torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
  if rep_state.shape[-1] < 10 or (rep_state.shape[-1] - 10) % 2 != 0:
    raise ValueError(
      f"Invalid rep-state dim {rep_state.shape[-1]}: expected 10 + 2 * num_joints"
    )
  num_joints = (rep_state.shape[-1] - 10) // 2

  idx_qj, idx_vj = rep_state_offsets(num_joints)

  z = rep_state[..., 0:1]
  g_b = rep_state[..., 1:4]
  v_b = rep_state[..., 4:7]
  w_b = rep_state[..., 7:10]
  qj = rep_state[..., idx_qj:idx_vj]
  vj = rep_state[..., idx_vj : idx_vj + num_joints]
  return z, g_b, v_b, w_b, qj, vj


def compute_gencoord_state(full_state: torch.Tensor) -> torch.Tensor:
  (
    root_pos,
    root_quat,
    qj,
    root_lin_vel,
    root_ang_vel,
    vj,
  ) = decompose_state(full_state)

  z = root_pos[..., 2:3]
  world_down = torch.zeros_like(root_lin_vel)
  world_down[..., 2] = -1.0
  g_b = quat_apply_inverse(root_quat, world_down)
  v_b = quat_apply_inverse(root_quat, root_lin_vel)
  w_b = quat_apply_inverse(root_quat, root_ang_vel)

  return torch.cat([z, g_b, v_b, w_b, qj, vj], dim=-1)
