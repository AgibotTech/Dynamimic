"""Differentiable link-frame FK adapter for the public mjlab G1 model.

This supplies the research-fork interface consumed by SuperMimic GenCoord.
Kinematic constants come from the real compiled scene model, not from a second
hand-written robot description. The supported tree is a single free base with
fixed and one-hinge child bodies, as in the public Unitree G1 asset.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  aw, ax, ay, az = a.unbind(-1)
  bw, bx, by, bz = b.unbind(-1)
  return torch.stack((aw*bw-ax*bx-ay*by-az*bz,
                      aw*bx+ax*bw+ay*bz-az*by,
                      aw*by-ax*bz+ay*bw+az*bx,
                      aw*bz+ax*by-ay*bx+az*bw), -1)


def _apply(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
  # Broadcasted quaternion application; no normalization or detached path.
  qv = q[..., 1:]
  uv = torch.linalg.cross(qv, x, dim=-1)
  return x + 2.0 * (q[..., :1] * uv + torch.linalg.cross(qv, uv, dim=-1))


class ForwardKinematics(nn.Module):
  def __init__(self, model, body_ids, joint_ids, tracked_body_ids, *, device="cpu"):
    super().__init__()
    body_ids = [int(i) for i in body_ids]
    joint_ids = [int(i) for i in joint_ids]
    tracked_body_ids = [int(i) for i in tracked_body_ids]
    # MuJoCo enum values are stable: FREE=0 and HINGE=3.
    free = [j for j in range(model.njnt)
            if int(model.jnt_type[j]) == 0 and int(model.jnt_bodyid[j]) in body_ids]
    if len(free) != 1:
      raise ValueError("G1 FK adapter needs exactly one free-base joint")
    root = int(model.jnt_bodyid[free[0]])
    if any(int(model.jnt_type[j]) != 3 for j in joint_ids):
      raise ValueError("G1 FK adapter supports hinge actuated joints only")
    joint_column = {joint: col for col, joint in enumerate(joint_ids)}
    self.num_joints = len(joint_ids)
    self.root_body_id = root
    self.body_ids = tuple(body_ids)
    local = {body: col for col, body in enumerate(body_ids)}
    if body_ids[0] != root:
      raise ValueError("G1 root must be the first entity body")
    self.parents = tuple(-1 if body == root else local[int(model.body_parentid[body])]
                         for body in body_ids)
    if any(parent >= child for child, parent in enumerate(self.parents)):
      raise ValueError("MuJoCo bodies must be ordered parent before child")
    columns, axes, anchors, reference = [], [], [], []
    for body in body_ids:
      adr, num = int(model.body_jntadr[body]), int(model.body_jntnum[body])
      if body == root:
        columns.append(-1); axes.append(np.zeros(3)); anchors.append(np.zeros(3)); reference.append(0.)
      elif num == 0:
        columns.append(-1); axes.append(np.zeros(3)); anchors.append(np.zeros(3)); reference.append(0.)
      elif num == 1 and adr in joint_column:
        columns.append(joint_column[adr]); axes.append(model.jnt_axis[adr].copy())
        anchors.append(model.jnt_pos[adr].copy()); reference.append(model.qpos0[model.jnt_qposadr[adr]])
      else:
        raise ValueError(f"Unsupported joints for FK body {body}")
    self.columns = tuple(columns)
    self.tracked_columns = tuple(local[body] for body in tracked_body_ids)
    for name, value in dict(body_pos=model.body_pos[body_ids].copy(),
                            body_quat=model.body_quat[body_ids].copy(),
                            axes=np.asarray(axes), anchors=np.asarray(anchors),
                            reference=np.asarray(reference)).items():
      self.register_buffer(name, torch.tensor(value, dtype=torch.float32, device=device), persistent=False)

  @classmethod
  def from_env(cls, env, robot, tracked_body_indexes):
    body_ids = robot.indexing.body_ids.detach().cpu().tolist()
    joint_ids = robot.indexing.joint_ids.detach().cpu().tolist()
    tracked_global = robot.indexing.body_ids[tracked_body_indexes].detach().cpu().tolist()
    return cls(env.sim.mj_model, body_ids, joint_ids, tracked_global, device=env.device)

  def forward(self, root_pos, root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel):
    if joint_pos.shape[-1] != self.num_joints or joint_vel.shape[-1] != self.num_joints:
      raise ValueError("G1 FK joint vector differs from the actual model order")
    positions = [root_pos]
    rotations = [root_quat]
    lin_velocities = [root_lin_vel]
    ang_velocities = [root_ang_vel]
    for body in range(1, len(self.body_ids)):
      parent = self.parents[body]
      pp, pr = positions[parent], rotations[parent]
      pv, pw = lin_velocities[parent], ang_velocities[parent]
      rest_offset = _apply(pr, self.body_pos[body].expand_as(pp))
      base_pos = pp + rest_offset
      base_rot = _mul(pr, self.body_quat[body].expand_as(pr))
      col = self.columns[body]
      if col < 0:
        positions.append(base_pos); rotations.append(base_rot)
        lin_velocities.append(pv + torch.linalg.cross(pw, rest_offset, dim=-1))
        ang_velocities.append(pw)
      else:
        anchor_offset = _apply(base_rot, self.anchors[body].expand_as(pp))
        anchor_pos = base_pos + anchor_offset
        anchor_vel = pv + torch.linalg.cross(pw, anchor_pos - pp, dim=-1)
        half = (joint_pos[..., col] - self.reference[body]) * 0.5
        hinge = torch.cat((torch.cos(half)[..., None],
                           self.axes[body] * torch.sin(half)[..., None]), -1)
        rot = _mul(base_rot, hinge)
        axis = _apply(base_rot, self.axes[body].expand_as(pp))
        ang_vel = pw + axis * joint_vel[..., col, None]
        origin_offset = _apply(rot, self.anchors[body].expand_as(pp))
        positions.append(anchor_pos - origin_offset); rotations.append(rot)
        lin_velocities.append(anchor_vel - torch.linalg.cross(ang_vel, origin_offset, dim=-1))
        ang_velocities.append(ang_vel)
    return tuple(torch.stack([items[i] for i in self.tracked_columns], dim=-2)
                 for items in (positions, rotations, lin_velocities, ang_velocities))
