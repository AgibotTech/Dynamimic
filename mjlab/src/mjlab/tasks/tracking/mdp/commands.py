from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_from_matrix,
  quat_inv,
  quat_mul,
  sample_uniform,
  yaw_quat,
)
from mjlab.viewer.debug_visualizer import DebugVisualizer
from mjlab.utils.forward_kinematics import ForwardKinematics

if TYPE_CHECKING:
  from collections.abc import Callable
  from typing import Any

  import viser

  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_DESIRED_FRAME_COLORS = ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5), (0.5, 0.5, 1.0))


class MotionLoader:
  def __init__(
    self,
    motion_file: str,
    body_indexes: torch.Tensor,
    device: str = "cpu",
    *,
    joint_names: tuple[str, ...] | None = None,
    cache_joint_names: tuple[str, ...] | None = None,
    body_names: tuple[str, ...] | None = None,
    expected_manifest_sha256: str | None = None,
  ) -> None:
    self.fk = None
    self.frame_bin = None
    self.frame_clip_ends = None
    self.bin_starts = None
    self.bin_ends = None
    self.body_indexes = body_indexes
    self.source_path = str(Path(motion_file).resolve())
    if Path(motion_file).suffix == ".json":
      self._load_root_cache(
        Path(motion_file), device, joint_names, cache_joint_names, body_names,
        expected_manifest_sha256,
      )
      return
    data = np.load(motion_file, allow_pickle=False)
    self.fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    self.joint_names = tuple(str(x) for x in data["joint_names"]) if "joint_names" in data else None
    self.body_names = tuple(str(x) for x in data["body_names"]) if "body_names" in data else None
    self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
    self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
    self._body_pos_w = torch.tensor(
      data["body_pos_w"], dtype=torch.float32, device=device
    )
    self._body_quat_w = torch.tensor(
      data["body_quat_w"], dtype=torch.float32, device=device
    )
    self._body_lin_vel_w = torch.tensor(
      data["body_lin_vel_w"], dtype=torch.float32, device=device
    )
    self._body_ang_vel_w = torch.tensor(
      data["body_ang_vel_w"], dtype=torch.float32, device=device
    )
    self._body_indexes = body_indexes
    self.body_pos_w = self._body_pos_w[:, self._body_indexes]
    self.body_quat_w = self._body_quat_w[:, self._body_indexes]
    self.body_lin_vel_w = self._body_lin_vel_w[:, self._body_indexes]
    self.body_ang_vel_w = self._body_ang_vel_w[:, self._body_indexes]
    self.time_step_total = self.joint_pos.shape[0]
    self.motion_ends = torch.tensor([self.time_step_total], dtype=torch.long, device=device)
    self.motion_starts = torch.zeros(1, dtype=torch.long, device=device)
    self.root_pos_w = self._body_pos_w[:, 0]
    self.root_quat_w = self._body_quat_w[:, 0]
    self.root_lin_vel_w = self._body_lin_vel_w[:, 0]
    self.root_ang_vel_w = self._body_ang_vel_w[:, 0]

  def _load_root_cache(
    self, path, device, joint_names, cache_joint_names, body_names,
    expected_manifest_sha256,
  ) -> None:
    raw = path.read_bytes()
    self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
    if expected_manifest_sha256 and self.manifest_sha256 != expected_manifest_sha256:
      raise ValueError("A3 motion-cache manifest differs from the selected dataset")
    meta = json.loads(raw)
    if meta.get("complete") is not True:
      raise ValueError("A3 motion-cache manifest is incomplete")
    source_names = meta.get("joint_names", cache_joint_names)
    if source_names is None or joint_names is None or body_names is None:
      raise ValueError("A3 cache loading requires certified source and robot names")
    source_names, joint_names = tuple(source_names), tuple(joint_names)
    if len(set(source_names)) != len(source_names) or set(source_names) != set(joint_names):
      raise ValueError("A3 cache and actual robot joint names differ")
    self.joint_names = joint_names
    self.body_names = tuple(body_names)
    self.source_joint_names = source_names
    permutation = [source_names.index(name) for name in joint_names]
    self.source_joint_permutation = tuple(permutation)
    self.fps = 1.0 / float(meta["control_dt"])
    arrays = {
      name: np.load(path.parent / filename, mmap_mode="r", allow_pickle=False)
      for name, filename in meta["arrays"].items()
    }
    lengths = meta.get("clip_lens", meta.get("clip_len"))
    if lengths is None:
      lengths = arrays.get("clip_lens", arrays.get("clip_len"))
    if lengths is None:
      lengths = [source["frames"] for source in meta["sources"]]
    lengths = np.asarray(lengths, dtype=np.int64)
    self.names = tuple(str(name) for name in meta["names"])
    if len(lengths) != len(self.names) or np.any(lengths < 2):
      raise ValueError("A3 motion-cache clip inventory is invalid")
    self.time_step_total = int(lengths.sum())
    self.source_array_paths = {
      name: str((path.parent / filename).resolve())
      for name, filename in meta["arrays"].items()
    }

    def transfer(name, suffix, *, reorder=False):
      source = arrays[name]
      if source.shape != (self.time_step_total,) + suffix or source.dtype != np.float32:
        raise ValueError(f"Invalid original A3 cache array: {name}: {source.shape}/{source.dtype}")
      result = torch.empty(source.shape, dtype=torch.float32, device=device)
      for start in range(0, self.time_step_total, 65536):
        stop = min(start + 65536, self.time_step_total)
        part = source[start:stop]
        if reorder:
          part = part[:, permutation]
        result[start:stop] = torch.as_tensor(np.array(part, copy=True), device=device)
      return result

    joints = len(joint_names)
    self.root_pos_w = transfer("root_p", (3,))
    root_R = transfer("root_R", (3, 3))
    self.root_quat_w = quat_from_matrix(root_R)
    self.root_lin_vel_w = transfer("root_v", (3,))
    self.root_ang_vel_w = transfer("root_w", (3,))
    self.joint_pos = transfer("q", (joints,), reorder=True)
    self.joint_vel = transfer("qd", (joints,), reorder=True)
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    ends = starts + lengths
    self.motion_starts = torch.tensor(starts, dtype=torch.long, device=device)
    self.motion_ends = torch.tensor(ends, dtype=torch.long, device=device)
    self.frame_clip_ends = torch.tensor(
      np.repeat(ends, lengths), dtype=torch.long, device=device
    )
    frame_bin = np.empty(self.time_step_total, dtype=np.int64)
    bin_starts, bin_ends = [], []
    bin_frames = int(meta.get("bin_frames", round(self.fps)))
    for start, end in zip(starts, ends, strict=True):
      for first in range(int(start), int(end) - 1, bin_frames):
        last = min(first + bin_frames, int(end) - 1)
        frame_bin[first:last] = len(bin_starts)
        bin_starts.append(first)
        bin_ends.append(last)
      frame_bin[int(end) - 1] = len(bin_starts) - 1
    self.frame_bin = torch.tensor(frame_bin, dtype=torch.long, device=device)
    self.bin_starts = torch.tensor(bin_starts, dtype=torch.long, device=device)
    self.bin_ends = torch.tensor(bin_ends, dtype=torch.long, device=device)

  def clip_end_for_frames(self, frames):
    if self.frame_clip_ends is not None:
      return self.frame_clip_ends[frames]
    return torch.full_like(frames, self.time_step_total)

  def body_state(self, frames):
    if self.frame_clip_ends is not None:
      if self.fk is None:
        raise RuntimeError("A3 cache FK must be bound to the actual compiled robot")
      return self.fk(
        self.root_pos_w[frames], self.root_quat_w[frames], self.joint_pos[frames],
        self.root_lin_vel_w[frames], self.root_ang_vel_w[frames], self.joint_vel[frames],
      )
    return (self.body_pos_w[frames], self.body_quat_w[frames],
            self.body_lin_vel_w[frames], self.body_ang_vel_w[frames])


class MotionCommand(CommandTerm):
  cfg: MotionCommandCfg
  _env: ManagerBasedRlEnv

  def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    self.robot: Entity = env.scene[cfg.entity_name]
    self.robot_anchor_body_index = self.robot.body_names.index(
      self.cfg.anchor_body_name
    )
    self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
    self.body_indexes = torch.tensor(
      self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
      dtype=torch.long,
      device=self.device,
    )

    self.motion = MotionLoader(
      self.cfg.motion_file, self.body_indexes, device=self.device,
      joint_names=tuple(self.robot.joint_names),
      cache_joint_names=self.cfg.motion_joint_names,
      body_names=tuple(self.robot.body_names),
      expected_manifest_sha256=self.cfg.motion_cache_manifest_sha256,
    )
    if not math.isclose(self.motion.fps, 1.0 / env.step_dt, rel_tol=1e-5):
      raise ValueError("Reference rate must match the real environment control rate")
    if self.motion.joint_names is None or self.motion.joint_names != tuple(self.robot.joint_names):
      raise ValueError("Reference must certify the exact robot joint order")
    if self.motion.body_names is None or self.motion.body_names != tuple(self.robot.body_names):
      raise ValueError("Reference must certify the exact robot body order")
    self.motion.fk = ForwardKinematics.from_env(env, self.robot, self.body_indexes)
    self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._reference_body_cache = None
    self._reference_body_cache_version = -1
    self.body_pos_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 3, device=self.device
    )
    self.body_quat_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 4, device=self.device
    )
    self.body_quat_relative_w[:, :, 0] = 1.0

    self.bin_count = (
      self.motion.bin_starts.numel() if self.motion.bin_starts is not None
      else int(self.motion.time_step_total // (1 / env.step_dt)) + 1
    )
    self._sampling_distribution = torch.full((self.bin_count,), 1.0 / self.bin_count, device=self.device)
    self.bin_failed_count = torch.zeros(
      self.bin_count, dtype=torch.float, device=self.device
    )
    self._current_bin_failed = torch.zeros(
      self.bin_count, dtype=torch.float, device=self.device
    )
    self.kernel = torch.tensor(
      [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)],
      device=self.device,
    )
    self.kernel = self.kernel / self.kernel.sum()

    self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_lin_vel"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["error_anchor_ang_vel"] = torch.zeros(
      self.num_envs, device=self.device
    )
    self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

    self._ghost_model = None
    self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

  @property
  def command(self) -> torch.Tensor:
    return torch.cat([self.joint_pos, self.joint_vel], dim=1)

  @property
  def joint_pos(self) -> torch.Tensor:
    return self.motion.joint_pos[self.time_steps]

  @property
  def joint_vel(self) -> torch.Tensor:
    return self.motion.joint_vel[self.time_steps]

  def _reference_body_state(self):
    version = self.time_steps._version
    if self._reference_body_cache_version != version:
      self._reference_body_cache = self.motion.body_state(self.time_steps)
      self._reference_body_cache_version = version
    return self._reference_body_cache

  @property
  def body_pos_w(self) -> torch.Tensor:
    return (
      self._reference_body_state()[0] + self._env.scene.env_origins[:, None, :]
    )

  @property
  def body_quat_w(self) -> torch.Tensor:
    return self._reference_body_state()[1]

  @property
  def body_lin_vel_w(self) -> torch.Tensor:
    return self._reference_body_state()[2]

  @property
  def body_ang_vel_w(self) -> torch.Tensor:
    return self._reference_body_state()[3]

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    return (
      self._reference_body_state()[0][:, self.motion_anchor_body_index]
      + self._env.scene.env_origins
    )

  @property
  def anchor_quat_w(self) -> torch.Tensor:
    return self._reference_body_state()[1][:, self.motion_anchor_body_index]

  @property
  def anchor_lin_vel_w(self) -> torch.Tensor:
    return self._reference_body_state()[2][:, self.motion_anchor_body_index]

  @property
  def anchor_ang_vel_w(self) -> torch.Tensor:
    return self._reference_body_state()[3][:, self.motion_anchor_body_index]

  @property
  def robot_joint_pos(self) -> torch.Tensor:
    return self.robot.data.joint_pos

  @property
  def robot_joint_vel(self) -> torch.Tensor:
    return self.robot.data.joint_vel

  @property
  def robot_body_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.body_indexes]

  @property
  def robot_body_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.body_indexes]

  @property
  def robot_body_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

  @property
  def robot_body_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

  @property
  def robot_anchor_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_body_index]

  def _update_metrics(self):
    self.metrics["error_anchor_pos"] = torch.norm(
      self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1
    )
    self.metrics["error_anchor_rot"] = quat_error_magnitude(
      self.anchor_quat_w, self.robot_anchor_quat_w
    )
    self.metrics["error_anchor_lin_vel"] = torch.norm(
      self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1
    )
    self.metrics["error_anchor_ang_vel"] = torch.norm(
      self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1
    )

    self.metrics["error_body_pos"] = torch.norm(
      self.body_pos_relative_w - self.robot_body_pos_w, dim=-1
    ).mean(dim=-1)
    self.metrics["error_body_rot"] = quat_error_magnitude(
      self.body_quat_relative_w, self.robot_body_quat_w
    ).mean(dim=-1)

    self.metrics["error_body_lin_vel"] = torch.norm(
      self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1
    ).mean(dim=-1)
    self.metrics["error_body_ang_vel"] = torch.norm(
      self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1
    ).mean(dim=-1)

    self.metrics["error_joint_pos"] = torch.norm(
      self.joint_pos - self.robot_joint_pos, dim=-1
    )
    self.metrics["error_joint_vel"] = torch.norm(
      self.joint_vel - self.robot_joint_vel, dim=-1
    )

  def _adaptive_sampling(self, env_ids: torch.Tensor):
    episode_failed = self._env.termination_manager.terminated[env_ids]
    if torch.any(episode_failed):
      current_bin_index = (
        self.motion.frame_bin[self.time_steps]
        if self.motion.frame_bin is not None else torch.clamp(
          (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1),
          0, self.bin_count - 1,
        )
      )
      fail_bins = current_bin_index[env_ids][episode_failed]
      self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

    sampling_probabilities = (
      self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
    )
    sampling_probabilities = torch.nn.functional.pad(
      sampling_probabilities.unsqueeze(0).unsqueeze(0),
      (0, self.cfg.adaptive_kernel_size - 1),
      mode="replicate",
    )
    sampling_probabilities = torch.nn.functional.conv1d(
      sampling_probabilities, self.kernel.view(1, 1, -1)
    ).view(-1)

    sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

    sampled_bins = torch.multinomial(
      sampling_probabilities, len(env_ids), replacement=True
    )
    if self.motion.bin_starts is not None:
      self.time_steps[env_ids] = self._sample_bin_frames(sampled_bins)
    else:
      self.time_steps[env_ids] = (
        (sampled_bins + sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device))
        / self.bin_count * (self.motion.time_step_total - 1)
      ).long()

    H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
    H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else 1.0
    pmax, imax = sampling_probabilities.max(dim=0)
    self.metrics["sampling_entropy"][:] = H_norm
    self.metrics["sampling_top1_prob"][:] = pmax
    self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

  def _uniform_sampling(self, env_ids: torch.Tensor):
    if self.motion.bin_starts is not None:
      counts = (self.motion.bin_ends - self.motion.bin_starts).float()
      bins = torch.multinomial(counts, len(env_ids), replacement=True)
      self.time_steps[env_ids] = self._sample_bin_frames(bins)
    else:
      self.time_steps[env_ids] = torch.randint(
        0, self.motion.time_step_total, (len(env_ids),), device=self.device
      )
    self.metrics["sampling_entropy"][:] = 1.0
    self.metrics["sampling_top1_prob"][:] = 1.0 / self.bin_count
    self.metrics["sampling_top1_bin"][:] = 0.5

  def _write_reference_state_to_sim(
    self,
    env_ids: torch.Tensor,
    root_pos: torch.Tensor,
    root_ori: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> None:
    soft_limits = self.robot.data.soft_joint_pos_limits[env_ids]
    joint_pos = torch.clip(joint_pos, soft_limits[:, :, 0], soft_limits[:, :, 1])
    self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
    self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    self.robot.reset(env_ids=env_ids)

  def set_sampling_distribution(self, weights: torch.Tensor) -> None:
    if weights.shape != self._sampling_distribution.shape:
      raise ValueError("External sampling weights must have one entry per motion bin")
    self._sampling_distribution.copy_(weights / weights.sum())

  def _external_sampling(self, env_ids: torch.Tensor) -> None:
    bins = torch.multinomial(self._sampling_distribution, len(env_ids), replacement=True)
    if self.motion.bin_starts is not None:
      self.time_steps[env_ids] = self._sample_bin_frames(bins)
      return
    self.time_steps[env_ids] = (
      (bins + torch.rand(len(env_ids), device=self.device))
      / self.bin_count * (self.motion.time_step_total - 1)
    ).long()

  def _sample_bin_frames(self, bins: torch.Tensor) -> torch.Tensor:
    first, last = self.motion.bin_starts[bins], self.motion.bin_ends[bins]
    return first + (torch.rand(bins.shape, device=self.device) * (last - first)).long()

  def _resample_command(self, env_ids: torch.Tensor):
    if self.cfg.sampling_mode == "external":
      self._external_sampling(env_ids)
    elif self.cfg.sampling_mode == "start":
      self.time_steps[env_ids] = 0
    elif self.cfg.sampling_mode == "uniform":
      self._uniform_sampling(env_ids)
    else:
      assert self.cfg.sampling_mode == "adaptive"
      self._adaptive_sampling(env_ids)

    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

    range_list = [
      self.cfg.pose_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_pos += rand_samples[:, 0:3]
    orientations_delta = quat_from_euler_xyz(
      rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    root_ori = quat_mul(orientations_delta, root_ori)
    range_list = [
      self.cfg.velocity_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_lin_vel += rand_samples[:, :3]
    root_ang_vel += rand_samples[:, 3:]

    joint_pos = self.joint_pos[env_ids].clone()
    joint_vel = self.joint_vel[env_ids]

    joint_pos += sample_uniform(
      lower=self.cfg.joint_position_range[0],
      upper=self.cfg.joint_position_range[1],
      size=joint_pos.shape,
      device=joint_pos.device,  # type: ignore
    )

    self._write_reference_state_to_sim(
      env_ids,
      root_pos,
      root_ori,
      root_lin_vel,
      root_ang_vel,
      joint_pos,
      joint_vel,
    )

  def update_relative_body_poses(self) -> None:
    anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )
    robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(
      1, len(self.cfg.body_names), 1
    )

    delta_pos_w = robot_anchor_pos_w_repeat
    delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
    delta_ori_w = yaw_quat(
      quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat))
    )

    self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
    self.body_pos_relative_w = delta_pos_w + quat_apply(
      delta_ori_w, self.body_pos_w - anchor_pos_w_repeat
    )

  def _update_command(self):
    last_valid = self.motion.clip_end_for_frames(self.time_steps) - 1
    self.time_steps += 1
    if self.cfg.sampling_mode == "external":
      self.time_steps.copy_(torch.minimum(self.time_steps, last_valid))
    env_ids = torch.where(self.time_steps > last_valid)[0]
    if env_ids.numel() > 0:
      self._resample_command(env_ids)
      self._env.sim.forward()

    self.update_relative_body_poses()

    if self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    if self.cfg.viz.mode == "ghost":
      if self._ghost_model is None:
        self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
        for gi in range(self._ghost_model.ngeom):
          if (
            self._ghost_model.geom_contype[gi] != 0
            or self._ghost_model.geom_conaffinity[gi] != 0
          ):
            self._ghost_model.geom_rgba[gi, 3] = 0
          else:
            self._ghost_model.geom_rgba[gi] = self._ghost_color

      entity: Entity = self._env.scene[self.cfg.entity_name]
      indexing = entity.indexing
      free_joint_q_adr = indexing.free_joint_q_adr.cpu().numpy()
      joint_q_adr = indexing.joint_q_adr.cpu().numpy()

      for batch in env_indices:
        qpos = np.zeros(self._env.sim.mj_model.nq)
        qpos[free_joint_q_adr[0:3]] = self.body_pos_w[batch, 0].cpu().numpy()
        qpos[free_joint_q_adr[3:7]] = self.body_quat_w[batch, 0].cpu().numpy()
        qpos[joint_q_adr] = self.joint_pos[batch].cpu().numpy()

        visualizer.add_ghost_mesh(
          qpos,
          model=self._ghost_model,
          label=f"ghost_{batch}",
        )

    elif self.cfg.viz.mode == "frames":
      for batch in env_indices:
        desired_body_pos = self.body_pos_w[batch].cpu().numpy()
        desired_body_quat = self.body_quat_w[batch]
        desired_body_rotm = matrix_from_quat(desired_body_quat).cpu().numpy()

        current_body_pos = self.robot_body_pos_w[batch].cpu().numpy()
        current_body_quat = self.robot_body_quat_w[batch]
        current_body_rotm = matrix_from_quat(current_body_quat).cpu().numpy()

        for i, body_name in enumerate(self.cfg.body_names):
          visualizer.add_frame(
            position=desired_body_pos[i],
            rotation_matrix=desired_body_rotm[i],
            scale=0.08,
            label=f"desired_{body_name}_{batch}",
            axis_colors=_DESIRED_FRAME_COLORS,
          )
          visualizer.add_frame(
            position=current_body_pos[i],
            rotation_matrix=current_body_rotm[i],
            scale=0.12,
            label=f"current_{body_name}_{batch}",
          )

        desired_anchor_pos = self.anchor_pos_w[batch].cpu().numpy()
        desired_anchor_quat = self.anchor_quat_w[batch]
        desired_rotation_matrix = matrix_from_quat(desired_anchor_quat).cpu().numpy()
        visualizer.add_frame(
          position=desired_anchor_pos,
          rotation_matrix=desired_rotation_matrix,
          scale=0.1,
          label=f"desired_anchor_{batch}",
          axis_colors=_DESIRED_FRAME_COLORS,
        )

        current_anchor_pos = self.robot_anchor_pos_w[batch].cpu().numpy()
        current_anchor_quat = self.robot_anchor_quat_w[batch]
        current_rotation_matrix = matrix_from_quat(current_anchor_quat).cpu().numpy()
        visualizer.add_frame(
          position=current_anchor_pos,
          rotation_matrix=current_rotation_matrix,
          scale=0.15,
          label=f"current_anchor_{batch}",
        )

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    max_frame = int(self.motion.time_step_total) - 1

    with server.gui.add_folder(name.capitalize()):
      scrubber = server.gui.add_slider(
        "Frame",
        min=0,
        max=max_frame,
        step=1,
        initial_value=0,
      )

      @scrubber.on_update
      def _(_) -> None:
        idx = get_env_idx()
        self.time_steps[idx] = int(scrubber.value)
        if on_change is not None:
          on_change()

      all_envs_cb = server.gui.add_checkbox("All envs", initial_value=True)
      start_btn = server.gui.add_button("Start Here")

      @start_btn.on_click
      def _(_) -> None:
        if request_action is not None:
          request_action(
            "CUSTOM",
            {"type": "gui_reset", "all_envs": all_envs_cb.value},
          )

    self._scrubber_handles = (scrubber, all_envs_cb, start_btn)
    self._set_scrubber_disabled(True)

  def _set_scrubber_disabled(self, disabled: bool) -> None:
    for handle in self._scrubber_handles:
      handle.disabled = disabled

  def on_viewer_pause(self, paused: bool) -> None:
    if hasattr(self, "_scrubber_handles"):
      self._set_scrubber_disabled(not paused)

  def apply_gui_reset(self, env_ids: torch.Tensor) -> bool:
    if not hasattr(self, "_scrubber_handles"):
      return False
    frame = int(self._scrubber_handles[0].value)
    self.reset_to_frame(env_ids, frame)
    self.update_relative_body_poses()
    return True

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    self.time_steps[env_ids] = frame
    self._write_reference_state_to_sim(
      env_ids,
      self.body_pos_w[env_ids, 0],
      self.body_quat_w[env_ids, 0],
      self.body_lin_vel_w[env_ids, 0],
      self.body_ang_vel_w[env_ids, 0],
      self.joint_pos[env_ids],
      self.joint_vel[env_ids],
    )


@dataclass(kw_only=True)
class MotionCommandCfg(CommandTermCfg):
  motion_file: str
  anchor_body_name: str
  body_names: tuple[str, ...]
  entity_name: str
  motion_joint_names: tuple[str, ...] | None = None
  motion_cache_manifest_sha256: str | None = None
  pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
  joint_position_range: tuple[float, float] = (-0.52, 0.52)
  adaptive_kernel_size: int = 1
  adaptive_lambda: float = 0.8
  adaptive_uniform_ratio: float = 0.1
  adaptive_alpha: float = 0.001
  sampling_mode: Literal["adaptive", "uniform", "start", "external"] = "adaptive"

  @dataclass
  class VizCfg:
    mode: Literal["ghost", "frames"] = "ghost"
    ghost_color: tuple[float, float, float, float] = (0.5, 0.7, 0.5, 0.5)

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> MotionCommand:
    return MotionCommand(self, env)
