from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  import torch

SUBSTEPS = 4
CONTACT_GROUP_DIM = 13
CONTACT_BODIES = (
  "left_ankle_roll_Link", "right_ankle_roll_Link",
  "left_wrist_yaw_Link", "right_wrist_yaw_Link",
  "left_wrist_roll_Link", "right_wrist_roll_Link",
  "left_knee_Link", "right_knee_Link", "left_elbow_Link", "right_elbow_Link",
  "left_hip_yaw_Link", "right_hip_yaw_Link",
  "left_hip_roll_Link", "right_hip_roll_Link", "torso_Link",
)
CONTACT_GROUPS = CONTACT_BODIES + ("robot",)
CONTACT_DIM = SUBSTEPS * len(CONTACT_GROUPS) * CONTACT_GROUP_DIM
CONTACT_FIELDS = ("found", "force", "torque", "pos")
BODY_SENSOR_NAME = "phys_body_contact"
ROBOT_SENSOR_NAME = "phys_robot_contact"
METRIC_NAME = "phys_contact_record"


def configure_phys_contacts(cfg, *, ground_geom_name: str = "terrain", terrain_body: bool = False):
  from mjlab.managers import MetricsTermCfg
  from mjlab.sensor import ContactMatch, ContactSensorCfg

  if cfg.decimation != SUBSTEPS or abs(cfg.sim.mujoco.timestep - 0.005) > 1e-12:
    raise ValueError("PHYS contact labels require the existing 4 x 5 ms simulator")
  if not isinstance(ground_geom_name, str) or not ground_geom_name:
    raise ValueError("An exact ground geom name is required")
  sensors = tuple(cfg.scene.sensors or ())
  names = {sensor.name for sensor in sensors}
  if names.intersection((BODY_SENSOR_NAME, ROBOT_SENSOR_NAME)) or METRIC_NAME in cfg.metrics:
    raise ValueError("PHYS contact recording is already configured")
  secondary = ContactMatch(mode="body" if terrain_body else "geom", pattern=ground_geom_name)
  cfg.scene.sensors = sensors + (
    ContactSensorCfg(
      name=BODY_SENSOR_NAME,
      primary=ContactMatch(mode="body", pattern=CONTACT_BODIES, entity="robot"),
      secondary=secondary, fields=CONTACT_FIELDS, reduce="netforce", num_slots=1,
      secondary_policy="error", history_length=0,
    ),
    ContactSensorCfg(
      name=ROBOT_SENSOR_NAME,
      primary=ContactMatch(mode="subtree", pattern="pelvis_link", entity="robot"),
      secondary=ContactMatch(mode="body" if terrain_body else "geom", pattern=ground_geom_name),
      fields=CONTACT_FIELDS, reduce="netforce", num_slots=1,
      secondary_policy="error", history_length=0,
    ),
  )
  cfg.metrics = dict(cfg.metrics)
  cfg.metrics[METRIC_NAME] = MetricsTermCfg(
    func=record_phys_contacts_substep, per_substep=True,
    params={"ground_geom_name": ground_geom_name, "terrain_body": terrain_body},
  )
  return cfg


def _local_name(name: str) -> str:
  return name.rsplit("/", 1)[-1]


class PhysContactRecorder:

  def __init__(self, env, *, ground_geom_name: str = "terrain", terrain_body: bool = False):
    import mujoco
    import torch

    self.env = getattr(env, "unwrapped", env)
    env = self.env
    if env.cfg.decimation != SUBSTEPS or abs(float(env.physics_dt) - 0.005) > 1e-12:
      raise ValueError("PHYS contact recorder requires four 5 ms native substeps")
    self.ground_geom_name = ground_geom_name
    model = env.sim.mj_model
    try:
      ground = model.body(ground_geom_name) if terrain_body else model.geom(ground_geom_name)
    except KeyError as error:
      raise ValueError(f"Ground geom {ground_geom_name!r} was not found") from error
    ground_id = int(ground.id)
    if not terrain_body and int(model.geom_type[ground_id]) != int(mujoco.mjtGeom.mjGEOM_PLANE):
      raise ValueError("This flat-ground PHYS recorder requires the selected plane geom")
    robot = env.scene["robot"]
    body_names = [_local_name(name) for name in robot.body_names]
    if len(set(body_names)) != len(body_names):
      raise ValueError("Ambiguous A3 body names after namespace removal")
    local_indices = [body_names.index(name) for name in CONTACT_BODIES]
    global_ids = torch.as_tensor(robot.indexing.body_ids, device=env.device, dtype=torch.long)
    self.body_ids = global_ids[torch.tensor(local_indices, device=env.device)]
    ground_body_id = ground_id if terrain_body else int(model.geom_bodyid[ground_id])
    if ground_body_id in global_ids.tolist():
      raise ValueError("Ground filter unexpectedly resolves to a robot geom")
    self.body_sensor = env.scene[BODY_SENSOR_NAME]
    self.robot_sensor = env.scene[ROBOT_SENSOR_NAME]
    for sensor in (self.body_sensor, self.robot_sensor):
      match = sensor.cfg.secondary
      if (sensor.cfg.reduce != "netforce" or sensor.cfg.num_slots != 1
          or tuple(sensor.cfg.fields) != CONTACT_FIELDS or match is None
          or match.mode != ("body" if terrain_body else "geom") or match.pattern != ground_geom_name
          or match.entity not in (None, "") or sensor.cfg.secondary_policy != "error"):
        raise ValueError("PHYS labels require exact ground-only world-frame net wrenches")
    sensor_names = [_local_name(name) for name in self.body_sensor.primary_names]
    if len(sensor_names) != len(CONTACT_BODIES) or set(sensor_names) != set(CONTACT_BODIES):
      raise ValueError("Body sensor must resolve each of the 15 PHYS bodies exactly once")
    self.body_order = torch.tensor(
      [sensor_names.index(name) for name in CONTACT_BODIES], device=env.device,
    )
    if [_local_name(name) for name in self.robot_sensor.primary_names] != ["pelvis_link"]:
      raise ValueError("Robot contact sensor must resolve only the pelvis subtree")
    dtype = env.sim.data.xpos.dtype
    self.buffer = torch.zeros(
      (env.num_envs, SUBSTEPS, len(CONTACT_GROUPS), CONTACT_GROUP_DIM),
      dtype=dtype, device=env.device,
    )
    self.metric_zero = torch.zeros(env.num_envs, dtype=dtype, device=env.device)
    self.last_sim_step: int | None = None
    self.recorded_bins = 0
    self.completed_steps = 0
    self.ground = dict(
      geom_name=ground_geom_name, geom_id=ground_id,
      body_id=ground_body_id, world_body=ground_body_id == 0,
    )
    env._phys_contact_buffer = self.buffer
    env._phys_contact_recorder = self

  def _frame(self) -> torch.Tensor:
    import torch

    env = self.env
    origins = env.sim.data.xpos[:, self.body_ids] - env.scene.env_origins[:, None]
    groups = []
    for sensor, order, origin in (
      (self.body_sensor, self.body_order, origins),
      (self.robot_sensor, None, torch.zeros_like(origins[:, :1])),
    ):
      data = sensor.data
      values = (data.found, data.force, data.torque, data.pos)
      if any(value is None for value in values):
        raise ValueError("Missing PHYS net-contact sensor field")
      found, force, torque, pos = values
      if order is not None:
        found, force, torque, pos = (value[:, order] for value in values)
      if found.shape != origin.shape[:2] or any(
        value.shape != origin.shape for value in (force, torque, pos)
      ):
        raise ValueError("PHYS sensor field shape does not match its resolved groups")
      found = (found > 0).to(dtype=force.dtype).unsqueeze(-1)
      pos = (pos - env.scene.env_origins[:, None]) * found
      groups.append(torch.cat((found, -force, -torque, pos, origin), dim=-1))
    return torch.cat(groups, dim=1)

  def capture_substep(self) -> torch.Tensor:
    import torch

    counter = int(self.env._sim_step_counter)
    slot = (counter - 1) % SUBSTEPS
    if self.last_sim_step is None:
      if slot != 0:
        raise RuntimeError("PHYS recording must start at the first physics substep")
    elif counter != self.last_sim_step + 1:
      raise RuntimeError("Missing/repeated physics callback in PHYS contact recording")
    if slot == 0:
      self.recorded_bins = 0
    if slot != self.recorded_bins:
      raise RuntimeError("PHYS contact substeps were not recorded in chronological order")
    with torch.no_grad():
      self.buffer[:, slot].copy_(self._frame())
    self.recorded_bins += 1
    self.last_sim_step = counter
    if self.recorded_bins == SUBSTEPS:
      self.completed_steps += 1
    return self.metric_zero

  def labels(self, *, clone: bool = True) -> torch.Tensor:
    if self.recorded_bins != SUBSTEPS:
      raise RuntimeError("PHYS contact labels requested before all four substeps")
    value = self.buffer.flatten(start_dim=1)
    invalid = getattr(self.env, '_invalid_physics_last', None)
    if invalid is not None:
      import torch
      value = torch.where(invalid[:, None], 0., value)
    return value.clone() if clone else value


def bind_phys_contacts(env, *, ground_geom_name: str = "terrain") -> PhysContactRecorder:
  env = getattr(env, "unwrapped", env)
  existing = getattr(env, "_phys_contact_recorder", None)
  if existing is not None:
    if existing.ground_geom_name != ground_geom_name:
      raise ValueError("PHYS recorder is already bound to another ground geom")
    return existing
  terrain_body = bool(env.cfg.metrics[METRIC_NAME].params.get("terrain_body", False))
  return PhysContactRecorder(env, ground_geom_name=ground_geom_name, terrain_body=terrain_body)


def record_phys_contacts_substep(env, *, ground_geom_name: str = "terrain", terrain_body: bool = False) -> torch.Tensor:
  return bind_phys_contacts(env, ground_geom_name=ground_geom_name).capture_substep()
