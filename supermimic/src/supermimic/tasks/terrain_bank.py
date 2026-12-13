from pathlib import Path

import numpy as np
import torch

from .terrain_heightmap import LocalHeightmap, patch_offsets


class ResidentTerrain(LocalHeightmap):
  def __init__(self, path, device):
    self.path = Path(path)
    with np.load(self.path) as archive:
      self.arrays = {key: archive[key] for key in archive.files}
    arrays = self.arrays
    self.spacing = float(arrays["spacing"])
    self.tile_width = float(arrays["tile_width"])
    self.grid = int(arrays["grid"])
    self.count = len(arrays["raster_origins"])
    self.slots = arrays["collision_ids"].shape[1]
    self.origins = torch.as_tensor(
      arrays["raster_origins"], dtype=torch.float32, device=device
    )
    self.shapes = torch.as_tensor(
      arrays["raster_shapes"], dtype=torch.long, device=device
    )
    self.addresses = torch.as_tensor(
      arrays["raster_offsets"], dtype=torch.long, device=device
    )
    self.values = torch.as_tensor(arrays["raster_values"], device=device)
    self.collision_ids = torch.as_tensor(
      arrays["collision_ids"], dtype=torch.int32, device=device
    )
    self.collision_positions = torch.as_tensor(
      arrays["collision_positions"], device=device
    )
    self.offset = patch_offsets(device)

  def scene_ids(self, xy):
    scaled = torch.nan_to_num(xy / self.tile_width, nan=0.0, posinf=0.0, neginf=0.0)
    cell = (torch.floor(scaled).long() + self.grid // 2).clamp(0, self.grid - 1)
    return (cell[..., 1] * self.grid + cell[..., 0]).clamp(0, self.count - 1)

  def height(self, xy):
    scene = self.scene_ids(xy)
    uv = torch.nan_to_num(
      (xy - self.origins[scene]) / self.spacing, nan=0.0, posinf=1e9, neginf=-1e9
    )
    shape = self.shapes[scene]
    inside = (
      (uv >= 0).all(-1)
      & (uv[..., 0] <= shape[..., 1] - 1)
      & (uv[..., 1] <= shape[..., 0] - 1)
    )
    x = uv[..., 0].clamp(min=0).minimum((shape[..., 1] - 1).float())
    y = uv[..., 1].clamp(min=0).minimum((shape[..., 0] - 1).float())
    ix = x.floor().long().minimum(shape[..., 1] - 2)
    iy = y.floor().long().minimum(shape[..., 0] - 2)
    ax, ay = x - ix, y - iy
    address = self.addresses[scene] + iy * shape[..., 1] + ix
    h00, h10 = self.values[address], self.values[address + 1]
    h01, h11 = (
      self.values[address + shape[..., 1]],
      self.values[address + shape[..., 1] + 1],
    )
    result = (h00 * (1 - ax) + h10 * ax) * (1 - ay) + (h01 * (1 - ax) + h11 * ax) * ay
    return torch.where(inside, result, 0.0)

  def add_to_scene(self, spec):
    import mujoco

    arrays = self.arrays
    height_bound = float(np.max(arrays["bank_sizes"][:, 2:])) + 1
    spec.add_hfield(
      name="resident_hfield_0",
      nrow=2,
      ncol=2,
      size=[0.4, 0.3, height_bound, height_bound],
      userdata=[0.0, 0.0, 0.0, 1.0],
    )
    body = spec.body("terrain")
    for slot in range(self.slots):
      body.add_geom(
        name=f"resident_surface_{slot}",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="resident_hfield_0",
        pos=[0.0, 0.0, -10000.0],
        friction=[1.0, 0.005, 0.0001],
        rgba=[0.45, 0.5, 0.55, 1.0],
      )

  def install(self, env):
    if hasattr(self, "installed"):
      return
    import warp as wp

    arrays = self.arrays
    model = env.sim.wp_model
    device = model.hfield_data.device
    sizes = np.concatenate(
      (env.sim.mj_model.hfield_size[:1], arrays["bank_sizes"])
    ).astype(np.float32)
    rows = np.r_[2, arrays["bank_shapes"][:, 0]].astype(np.int32)
    columns = np.r_[2, arrays["bank_shapes"][:, 1]].astype(np.int32)
    addresses = np.r_[0, arrays["bank_offsets"] + 4].astype(np.int32)
    values = np.r_[np.array([0.0, 0.0, 0.0, 1.0], np.float32), arrays["bank_values"]]
    model.nhfield = len(sizes)
    model.nhfielddata = len(values)
    model.hfield_size = wp.array(sizes, dtype=wp.vec4, device=device)
    model.hfield_nrow = wp.array(rows, dtype=wp.int32, device=device)
    model.hfield_ncol = wp.array(columns, dtype=wp.int32, device=device)
    model.hfield_adr = wp.array(addresses, dtype=wp.int32, device=device)
    model.hfield_data = wp.array(values, dtype=wp.float32, device=device)
    assert np.array_equal(model.hfield_data.numpy(), values)
    assert np.array_equal(model.hfield_size.numpy(), sizes)
    env.sim.create_graph()
    self.installed = True
    env._resident_terrain_receipt = dict(
      scenes=self.count,
      collision_slots=self.slots,
      gpu_hfields=model.nhfield,
      gpu_height_samples=model.nhfielddata,
      gpu_arrays_roundtrip_verified=True,
      all_resident=True,
      paging=False,
    )

  def select(self, env, ids):
    command = env.command_manager.get_term("motion")
    root = command.motion.root_pos_w[command.time_steps[ids], :2]
    scene = self.scene_ids(root)
    if not hasattr(self, "geom_ids"):
      model = env.sim.mj_model
      self.geom_ids = torch.tensor(
        [model.geom(f"resident_surface_{index}").id for index in range(self.slots)],
        device=env.device,
        dtype=torch.long,
      )
      assert env.sim.wp_model.nhfield == len(self.arrays["bank_shapes"]) + 1
    env.sim.model.geom_dataid[ids[:, None], self.geom_ids] = self.collision_ids[scene]
    env.sim.model.geom_pos[ids[:, None], self.geom_ids] = self.collision_positions[
      scene
    ]
    env.sim.data.geom_xpos[ids[:, None], self.geom_ids] = self.collision_positions[
      scene
    ]
