from pathlib import Path

import numpy as np
import torch
from supermimic.phys_backend.rotations import yaw_mat
from supermimic.terrain_encoder import HEIGHTMAP_SIDE, HEIGHTMAP_SPACING


def patch_offsets(device):
  axis = (
    torch.arange(HEIGHTMAP_SIDE, device=device) - HEIGHTMAP_SIDE // 2
  ) * HEIGHTMAP_SPACING
  x, y = torch.meshgrid(axis, axis, indexing="ij")
  return torch.stack((x, y, torch.zeros_like(x)), -1).reshape(-1, 3)


class LocalHeightmap:
  def patch(self, S):
    p, R = S[:2]
    world = p.unsqueeze(-2) + (
      yaw_mat(R).unsqueeze(-3) @ self.offset.unsqueeze(-1)
    ).squeeze(-1)
    return (self.height(world[..., :2]) - p[..., None, 2]).clamp(-2.0, 2.0)


class FlatTerrain(LocalHeightmap):
  def __init__(self, device):
    self.offset = patch_offsets(device)

  def height(self, xy):
    return torch.zeros_like(xy[..., 0])


class HeightmapTerrain(LocalHeightmap):
  def __init__(self, atlas, device="cpu"):
    self.path = Path(atlas)
    with np.load(self.path, allow_pickle=False) as archive:
      d = {key: archive[key] for key in archive.files}
    self.boxes = d["terrain_boxes"].copy()
    self.raster = torch.tensor(d["height_raster"], device=device, dtype=torch.float32)
    self.origin = torch.tensor(d["raster_origin"], device=device, dtype=torch.float32)
    self.spacing = float(d["raster_spacing"])
    self.fields = []
    if "field_heights" in d:
      for origin, shape, offset in zip(
        d["field_origins"], d["field_shapes"], d["field_offsets"], strict=True
      ):
        size = int(np.prod(shape))
        heights = d["field_heights"][int(offset) : int(offset) + size].reshape(
          tuple(shape)
        )
        self.fields.append((origin.copy(), heights.copy()))
    self.offset = patch_offsets(device)

  def height(self, xy):
    uv = torch.nan_to_num((xy - self.origin) / self.spacing, nan=0.0)
    ny, nx = self.raster.shape
    x = uv[..., 0].clamp(0, nx - 1)
    y = uv[..., 1].clamp(0, ny - 1)
    ix = x.floor().long().clamp(0, nx - 2)
    iy = y.floor().long().clamp(0, ny - 2)
    ax, ay = x - ix, y - iy
    h00 = self.raster[iy, ix]
    h10 = self.raster[iy, ix + 1]
    h01 = self.raster[iy + 1, ix]
    h11 = self.raster[iy + 1, ix + 1]
    return (h00 * (1 - ax) + h10 * ax) * (1 - ay) + (h01 * (1 - ax) + h11 * ax) * ay

  def add_to_scene(self, spec):
    import mujoco

    body = spec.body("terrain")
    chunks = []
    for origin, heights in self.fields:
      for row in range(0, heights.shape[0] - 1, 4):
        for col in range(0, heights.shape[1] - 1, 6):
          patch = heights[row : row + 5, col : col + 7]
          if patch.max() > 1e-6:
            chunks.append((origin + np.array([col, row]) * self.spacing, patch))
    for i, (origin, heights) in enumerate(chunks):
      zmin = float(heights.min())
      zrange = max(float(heights.max()) - zmin, 1e-4)
      extent = (np.array(heights.shape[::-1]) - 1) * self.spacing
      field = spec.add_hfield(
        name=f"grail_hfield_{i:03d}",
        nrow=heights.shape[0],
        ncol=heights.shape[1],
        size=[extent[0] / 2, extent[1] / 2, zrange, max(zmin + 0.1, 0.1)],
        userdata=((heights - zmin) / zrange).astype(np.float32).ravel().tolist(),
      )
      body.add_geom(
        name=f"grail_surface_{i:03d}",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname=field.name,
        pos=[origin[0] + extent[0] / 2, origin[1] + extent[1] / 2, zmin],
        rgba=[0.45, 0.5, 0.55, 1],
        friction=[1.0, 0.005, 0.0001],
      )
    for i, b in enumerate(self.boxes):
      x, y, z, sx, sy, sz, yaw = map(float, b)
      body.add_geom(
        name=f"heightmap_box_{i:03d}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x, y, z],
        size=[sx / 2, sy / 2, sz / 2],
        quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
        rgba=[0.45, 0.5, 0.55, 1],
        friction=[1.0, 0.005, 0.0001],
      )
