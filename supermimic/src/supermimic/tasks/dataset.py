import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(kw_only=True)
class DatasetOptions:
  dataset: str | None = None
  data_root: str | None = None
  terrain_atlas: str | None = None
  env_input: Literal["auto", "none", "heightmap"] = "auto"


def resolve_dataset(options, motion):
  atlas = options.terrain_atlas
  if options.dataset is not None:
    presets = json.loads(Path(__file__).with_name("datasets.json").read_text())
    if options.dataset not in presets:
      raise ValueError(
        f"Unknown dataset {options.dataset!r}. Available: {', '.join(presets)}"
      )
    preset = presets[options.dataset]
    root = Path(
      options.data_root or os.getenv("DYNAMIMIC_DATA_ROOT", "data")
    ).expanduser()
    directory = root / options.dataset
    if motion is None and options.dataset == "lafan":
      motion = os.getenv("DYNAMIMIC_MOTION_CACHE")
    if motion is None:
      motion = str((directory / preset["motion"]).resolve(strict=True))
    if atlas is None and preset["terrain"] is not None:
      atlas = directory / preset["terrain"]
  if atlas is not None:
    atlas = str(Path(atlas).expanduser().resolve(strict=True))
  observe = (
    atlas is not None
    if options.env_input == "auto"
    else options.env_input == "heightmap"
  )
  return motion, atlas, observe
