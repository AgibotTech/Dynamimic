from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def write_subset(src_dir: Path, dst_dir: Path, meta: dict, indices: list[int]) -> tuple[int, int]:
  dst_dir.mkdir(parents=True, exist_ok=True)
  clip_lens = np.asarray(meta["clip_lens"], dtype=np.int64)
  starts = np.zeros(len(clip_lens), dtype=np.int64)
  if len(clip_lens) > 1:
    starts[1:] = np.cumsum(clip_lens[:-1])

  out_names = [meta["names"][i] for i in indices]
  out_lens = [int(clip_lens[i]) for i in indices]

  for key, filename in meta["arrays"].items():
    arr = np.load(src_dir / filename, mmap_mode="r", allow_pickle=False)
    if key == "clip_len":
      out = np.asarray(out_lens, dtype=arr.dtype)
    else:
      slices = [arr[starts[i] : starts[i] + clip_lens[i]] for i in indices]
      out = np.concatenate(slices, axis=0)
    np.save(dst_dir / filename, out)

  out_meta = {
    "complete": True,
    "arrays": dict(meta["arrays"]),
    "names": out_names,
    "clip_lens": out_lens,
    "control_dt": meta["control_dt"],
    "bin_frames": meta.get("bin_frames", 50),
  }
  if "joint_names" in meta:
    out_meta["joint_names"] = list(meta["joint_names"])

  (dst_dir / "motion_cache.json").write_text(
    json.dumps(out_meta, indent=2) + "\n", encoding="utf-8"
  )
  return len(out_names), int(sum(out_lens))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--src", type=Path, default=Path("data/lafan"))
  parser.add_argument("--train-out", type=Path, default=Path("data/lafan_train_s1234"))
  parser.add_argument("--test-out", type=Path, default=Path("data/lafan_test_s5"))
  args = parser.parse_args()

  meta = json.loads((args.src / "motion_cache.json").read_text(encoding="utf-8"))
  train_idx = [i for i, name in enumerate(meta["names"]) if "subject5" not in name.lower()]
  test_idx = [i for i, name in enumerate(meta["names"]) if "subject5" in name.lower()]

  tr_clips, tr_frames = write_subset(args.src, args.train_out, meta, train_idx)
  te_clips, te_frames = write_subset(args.src, args.test_out, meta, test_idx)
  print(f"train: {tr_clips} clips, {tr_frames} frames -> {args.train_out}")
  print(f"test:  {te_clips} clips, {te_frames} frames -> {args.test_out}")


if __name__ == "__main__":
  main()
