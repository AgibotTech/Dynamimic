"""Build the held-out performer split from the released A3 LAFAN1 cache."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def subjects(names):
  ids = []
  for name in names:
    match = re.search(r"_subject([1-5])/motion$", name)
    if not match:
      raise ValueError(f"Unknown LAFAN1 recording: {name}")
    ids.append(int(match[1]))
  return ids


def check_cache(path, expected_subjects, clips, frames):
  meta = json.loads(path.read_text(encoding="utf-8"))
  names = meta["names"]
  lengths = np.load(path.parent / meta["arrays"]["clip_len"], allow_pickle=False)
  if (
    not meta["complete"]
    or meta["control_dt"] != 0.02
    or set(subjects(names)) != set(expected_subjects)
    or len(names) != clips
    or len(set(names)) != clips
    or lengths.shape != (clips,)
    or int(lengths.sum()) != frames
    or not np.array_equal(lengths, meta["clip_lens"])
  ):
    raise ValueError(f"Unexpected A3 LAFAN1 split or frame counts in {path}")
  for key, filename in meta["arrays"].items():
    if Path(filename).name != filename or not filename.endswith(".npy"):
      raise ValueError(f"Unexpected cache filename: {filename}")
    if key != "clip_len" and len(np.load(path.parent / filename, mmap_mode="r")) != frames:
      raise ValueError(f"Wrong frame count in {filename}")
  return meta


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

  if len({p.resolve() for p in (args.src, args.train_out, args.test_out)}) != 3:
    parser.error("Use distinct source, training and test directories")
  for dst in (args.train_out, args.test_out):
    if dst.exists() and any(dst.iterdir()):
      parser.error(f"Choose an empty destination: {dst}")
  meta = check_cache(args.src / "motion_cache.json", range(1, 6), 60, 639361)
  ids = subjects(meta["names"])
  train_idx = [i for i, subject in enumerate(ids) if subject != 5]
  test_idx = [i for i, subject in enumerate(ids) if subject == 5]
  if len(test_idx) != 10 or sum(meta["clip_lens"][i] for i in test_idx) != 115971:
    raise ValueError("Expected the 10 Subject 5 recordings from the A3 release")

  tr_clips, tr_frames = write_subset(args.src, args.train_out, meta, train_idx)
  te_clips, te_frames = write_subset(args.src, args.test_out, meta, test_idx)
  print(f"train: {tr_clips} clips, {tr_frames} frames -> {args.train_out}")
  print(f"test:  {te_clips} clips, {te_frames} frames -> {args.test_out}")


if __name__ == "__main__":
  main()
