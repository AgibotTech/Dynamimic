"""Pool Subject 5 episodes per seed, then report mean and sample SD across seeds."""

import argparse
import json
import statistics
from pathlib import Path

from eval_lafan_subject5 import aggregate_rows


def summarize(runs):
  methods = ("supermimic", "dynamimic")
  seeds = sorted(runs)
  if len(seeds) < 2:
    raise ValueError("At least two training seeds are needed for sample SD")
  groups = {}
  for seed in seeds:
    pair = runs[seed]
    for method in methods:
      data = pair[method]
      if data["method"] != method or len(data["clean_rows"]) != 236:
        raise ValueError(f"Unexpected report for {method} seed {seed}")
      if len(data["dr_trials"]) != 5 or any(len(t) != 236 for t in data["dr_trials"]):
        raise ValueError("Expected five DR trials of 236 segments")
      wm = data["summary"]["world_model_clean_7step"]
      if not wm["wm_windows"] or wm["wm_nonfinite"]:
        raise ValueError("Invalid world model evaluation")
      groups.setdefault("own_policy", {}).setdefault(method, []).append(wm)
    if pair[methods[0]]["segments"] != pair[methods[1]]["segments"]:
      raise ValueError("The two methods must use identical ordered segments")
    for setting in ("clean", "dr_noise"):
      rows = [
        data["clean_rows"] if setting == "clean" else sum(data["dr_trials"], [])
        for data in (pair[m] for m in methods)
      ]
      if any(a[1] != b[1] for a, b in zip(*rows, strict=True)):
        raise ValueError("Planned durations differ across methods")
      common = [a[0] and b[0] for a, b in zip(*rows, strict=True)]
      for method, all_rows in zip(methods, rows, strict=True):
        for name, subset in (
          (setting, all_rows),
          (setting + "_common_success", [r for r, ok in zip(all_rows, common, strict=True) if ok]),
        ):
          record = aggregate_rows(subset, pair[method]["max_step_reward"])
          groups.setdefault(name, {}).setdefault(method, []).append(record)
  result = {"training_seeds": seeds}
  for name, group in groups.items():
    result[name] = {}
    for method, records in group.items():
      metrics = {}
      for key in records[0]:
        values = [r[key] for r in records]
        metrics[key] = {"mean": statistics.mean(values), "std": statistics.stdev(values)}
      result[name][method] = metrics
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 47)))
  args = parser.parse_args()
  runs = {
    seed: {
      method: json.loads((args.directory / f"{method}_s{seed}.json").read_text())
      for method in ("supermimic", "dynamimic")
    }
    for seed in args.seeds
  }
  print(json.dumps(summarize(runs), indent=2, allow_nan=False))


if __name__ == "__main__":
  main()
