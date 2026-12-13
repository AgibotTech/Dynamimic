from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import wandb

_ARTIFACT_CACHE_DIR = Path.home() / ".cache" / "supermimic" / "artifacts"


def download_artifact_cached(artifact: Any) -> Path:
  raw_key = f"{artifact.entity}/{artifact.project}/{artifact.name}"
  key = hashlib.sha256(raw_key.encode()).hexdigest()[:16]
  _ARTIFACT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
  meta_file = _ARTIFACT_CACHE_DIR / f"{key}.json"

  try:
    meta = json.loads(meta_file.read_text())
    if meta["digest"] == artifact.digest and Path(meta["path"]).exists():
      print(
        f"[INFO] Using cached artifact: {artifact.name} "
        f"(digest: {artifact.digest[:8]}...)"
      )
      return Path(meta["path"])
  except (OSError, json.JSONDecodeError, KeyError, TypeError):
    pass

  print(
    f"[INFO] Downloading artifact: {artifact.name} (digest: {artifact.digest[:8]}...)"
  )
  path = artifact.download()
  meta_file.write_text(json.dumps({"digest": artifact.digest, "path": path}))
  return Path(path)


def download_model_dir(run: Any) -> Path:
  artifact = next(
    (a for a in run.logged_artifacts() if a.type == "model" and "latest" in a.aliases),
    None,
  )
  if artifact is None:
    raise RuntimeError(f"No 'model' artifact found for run {run.id}")
  return download_artifact_cached(artifact)


def _version_index(artifact: Any) -> int:
  return int(str(artifact.version).lstrip("v"))


def log_model_artifact(
  files: list[str], keep_last: int = 5, milestone_every: int = 25
) -> None:
  assert wandb.run is not None, "log_model_artifact needs an active wandb run"
  try:
    artifact = wandb.Artifact(f"model-{wandb.run.id}", type="model")
    for path in files:
      artifact.add_file(path)
    wandb.run.log_artifact(artifact)
    if wandb.run.settings.mode in {"offline", "disabled"}:
      return
    collection = f"{wandb.run.entity}/{wandb.run.project}/model-{wandb.run.id}"
    versions = sorted(wandb.Api().artifacts("model", collection), key=_version_index)
    for stale in versions[:-keep_last]:
      if _version_index(stale) % milestone_every != 0 and not stale.aliases:
        stale.delete()
  except Exception as e:
    print(f"[WARN] Checkpoint artifact log/prune failed: {type(e).__name__}: {e}")
