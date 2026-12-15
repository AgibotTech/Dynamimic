# A3 Datasets

Preprocessed 50 Hz motion and terrain caches for the 29-DoF A3 humanoid robot (`SuperMimic-GenCoord-A3-Vibe`).

## Overview

| Dataset | Clips | Frames (50 Hz) | Terrain File | Archive Size |
|---|---:|---:|---|---:|
| `lafan` | 60 | 639,361 | None (flat ground) | 167 MB (`a3_lafan_data.tar.gz`) |
| `parkour` | 22 | 9,018 | `terrain_atlas.npz` | 2.5 MB (`a3_parkour_data.tar.gz`) |
| `grail` | 9,736 | 4,858,264 | `terrain_bank.npz` | 1.3 GB (`a3_grail_data.tar.gz`) |

## Directory Layout

Download the dataset archives from the [GitHub Release assets](https://github.com/AgibotTech/Dynamimic/releases/tag/v1.0.0) and extract them under `data/`:

```bash
tar -xzf a3_lafan_data.tar.gz -C data/
tar -xzf a3_parkour_data.tar.gz -C data/
tar -xzf a3_grail_data.tar.gz -C data/
```

Verify file integrity:

```bash
(cd data && sha256sum -c SHA256SUMS.txt)
```

Each dataset directory contains:
- `motion_cache.json`: manifest (`complete`, `arrays`, `names`, `clip_lens`, `control_dt`, `bin_frames`)
- `root_p.npy`, `root_R.npy`, `root_v.npy`, `root_w.npy`, `q.npy`, `qd.npy`, `clip_len.npy`
- Optional terrain heightfield cache (`terrain_atlas.npz` for `parkour`, `terrain_bank.npz` for `grail`)
