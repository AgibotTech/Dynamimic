from torch import nn

HEIGHTMAP_SIDE = 21
HEIGHTMAP_SPACING = 0.1
HEIGHTMAP_DIM = HEIGHTMAP_SIDE**2
HEIGHTMAP_LATENT = 64


class HeightmapEncoder(nn.Module):
  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv2d(1, 16, 3, padding=1),
      nn.SiLU(),
      nn.Conv2d(16, 32, 3, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv2d(32, 32, 3, stride=2, padding=1),
      nn.SiLU(),
      nn.Flatten(),
      nn.Linear(32 * 6 * 6, HEIGHTMAP_LATENT),
      nn.SiLU(),
    )

  def forward(self, patch):
    return self.net(patch.reshape(-1, 1, HEIGHTMAP_SIDE, HEIGHTMAP_SIDE)).reshape(
      *patch.shape[:-1], HEIGHTMAP_LATENT
    )
