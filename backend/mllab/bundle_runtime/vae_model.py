"""ML Lab's autoencoder / variational autoencoder: two MLPs over the flattened pixels. Needs PyTorch.

  enc   pixels in [0, 1] (N, C*H*W) -> latent (N, latent); a VAE outputs the mean and the log-variance (N, 2*latent)
  dec   latent (N, latent) -> pixel logits (N, C*H*W); sigmoid gives the pixels

cfg holds variant ("vae" or "ae"), latent and hidden, as in model_meta.json."""

from __future__ import annotations

import numpy as np
from torch import nn


def build(cfg: dict, n_pix: int) -> nn.ModuleDict:
    def mlp(sizes, last_act):
        layers = []
        for a, b in zip(sizes, sizes[1:], strict=False):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers[-1] = last_act
        return nn.Sequential(*layers)

    z_out = cfg["latent"] * (2 if cfg["variant"] == "vae" else 1)
    enc = mlp([n_pix, *cfg["hidden"], z_out], nn.Identity())
    dec = mlp([cfg["latent"], *reversed(cfg["hidden"]), n_pix], nn.Identity())
    return nn.ModuleDict({"enc": enc, "dec": dec})


def to_image(flat, shape) -> np.ndarray:
    """Decoder logits (C*H*W) -> uint8 image (H, W, C). shape is (C, H, W)."""
    c, h, w = shape
    a = flat.sigmoid().reshape(c, h, w).permute(1, 2, 0).detach().cpu().numpy()
    return (a * 255).round().astype(np.uint8)
