"""Use the exported autoencoder. Needs PyTorch and numpy (Pillow to read or write image files).

In Python:
    from predict import Autoencoder
    ae = Autoencoder()
    z = ae.encode(images)          # where each image lands in the latent space (N, latent)
    imgs = ae.decode(z)            # latent points -> uint8 images (N, H, W, C)
    ae.reconstruct(images)         # encode then decode
    ae.sample(16)                  # new images from random latent points (variational autoencoder)
    ae.save_grid(imgs, "out.png")  # several images side by side in one PNG

`images` are file paths, PIL images or a uint8 array (N, H, W, C); they are resized to the model's size.

From a terminal:
    python predict.py encode a.png b.png             latent coordinates of each image
    python predict.py decode 0.5 -1.2 --out x.png     the image at one latent point (one number per dimension)
    python predict.py sample 16 --out samples.png     new images
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vae_model  # noqa: E402


class Autoencoder:
    def __init__(self, folder: str | Path = HERE, device: str = "cpu"):
        folder = Path(folder)
        self.meta = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))
        self.shape = tuple(self.meta["shape"])  # (C, H, W)
        self.latent, self.vae = self.meta["latent"], self.meta["variant"] == "vae"
        self.model = vae_model.build(self.meta, int(np.prod(self.shape)))
        self.model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
        self.model.to(device).eval()
        self.device = device

    def encode(self, images) -> np.ndarray:
        """The latent point of each image (for a VAE, the mean of its distribution)."""
        c, h, w = self.shape
        x = torch.from_numpy(_images(images, c, h, w)).to(self.device).permute(0, 3, 1, 2)
        with torch.no_grad():
            z = self.model["enc"](x.float().div(255).flatten(1))
        return z[:, : self.latent].cpu().numpy()

    def decode(self, z) -> np.ndarray:
        z = torch.as_tensor(np.asarray(z, dtype=np.float32).reshape(-1, self.latent), device=self.device)
        with torch.no_grad():
            return np.stack([vae_model.to_image(r, self.shape) for r in self.model["dec"](z)])

    def reconstruct(self, images) -> np.ndarray:
        return self.decode(self.encode(images))

    def sample(self, n: int = 16, seed: int = 0) -> np.ndarray:
        """Decode n random latent points: from N(0, 1) for a VAE; for a plain autoencoder, from the range its
        training images covered in the lab (bounds in model_meta.json), so expect less natural results."""
        rng = np.random.default_rng(seed)
        if self.vae or not self.meta.get("bounds"):
            z = rng.standard_normal((n, self.latent))
        else:
            (x0, y0), (x1, y1) = self.meta["bounds"]
            z = np.zeros((n, self.latent))
            z[:, 0], z[:, 1] = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
        return self.decode(z)

    @staticmethod
    def save_grid(images: np.ndarray, path: str, cols: int = 8) -> None:
        from PIL import Image

        n, h, w, c = images.shape
        cols = min(cols, n)
        rows = -(-n // cols)
        grid = np.zeros((rows * h, cols * w, c), np.uint8)
        for i, img in enumerate(images):
            grid[(i // cols) * h: (i // cols + 1) * h, (i % cols) * w: (i % cols + 1) * w] = img
        Image.fromarray(grid[..., 0] if c == 1 else grid).save(path)


def _images(items, c: int, h: int, w: int) -> np.ndarray:
    if isinstance(items, np.ndarray) and items.dtype == np.uint8 and items.ndim in (3, 4):
        arr = items[None] if items.ndim == 3 else items
        if arr.shape[1:] == (h, w, c):
            return arr
        items = list(arr)
    if not isinstance(items, (list, tuple)):
        items = [items]
    from PIL import Image

    out = []
    for it in items:
        img = it if isinstance(it, Image.Image) else (
            Image.fromarray(np.asarray(it).squeeze()) if isinstance(it, np.ndarray) else Image.open(it))
        a = np.asarray(img.convert("L" if c == 1 else "RGB").resize((w, h)), dtype=np.uint8)
        out.append(a[:, :, None] if a.ndim == 2 else a)
    return np.stack(out)


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("encode", "decode", "sample"):
        sys.exit(__doc__)
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    args = [a for i, a in enumerate(argv[1:], 1) if a != "--out" and argv[i - 1] != "--out"]
    ae = Autoencoder()
    if argv[0] == "encode":
        for name, z in zip(args, ae.encode(args), strict=True):
            print(name + "," + ",".join(f"{v:.4f}" for v in z))
        return
    if argv[0] == "decode":
        if len(args) != ae.latent:
            sys.exit(f"give {ae.latent} numbers, one per latent dimension")
        imgs = ae.decode([float(v) for v in args])
    else:
        imgs = ae.sample(int(args[0]) if args else 16)
    ae.save_grid(imgs, out or "decoded.png")
    print(f"saved {len(imgs)} image(s) to {out or 'decoded.png'}")


if __name__ == "__main__":
    main(sys.argv[1:])
