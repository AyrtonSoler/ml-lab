"""Trains the autoencoder again, outside ML Lab, the way the lab trained it.

    python train.py DATA [--out retrained] [--epochs N] [--device cpu|cuda]

DATA is a folder with one subfolder per class (any folder names work: the labels are only used for the split),
or an .npz file with `images` (N, H, W, C) uint8 and `labels`.

train_config.json holds this run's settings (variant, latent size, layers, β, epochs, seed). Edit it to try others.
The result is a complete copy of this folder in --out with the new weights.pt. On the CPU, with the same data and
settings, the weights come out the same as in the lab.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import image_data  # noqa: E402
import vae_model  # noqa: E402

CONFIG = json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", default=str(HERE / "retrained"), help="folder for the new model (default: retrained)")
    ap.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg, device = CONFIG, a.device
    torch.manual_seed(cfg["seed"])
    c, h, w = cfg["shape"]
    classes = cfg.get("classes") or []
    if Path(a.data).is_dir():
        classes = sorted(q.name for q in Path(a.data).iterdir() if q.is_dir())
    Xs, Ys, _, _ = image_data.load(a.data, classes, (h, w, c), cfg["recipe"], cfg["max_rows"], cfg["seed"])
    X = {k: torch.from_numpy(v).to(device) for k, v in Xs.items()}
    split_v = "val" if "val" in X else "test"
    n_pix = c * h * w
    model = vae_model.build(cfg, n_pix).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    vae, latent, beta = cfg["variant"] == "vae", cfg["latent"], cfg["beta"]
    print(f"{'VAE' if vae else 'autoencoder'}: {n_pix} pixels -> {' -> '.join(map(str, cfg['hidden']))} -> "
          f"{latent} latent · {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    def step_loss(xb):
        """Reconstruction error (binary cross-entropy per image) and, for a VAE, the KL divergence to N(0, 1)."""
        x = xb.float().div(255).flatten(1)
        hz = model["enc"](x)
        mu, logvar = (hz[:, :latent], hz[:, latent:]) if vae else (hz, None)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if vae else mu  # the reparameterization trick
        rec = F.binary_cross_entropy_with_logits(model["dec"](z), x, reduction="sum") / len(x)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1).mean()) if vae else torch.zeros((), device=device)
        return rec, kl

    n = len(X["train"])
    bs = cfg["batch_size"]
    steps_per_epoch = max(1, math.ceil(n / bs))
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    best, best_state, t0 = math.inf, None, time.monotonic()
    for epoch in range(1, (a.epochs or cfg["epochs"]) + 1):
        perm = torch.randperm(n, generator=gen).to(device)
        for s in range(steps_per_epoch):
            rec, kl = step_loss(X["train"][perm[s * bs: (s + 1) * bs]])
            loss = rec + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vr = vk = 0.0
            Xv = X[split_v]
            for s in range(0, len(Xv), 2048):
                r, k = step_loss(Xv[s: s + 2048])
                vr += float(r) * len(Xv[s: s + 2048])
                vk += float(k) * len(Xv[s: s + 2048])
            vr, vk = vr / len(Xv), vk / len(Xv)
        model.train()
        print(f"epoch {epoch}  val_recon {vr:.3f}  val_kl {vk:.3f}  {time.monotonic() - t0:.0f}s")
        if vr + beta * vk < best:  # keep the epoch with the best validation loss
            best = vr + beta * vk
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for src in HERE.iterdir():
        if src.is_file() and src.suffix in (".py", ".txt", ".md", ".json"):
            if src.resolve() != (out / src.name).resolve():
                shutil.copy2(src, out / src.name)
    torch.save(best_state, out / "weights.pt")
    meta = json.loads((HERE / "model_meta.json").read_text(encoding="utf-8"))
    model.load_state_dict(best_state)
    if not vae:  # where the training images land: the range sample() draws from
        with torch.no_grad():
            mu = model["enc"](X[split_v][:1500].float().div(255).flatten(1).cpu())[:, :2]
        meta["bounds"] = [torch.quantile(mu, 0.02, dim=0).tolist(), torch.quantile(mu, 0.98, dim=0).tolist()]
    meta["classes"] = classes or meta.get("classes")
    (out / "model_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"best validation loss {best:.3f}; saved to {out}")


if __name__ == "__main__":
    main()
