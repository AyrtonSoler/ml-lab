"""Use the exported sequence model. Needs PyTorch and numpy (plus pandas for tables, Pillow for image files).

In Python:
    from predict import Predictor
    p = Predictor()
    # text model
    p.generate("Once upon", chars=300, temperature=0.8)   # continues the text
    p.next_char("Once upo")                                # likeliest next characters with their probability
    # forecast model
    p.predict_next(values)                                 # the next value after a list of past values
    p.forecast(values, steps=10)                           # several values ahead, each fed back in
    # image model (images read one row of pixels per step)
    p.predict(images); p.predict_proba(images)             # file paths, PIL images or a uint8 array (N, H, W, C)

From a terminal:
    python predict.py "Once upon" --chars 300 --temperature 0.8     text
    python predict.py series.csv --steps 10                          forecast (the column the model learned)
    python predict.py photo.png                                      images (add --proba for every class)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import seq_model  # noqa: E402


class Predictor:
    def __init__(self, folder: str | Path = HERE, device: str = "cpu"):
        folder = Path(folder)
        self.meta = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))
        m = self.meta
        self.mode, self.block, self.device = m["mode"], m["block"], device
        self.model = seq_model.build(m["model"], m["mode"], m["block"], m["n_in"], m["n_out"])
        self.model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
        self.model.to(device).eval()
        self.vocab, self.classes = m.get("vocab") or [], m.get("classes")

    # ------------------------------------------------------------------------------------------ text
    def generate(self, prompt: str = "", chars: int = 300, temperature: float = 0.8, top_k: int = 0,
                 seed: int = 0) -> str:
        self._need("text")
        return seq_model.generate(self.model, self.vocab, self.block, prompt, chars, temperature, top_k,
                                  device=self.device, seed=seed)["text"]

    def next_char(self, text: str, top: int = 5) -> dict[str, float]:
        self._need("text")
        stoi = {c: i for i, c in enumerate(self.vocab)}
        ids = [stoi[c] for c in text if c in stoi][-self.block:] or [0]
        with torch.no_grad():
            p = torch.softmax(self.model(torch.tensor([ids], device=self.device))[0, -1].float(), -1).cpu()
        v, i = p.topk(min(top, len(p)))
        return {self.vocab[int(k)]: round(float(x), 4) for x, k in zip(v, i, strict=True)}

    # ------------------------------------------------------------------------------------------ forecast
    def predict_next(self, values) -> float:
        """The value after `values` (the model looks at the last `block` of them)."""
        self._need("forecast")
        return self.forecast(values, 1)[0]

    def forecast(self, values, steps: int = 10) -> list[float]:
        self._need("forecast")
        m = self.meta
        hist = [(float(v) - m["mean"]) / m["std"] for v in np.asarray(values, dtype=np.float64).ravel()]
        if not hist:
            raise ValueError("give at least one past value")
        out = []
        with torch.no_grad():
            for _ in range(steps):
                x = torch.tensor(hist[-self.block:], dtype=torch.float32, device=self.device)[None, :, None]
                nxt = float(self.model(x)[0, -1, 0])
                hist.append(nxt)
                out.append(nxt * m["std"] + m["mean"])
        return out

    # ------------------------------------------------------------------------------------------ images
    def prepare(self, images) -> torch.Tensor:
        """Images -> (N, height, channels*width): each row of pixels is one step of the sequence."""
        self._need("rows")
        h, w, c = self.meta["img_shape"]
        x = torch.from_numpy(_images(images, c, h, w)).to(self.device).permute(0, 3, 1, 2)
        x = x.float().div(255).sub(self.meta["mean"]).div(self.meta["std"])
        return x.permute(0, 2, 1, 3).reshape(len(x), h, c * w)

    def predict_proba(self, images) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(self.model(self.prepare(images)), -1).cpu().numpy()

    def predict(self, images) -> list[str]:
        return [self.classes[int(i)] for i in self.predict_proba(images).argmax(1)]

    def _need(self, mode: str) -> None:
        if self.mode != mode:
            names = {"text": "text", "forecast": "time series", "rows": "images"}
            raise ValueError(f"this model reads {names[self.mode]}, not {names[mode]}")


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


def read_series(path: str, column: str | None) -> np.ndarray:
    import pandas as pd

    df = (pd.read_parquet(path) if path.endswith(".parquet")
          else pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tab")) else ","))
    if column not in df.columns:
        numeric = df.select_dtypes("number").columns
        if len(numeric) != 1:
            sys.exit(f"{path} has no column {column!r}")
        column = numeric[0]
    return pd.to_numeric(df[column], errors="coerce").interpolate(limit_direction="both").to_numpy(np.float64)


def _opt(argv: list[str], name: str, default: str | None) -> str | None:
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


def main(argv: list[str]) -> None:
    flags = {"--chars", "--temperature", "--top-k", "--steps", "--seed"}
    args = [a for i, a in enumerate(argv) if a not in flags and (i == 0 or argv[i - 1] not in flags)
            and a != "--proba"]
    p = Predictor()
    if p.mode == "text":
        print(p.generate(args[0] if args else "", int(_opt(argv, "--chars", "300")),
                         float(_opt(argv, "--temperature", "0.8")), int(_opt(argv, "--top-k", "0")),
                         seed=int(_opt(argv, "--seed", "0"))))
        return
    if not args:
        sys.exit(__doc__)
    if p.mode == "forecast":
        for i, v in enumerate(p.forecast(read_series(args[0], p.meta.get("column")), int(_opt(argv, "--steps", "1")))):
            print(f"+{i + 1},{v:.6g}")
        return
    if "--proba" in argv:
        print("image," + ",".join(p.classes))
        for name, row in zip(args, p.predict_proba(args), strict=True):
            print(name + "," + ",".join(f"{v:.4f}" for v in row))
        return
    for name, label in zip(args, p.predict(args), strict=True):
        print(f"{name},{label}")


if __name__ == "__main__":
    main(sys.argv[1:])
