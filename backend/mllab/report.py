"""A run as a single self-contained HTML page: configuration, results and the training curves (inline SVG).
No scripts and no external resources, so it can be archived, attached or printed. Every value is escaped and the
server also sends a CSP that forbids scripts."""

from __future__ import annotations

import datetime as dt
import html
import json
import math
from pathlib import Path

CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
KIND = {"nn": "Red neuronal", "nn_search": "Búsqueda de hiperparámetros", "seq": "Modelo de secuencias",
        "classic": "ML clásico", "rl": "Aprendizaje por refuerzo", "vae": "Autoencoder", "toy_mlp": "Red 2D"}
STYLE = """
body { font: 14px/1.45 system-ui, sans-serif; color: #111; max-width: 860px; margin: 32px auto; padding: 0 16px;}
h1 { font-size: 22px; margin-bottom: 4px;}
h2 { font-size: 16px; margin-top: 28px; border-bottom: 1px solid #eee;}
table { border-collapse: collapse; margin: 8px 0;}
th, td { padding: 3px 10px; text-align: left; vertical-align: top;}
table th { color: #555; font-weight: 500;}
table.grid td { text-align: right; border: 1px solid #eee;}
table.conf td { min-width: 28px; text-align: center;}
pre { background: #f6f7f9; padding: 10px; overflow: auto; font-size: 12px;}
figure { margin: 16px 0;}
figcaption { font-weight: 600; margin-bottom: 4px;}
small { color: #666; font-weight: 400;}
.legend span { margin-right: 14px; font-size: 12px;}
.legend i { display: inline-block; width: 10px; height: 10px; margin-right: 4px;}
footer { margin-top: 40px; color: #888; font-size: 12px;}
@media print { body { margin: 0; } }
"""
COLORS = ["#2563eb", "#ea580c", "#16a34a", "#db2777", "#9333ea", "#0891b2", "#ca8a04"]


def _e(v) -> str:
    return html.escape(str(v), quote=True)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}" if math.isfinite(v) else "—"
    if isinstance(v, (list, dict)):
        return _e(json.dumps(v, ensure_ascii=False))
    return _e(v)


def _metrics(run_dir: Path) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    f = run_dir / "metrics.jsonl"
    if not f.is_file():
        return out
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            p = json.loads(line)
        except ValueError:
            continue
        for k, v in p.items():
            if k not in ("step", "epoch", "elapsed") and isinstance(v, (int, float)) and math.isfinite(v):
                out.setdefault(k, []).append((float(p["step"]), float(v)))
    return out


def _chart(title: str, series: dict[str, list[tuple[float, float]]]) -> str:
    series = {k: v for k, v in series.items() if len(v) >= 2}
    if not series:
        return ""
    W, H, P = 720, 220, 44
    xs = [x for v in series.values() for x, _ in v]
    ys = [y for v in series.values() for _, y in v]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if y1 - y0 < 1e-12:
        y0, y1 = y0 - 1, y1 + 1

    def px(x):
        return P + (x - x0) / ((x1 - x0) or 1) * (W - P - 10)

    def py(y):
        return H - 24 - (y - y0) / (y1 - y0) * (H - 40)

    parts = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{_e(title)}">',
             f'<rect x="{P}" y="16" width="{W - P - 10}" height="{H - 40}" fill="none" stroke="#ddd"/>']
    for t in (y0, (y0 + y1) / 2, y1):
        parts.append(f'<text x="{P - 4}" y="{py(t) + 4:.1f}" text-anchor="end" font-size="10" fill="#666">'
                     f'{t:.3g}</text>')
    parts.append(f'<text x="{P}" y="{H - 6}" font-size="10" fill="#666">paso {x0:.0f}</text>')
    parts.append(f'<text x="{W - 10}" y="{H - 6}" text-anchor="end" font-size="10" fill="#666">{x1:.0f}</text>')
    legend = []
    for i, (k, pts) in enumerate(series.items()):
        step = max(1, len(pts) // 600)
        pl = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in pts[::step])
        c = COLORS[i % len(COLORS)]
        parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.5" points="{pl}"/>')
        legend.append(f'<span><i style="background:{c}"></i>{_e(k.replace("_", " "))}</span>')
    parts.append("</svg>")
    return (f'<figure><figcaption>{_e(title)}</figcaption>{"".join(parts)}'
            f'<div class="legend">{"".join(legend)}</div></figure>')


def _table(rows: list[tuple[str, object]]) -> str:
    return "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_fmt(v)}</td></tr>" for k, v in rows) + "</table>"


def _splits(ev: dict) -> str:
    splits = ev.get("splits")
    if not isinstance(splits, dict) or not splits:
        return ""
    names = {"train": "entrenamiento", "val": "validación", "test": "prueba"}
    cols = sorted({k for s in splits.values() if isinstance(s, dict) for k in s})
    head = "".join(f"<th>{_e(c)}</th>" for c in cols)
    body = "".join(f"<tr><th>{_e(names.get(s, s))}</th>" + "".join(f"<td>{_fmt(v.get(c, ''))}</td>" for c in cols)
                   + "</tr>" for s, v in splits.items() if isinstance(v, dict))
    return f"<h2>Métricas por partición</h2><table class='grid'><tr><th></th>{head}</tr>{body}</table>"


def _confusion(ev: dict) -> str:
    m, classes = ev.get("confusion"), ev.get("classes") or []
    if not m or len(m) > 30:
        return ""
    labels = [str(c) for c in classes] if len(classes) == len(m) else [str(i) for i in range(len(m))]
    mx = max(max(r) for r in m) or 1
    rows = "".join("<tr><th>" + _e(labels[i]) + "</th>" + "".join(
        f'<td style="background:rgba(37,99,235,{v / mx:.2f});color:{"#fff" if v / mx > .5 else "#111"}">{v}</td>'
        for v in r) + "</tr>" for i, r in enumerate(m))
    head = "".join(f"<th>{_e(c)}</th>" for c in labels)
    return (f"<h2>Matriz de confusión <small>({_e(ev.get('eval_split', ''))}; filas = real, columnas = "
            f"predicho)</small></h2><table class='grid conf'><tr><th></th>{head}</tr>{rows}</table>")


def render(run: dict, run_dir: Path) -> str:
    ev = {}
    if (run_dir / "eval.json").is_file():
        try:
            ev = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
        except ValueError:
            ev = {}
    when = dt.datetime.fromtimestamp(run["created_at"]).strftime("%Y-%m-%d %H:%M")
    took = f"{run['ended_at'] - run['created_at']:.0f} s" if run.get("ended_at") else "—"
    info = [("Run", run["id"]), ("Tipo", KIND.get(run["kind"], run["kind"])), ("Estado", run["status"]),
            ("Dispositivo", run.get("device", "")), ("Creado", when), ("Duración", took)]
    summary = [(k, v) for k, v in (run.get("summary") or {}).items() if not isinstance(v, (dict, list))]
    m = _metrics(run_dir)
    losses = {k: v for k, v in m.items() if "loss" in k or k.endswith("_bpc") or k in ("recon", "val_recon")}
    scores = {k: v for k, v in m.items() if k.endswith(("_acc", "_r2", "accuracy")) or k in (
        "episode_return", "best", "mean", "worst")}
    seen = {k for k, _ in summary}
    scalar_ev = [(k, v) for k, v in ev.items()
                 if isinstance(v, (int, float, str)) and k not in ("type", "eval_split", *seen)]
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>ML Lab · {_e(KIND.get(run['kind'], run['kind']))} {_e(run['id'][:6])}</title>
<style>{STYLE}</style></head><body>
<h1>{_e(KIND.get(run['kind'], run['kind']))} <small>{_e(run['id'][:6])}</small></h1>
{_table(info)}
<h2>Resultado</h2>{_table(summary) if summary else '<p>—</p>'}
{_table(scalar_ev) if scalar_ev else ''}
{_splits(ev)}{_confusion(ev)}
{_chart('Pérdida', losses)}{_chart('Desempeño', scores)}
<h2>Configuración</h2><pre>{_e(json.dumps(run.get('config'), indent=2, ensure_ascii=False))}</pre>
<footer>Generado por ML Lab el {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}.</footer>
</body></html>"""
