import { useEffect, useRef } from 'react'
import type { InferRow } from '../api'
import { LAYER_INFO, fmtParams, fmtShape } from './LayerEditor'
import { viridis } from './palette'
import { col } from '../theme'

/* ---------------------------------------------------------------------------------------------- types */
export interface Hist { min: number; max: number; counts: number[] }
export interface LayerStat {
  path: string; kind: string; shape: number[]; w: Hist; g: Hist | null; w_norm: number; g_norm: number; update_ratio: number
}
export interface LayersMsg {
  step: number; epoch: number; layers: LayerStat[]
  activations: Record<string, { dead: number; mean: number; std: number; saturated?: number }>
}
export interface InspectMsg {
  step: number; layer: number; shape: number[]
  maps?: string[]; map_hw?: number[]; channels?: number
  matrix?: string; matrix_hw?: number[]; units?: number
}
export interface FiltersMsg { step: number; k: number; channels: number; filters: string[]; total: number }
export interface ProbeMsg { shape: number[]; labels: number[]; pixels: string[]; classes: string[] | null }
export interface SamplesMsg { step: number; pred: number[]; conf: number[] }

/* ---------------------------------------------------------------------------------------------- pixels */
const decode = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))

// Raw uint8 image (h, w, c) drawn on a canvas; single-channel data can be mapped through viridis.
export function Pixels({ b64, h, w, c = 1, size = 56, colormap = false, title }: {
  b64: string; h: number; w: number; c?: number; size?: number; colormap?: boolean; title?: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const raw = decode(b64)
    const ctx = ref.current!.getContext('2d')!
    const img = ctx.createImageData(w, h)
    for (let i = 0; i < w * h; i++) {
      let r: number, g: number, b: number
      if (c === 3) { r = raw[i * 3]; g = raw[i * 3 + 1]; b = raw[i * 3 + 2] } else if (colormap) {
        ;[r, g, b] = viridis(raw[i * c] / 255)
      } else { r = g = b = raw[i * c] }
      img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [b64, h, w, c, colormap])
  return <canvas ref={ref} width={w} height={h} title={title} role="img" aria-label={title ?? `A ${h} × ${w} image`} className="pix" style={{ width: size, height: size * h / w }} />
}

/* ---------------------------------------------------------------------------------------------- architecture */
// One box per top-level layer, height ~ log(size of its output). Live tints: red = dead units, yellow = saturated.
export function ArchView({ rows, input, stats, selected, onSelect }: {
  rows: InferRow[]; input: number[]; stats: LayersMsg | null; selected: number | null
  onSelect: (layer: number) => void
}) {
  const sizes = [input, ...rows.map((r) => r.shape)].map((s) => s.reduce((a, b) => a * b, 1))
  const maxLog = Math.max(...sizes.map((s) => Math.log10(s + 1)))
  const h = (s: number) => 24 + 96 * Math.log10(s + 1) / (maxLog || 1)
  return (
    <div className="arch">
      <div className="arch-block input" style={{ height: h(sizes[0]) }} title="input">
        <span>input</span><small>{fmtShape(input)}</small>
      </div>
      {rows.map((r, i) => {
        const n = i + 1
        const a = stats?.activations[r.path]
        const info = LAYER_INFO[r.type] ?? LAYER_INFO.head
        const dead = a?.dead ?? 0
        const sat = a?.saturated ?? 0
        const isHead = r.type === 'head'
        return (
          <button key={r.path} className={`arch-block${selected === n ? ' sel' : ''}`} disabled={isHead}
            style={{ height: h(sizes[i + 1]), borderColor: col(info.color) }}
            onClick={() => onSelect(n)}
            title={`${info.name} → ${fmtShape(r.shape)} · ${fmtParams(r.params)} parameters${a ? `\ndead ${(100 * dead).toFixed(0)}%` : ''}${a?.saturated !== undefined ? ` · saturated ${(100 * sat).toFixed(0)}%` : ''}`}>
            {dead > 0.01 && <i className="tint dead" style={{ height: `${100 * dead}%` }} />}
            {sat > 0.01 && <i className="tint sat" style={{ height: `${100 * sat}%` }} />}
            <span>{isHead ? 'output' : `${r.path} ${info.name.split(' ')[0].toLowerCase()}`}</span>
            <small>{fmtShape(r.shape)}</small>
          </button>
        )
      })}
    </div>
  )
}

/* ---------------------------------------------------------------------------------------------- layer stats */
function MiniHist({ h, color }: { h: Hist | null; color: string }) {
  if (!h) return <div className="muted small">—</div>
  const max = Math.max(1, ...h.counts)
  return (
    <div>
      <div className="hist-bars tall">
        {h.counts.map((c, i) => <span key={i} style={{ height: `${(100 * c) / max}%`, background: color }} />)}
      </div>
      <div className="muted small spread"><span>{h.min.toPrecision(2)}</span><span>{h.max.toPrecision(2)}</span></div>
    </div>
  )
}

export function GradientFlow({ stats }: { stats: LayersMsg | null }) {
  if (!stats) return <p className="card-sub">Per-layer statistics show up once training starts.</p>
  const vals = stats.layers.map((l) => l.g_norm).filter((v) => v > 0)
  const lo = Math.log10(Math.min(...vals, 1e-8)), hi = Math.log10(Math.max(...vals, 1e-8))
  const pos = (v: number) => v > 0 ? (Math.log10(v) - lo) / ((hi - lo) || 1) : 0
  return (
    <div className="gradflow">
      <p className="card-sub">How strong the gradient is in each layer, on a log scale. If it shrinks a lot toward the input,
        the gradient is vanishing. If it grows, it is exploding.</p>
      {stats.layers.map((l) => (
        <div key={l.path} className="imp-row" title={`‖∇W‖ = ${l.g_norm.toExponential(2)}, ‖W‖ = ${l.w_norm.toFixed(2)}, update/weight = ${l.update_ratio.toExponential(1)}`}>
          <span className="imp-name">{l.path === 'output' ? 'Output' : `Layer ${l.path}`}</span>
          <span className="imp-bar"><i style={{ width: `${8 + 92 * pos(l.g_norm)}%` }} /></span>
          <span className="imp-val">{l.g_norm.toExponential(1)}</span>
        </div>
      ))}
    </div>
  )
}

export function LayerDetail({ stats, path }: { stats: LayersMsg | null; path: string | null }) {
  const l = stats?.layers.find((x) => x.path === path)
  const a = path ? stats?.activations[path] : undefined
  if (!stats || !path) return <p className="card-sub">Click a layer in the diagram above to see its weights, its gradients and how
    many of its neurons are dead.</p>
  return (
    <div className="layer-detail">
      {l ? (
        <div className="grid2">
          <div><h4>Weights <span className="muted">{fmtShape(l.shape)}</span></h4><MiniHist h={l.w} color={col('c1')} /></div>
          <div><h4>Gradients</h4><MiniHist h={l.g} color={col('c8')} /></div>
        </div>
      ) : <p className="muted small">This layer has no weights.</p>}
      <table className="metrics wide">
        <tbody>
          {l && <tr><td>Weight size ‖W‖</td><td>{l.w_norm.toFixed(3)}</td></tr>}
          {l && <tr><td>Gradient size ‖∇W‖</td><td>{l.g_norm.toExponential(2)}</td></tr>}
          {l && <tr><td title="lr·‖∇W‖ / ‖W‖, how much the layer changes per step">Update / weight (healthy near 1e-3)</td><td>{l.update_ratio.toExponential(1)}</td></tr>}
          {a && <tr><td title="Units (or channels) that stay at zero for every example in the batch">Dead neurons</td><td>{(100 * a.dead).toFixed(1)} %</td></tr>}
          {a?.saturated !== undefined && <tr><td title="Values on the flat part of tanh or sigmoid, where almost no gradient gets through">Saturated</td><td>{(100 * a.saturated).toFixed(1)} %</td></tr>}
          {a && <tr><td>Mean activation ± std</td><td>{a.mean.toFixed(3)} ± {a.std.toFixed(3)}</td></tr>}
        </tbody>
      </table>
    </div>
  )
}

/* ---------------------------------------------------------------------------------------------- inspection */
export function InspectView({ msg, probe, onPick }: { msg: InspectMsg | null; probe: ProbeMsg | null; onPick?: () => void }) {
  if (!msg) return <p className="muted small">Pick a layer to see what it outputs for one validation example.</p>
  if (msg.maps && msg.map_hw) {
    const [h, w] = msg.map_hw
    return (
      <div>
        <div className="maps-row">
          {probe && <figure><Pixels b64={probe.pixels[0]} h={probe.shape[0]} w={probe.shape[1]} c={probe.shape[2]} size={84} /><figcaption className="muted small">input</figcaption></figure>}
          <div className="maps">
            {msg.maps.map((m, i) => <Pixels key={i} b64={m} h={h} w={w} size={Math.max(40, Math.min(84, 640 / Math.sqrt(msg.maps!.length)))} colormap title={`canal ${i + 1}`} />)}
          </div>
        </div>
        <p className="muted small" onClick={onPick}>
          Layer {msg.layer}: {msg.maps.length} of {msg.channels} activation maps ({h}×{w}). Each map shows where that channel
          finds its pattern. Bright means a high activation.
        </p>
      </div>
    )
  }
  if (msg.matrix && msg.matrix_hw) {
    const [rows, cols] = msg.matrix_hw
    return (
      <div>
        <Pixels b64={msg.matrix} h={rows} w={cols} size={Math.min(900, cols * 7)} colormap />
        <p className="muted small">Layer {msg.layer}: activations of {rows} examples (rows) × {cols} of {msg.units} neurons (columns).
          A column that stays dark is a neuron that never fires.</p>
      </div>
    )
  }
  return null
}

export function FiltersView({ msg }: { msg: FiltersMsg | null }) {
  if (!msg) return null
  return (
    <div>
      <div className="maps">
        {msg.filters.map((f, i) => <Pixels key={i} b64={f} h={msg.k} w={msg.k} c={msg.channels} size={36} title={`filter ${i + 1}`} />)}
      </div>
      <p className="muted small">{msg.filters.length} of {msg.total} filters in the first convolution ({msg.k}×{msg.k}). Gray is 0, light and dark
        are positive and negative weights. During training they turn from noise into edge and color detectors.</p>
    </div>
  )
}

export function SamplesView({ probe, samples }: { probe: ProbeMsg | null; samples: SamplesMsg | null }) {
  if (!probe) return null
  const [h, w, c] = probe.shape
  const name = (k: number) => probe.classes?.[k] ?? String(k)
  return (
    <div className="samples">
      {probe.pixels.map((p, i) => {
        const pred = samples?.pred[i]
        const ok = pred !== undefined && pred === probe.labels[i]
        return (
          <figure key={i} className={pred === undefined ? '' : ok ? 'ok' : 'bad'}>
            <Pixels b64={p} h={h} w={w} c={c} size={72} />
            <figcaption>
              {pred === undefined ? name(probe.labels[i]) : <>{name(pred)} <small>{Math.round(100 * (samples!.conf[i]))}%</small></>}
            </figcaption>
          </figure>
        )
      })}
    </div>
  )
}

export function Mistakes({ m, classes }: { m: { shape: number[]; pixels: string[]; label: number[]; pred: number[]; conf: number[]; total_wrong: number; total: number }; classes: string[] | null }) {
  const [h, w, c] = m.shape
  const name = (k: number) => classes?.[k] ?? String(k)
  return (
    <div className="card">
      <h3>Most confident mistakes ({m.total_wrong} of {m.total} misclassified)</h3>
      <div className="samples">
        {m.pixels.map((p, i) => (
          <figure key={i} className="bad" title={`actual: ${name(m.label[i])} · predicted: ${name(m.pred[i])} (${Math.round(100 * m.conf[i])} %)`}>
            <Pixels b64={p} h={h} w={w} c={c} size={72} />
            <figcaption>{name(m.pred[i])} <small>≠ {name(m.label[i])}</small></figcaption>
          </figure>
        ))}
      </div>
    </div>
  )
}
