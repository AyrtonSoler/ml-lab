import { useEffect, useRef } from 'react'
import { classColor, rgb, viridis } from './palette'
import { col, hexToRgb, useTheme } from '../theme'

// 2D view of a classic run: decision regions / regression heatmap / 1D curve, the data points, clusters with
// their centroids, support vectors, or an embedding (PCA, t-SNE, UMAP). Everything is drawn on one canvas.

export interface PointsMsg {
  mode: 'exact' | 'pca' | 'curve'
  bounds: [number, number, number, number]
  axes: string[] | null
  explained: number[] | null
  task: string
  classes: string[] | null
  features: string[]
  points: { split: string; x: number[]; y: number[]; label: number[] | null }[]
}
export interface BoundaryMsg {
  step: number; label: string; size?: number; cls?: number[]; conf?: number[]
  value?: number[]; vmin?: number; vmax?: number; curve?: { x: number[]; y: number[] }
}
export interface ClustersMsg { step: number; x: number[]; y: number[]; labels: number[]; centers?: number[][] }
export interface OverlayMsg { label: string; points: number[][] }
export interface EmbeddingMsg {
  step: number; method: string; x: number[]; y: number[]; labels: number[] | null; task: string
  classes: string[] | null
}

const SIZE = 420
const DPR = 2 // drawn at twice the size so it stays sharp when the figure grows

export function ClassicView({ points, boundary, clusters, overlay, embedding, bare = false }: {
  points: PointsMsg | null; boundary: BoundaryMsg | null; clusters: ClustersMsg | null
  overlay: OverlayMsg | null; embedding: EmbeddingMsg | null
  /** only the picture, for small multiples that share one key */
  bare?: boolean
}) {
  const T = useTheme()
  const canvas = useRef<HTMLCanvasElement>(null)
  const off = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const ctx = canvas.current!.getContext('2d')!
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0)
    ctx.fillStyle = col('canvas')
    ctx.fillRect(0, 0, SIZE, SIZE)

    if (embedding) {
      drawEmbedding(ctx, embedding)
      return
    }
    if (!points) return
    const [x0, x1, y0, y1] = points.bounds
    const px = (x: number) => ((x - x0) / (x1 - x0 || 1)) * SIZE
    const py = (y: number) => SIZE - ((y - y0) / (y1 - y0 || 1)) * SIZE

    // Target range (regression) for a shared color scale between points and heatmap.
    let tmin = Infinity, tmax = -Infinity
    if (points.task === 'regression') {
      for (const s of points.points) for (const v of s.label ?? []) { tmin = Math.min(tmin, v); tmax = Math.max(tmax, v) }
      if (boundary?.vmin !== undefined) { tmin = Math.min(tmin, boundary.vmin); tmax = Math.max(tmax, boundary.vmax!) }
    }
    const norm = (v: number) => (v - tmin) / (tmax - tmin || 1)

    // ---- background: regions or heatmap
    if (boundary?.size && (boundary.cls || boundary.value)) {
      const n = boundary.size
      off.current ??= document.createElement('canvas')
      const g = off.current
      g.width = n; g.height = n
      const gctx = g.getContext('2d')!
      const img = gctx.createImageData(n, n)
      const bgc = hexToRgb(T.canvas)
      for (let i = 0; i < n * n; i++) {
        let c: [number, number, number]
        let a = 1
        if (boundary.cls) {
          c = classColor(boundary.cls[i])
          a = 0.25 + 0.75 * (boundary.conf![i] / 255)
        } else {
          const raw = boundary.vmin! + (boundary.value![i] / 255) * (boundary.vmax! - boundary.vmin!)
          c = viridis(norm(raw))
        }
        img.data[i * 4] = c[0] * a + bgc[0] * (1 - a)
        img.data[i * 4 + 1] = c[1] * a + bgc[1] * (1 - a)
        img.data[i * 4 + 2] = c[2] * a + bgc[2] * (1 - a)
        img.data[i * 4 + 3] = 255
      }
      gctx.putImageData(img, 0, 0)
      ctx.globalAlpha = T.dark ? 0.5 : 0.35
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(g, 0, 0, SIZE, SIZE)
      ctx.globalAlpha = 1
    }

    // ---- data points (or cluster assignment)
    if (clusters) {
      for (let i = 0; i < clusters.x.length; i++) {
        dot(ctx, px(clusters.x[i]), py(clusters.y[i]), rgb(classColor(clusters.labels[i])), 2.4)
      }
      for (const [cx, cy] of clusters.centers ?? []) cross(ctx, px(cx), py(cy))
    } else {
      for (const s of points.points) {
        const hollow = s.split !== 'train'
        for (let i = 0; i < s.x.length; i++) {
          const lab = s.label?.[i]
          const color = lab === undefined || lab === null ? col('axis')
            : points.task === 'classification' ? rgb(classColor(lab)) : rgb(viridis(norm(lab)))
          dot(ctx, px(s.x[i]), py(s.y[i]), color, 2.6, hollow)
        }
      }
    }

    // ---- 1D regression curve
    if (boundary?.curve) {
      ctx.beginPath()
      boundary.curve.x.forEach((x, i) => {
        const X = px(x), Y = py(boundary.curve!.y[i])
        if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y)
      })
      ctx.strokeStyle = col('warn')
      ctx.lineWidth = 2.5
      ctx.stroke()
    }

    // ---- support vectors
    if (overlay) {
      ctx.strokeStyle = col('text')
      ctx.lineWidth = 1.2
      for (const [x, y] of overlay.points) {
        ctx.beginPath(); ctx.arc(px(x), py(y), 5, 0, Math.PI * 2); ctx.stroke()
      }
    }
  }, [T, points, boundary, clusters, overlay, embedding])

  const classes = embedding?.task === 'classification' ? embedding.classes
    : !clusters && points?.task === 'classification' ? points.classes : null
  const status = embedding ? (embedding.step > 1 ? `Iteration ${embedding.step}` : null) : boundary?.label ? cap(boundary.label) : null
  return (
    <figure className="plot-figure">
      <canvas ref={canvas} width={SIZE * DPR} height={SIZE * DPR} className="plot-square" role="img"
        aria-label="The data on a plane, colored by class or value, with the model's predictions behind it" />
      {!bare && <figcaption className="plot-key">
        {status && <p className="key-status">{status}</p>}
        {(classes || clusters) && (
          <ul className="key-list">
            {(classes ?? clusterNames(clusters!)).slice(0, 12).map((c, i) => (
              <li key={c}><i className="swatch" style={{ background: rgb(classColor(i + (!classes && clusters!.labels.includes(-1) ? -1 : 0))) }} />{c}</li>
            ))}
          </ul>
        )}
        {points && !clusters && !embedding && (
          <ul className="key-list">
            <li><i className="swatch" style={{ background: col('muted') }} />training rows</li>
            <li><i className="swatch ring" />validation rows</li>
          </ul>
        )}
        {points?.task === 'regression' && (() => {
          const r = targetRange(points, boundary)
          if (!r) return null
          const stops = Array.from({ length: 9 }, (_, i) => `${rgb(viridis(i / 8))} ${(i / 8) * 100}%`).join(', ')
          return (
            <div className="key-ramp">
              <span className="key-ramp-title">Value</span>
              <i style={{ background: `linear-gradient(to right, ${stops})` }} />
              <span className="key-ramp-ends"><span>{fmtVal(r[0])}</span><span>{fmtVal(r[1])}</span></span>
            </div>
          )
        })()}
        <ul className="key-notes">
          {notes(points, boundary, clusters, overlay, embedding).map((n) => <li key={n}>{n}</li>)}
        </ul>
      </figcaption>}
    </figure>
  )
}

function drawEmbedding(ctx: CanvasRenderingContext2D, e: EmbeddingMsg) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity
  for (let i = 0; i < e.x.length; i++) {
    x0 = Math.min(x0, e.x[i]); x1 = Math.max(x1, e.x[i]); y0 = Math.min(y0, e.y[i]); y1 = Math.max(y1, e.y[i])
  }
  const pad = 0.06
  const sx = (x1 - x0) || 1, sy = (y1 - y0) || 1
  const px = (x: number) => (pad + (1 - 2 * pad) * (x - x0) / sx) * SIZE
  const py = (y: number) => SIZE - (pad + (1 - 2 * pad) * (y - y0) / sy) * SIZE
  let lmin = Infinity, lmax = -Infinity
  if (e.labels && e.task === 'regression') for (const v of e.labels) { lmin = Math.min(lmin, v); lmax = Math.max(lmax, v) }
  for (let i = 0; i < e.x.length; i++) {
    const lab = e.labels?.[i]
    const color = lab === undefined || lab === null ? col('axis')
      : e.task === 'classification' ? rgb(classColor(lab)) : rgb(viridis((lab - lmin) / (lmax - lmin || 1)))
    dot(ctx, px(e.x[i]), py(e.y[i]), color, 2.2)
  }
}

function dot(ctx: CanvasRenderingContext2D, x: number, y: number, color: string, r: number, hollow = false) {
  ctx.beginPath()
  ctx.arc(x, y, r, 0, Math.PI * 2)
  if (hollow) {
    ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.stroke()
  } else {
    ctx.fillStyle = color; ctx.fill()
    ctx.strokeStyle = 'rgba(0,0,0,0.55)'; ctx.lineWidth = 0.7; ctx.stroke()
  }
}

function cross(ctx: CanvasRenderingContext2D, x: number, y: number) {
  ctx.strokeStyle = col('canvas'); ctx.lineWidth = 5
  ctx.beginPath(); ctx.moveTo(x - 7, y - 7); ctx.lineTo(x + 7, y + 7); ctx.moveTo(x + 7, y - 7); ctx.lineTo(x - 7, y + 7); ctx.stroke()
  ctx.strokeStyle = col('text'); ctx.lineWidth = 2.5
  ctx.beginPath(); ctx.moveTo(x - 7, y - 7); ctx.lineTo(x + 7, y + 7); ctx.moveTo(x + 7, y - 7); ctx.lineTo(x - 7, y + 7); ctx.stroke()
}

const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1)
const pct = (v: number) => `${Math.round(100 * v)}%`

/** What the figure shows, one short sentence per line. */
/** The value range shared by the regression points and the heatmap, or null when there is nothing to show. */
function targetRange(p: PointsMsg, b: BoundaryMsg | null): [number, number] | null {
  let lo = Infinity, hi = -Infinity
  for (const s of p.points) for (const v of s.label ?? []) { lo = Math.min(lo, v); hi = Math.max(hi, v) }
  if (b?.vmin !== undefined) { lo = Math.min(lo, b.vmin); hi = Math.max(hi, b.vmax!) }
  return Number.isFinite(lo) && hi > lo ? [lo, hi] : null
}

const fmtVal = (v: number) => (Math.abs(v) >= 1e4 ? `${+(v / 1e3).toPrecision(3)}k` : String(+v.toPrecision(3)))

function notes(p: PointsMsg | null, b: BoundaryMsg | null, c: ClustersMsg | null, o: OverlayMsg | null,
  e: EmbeddingMsg | null): string[] {
  if (e) return [`A ${e.method} map of the data. Points that are close here are similar in the original columns.`,
    e.labels ? 'Color is the true label.' : 'The points have no label.']
  if (!p) return ['Waiting for data…']
  const out: string[] = []
  if (p.mode === 'exact') out.push(`Horizontal axis: ${p.features[0]}. Vertical axis: ${p.features[1]}.`)
  if (p.mode === 'pca' && p.explained) {
    out.push(`The data has more than two columns, so it is shown along its two main directions (PCA). They hold
      ${pct(p.explained[0] + p.explained[1])} of its spread.`)
  }
  if (p.mode === 'curve') out.push(`Horizontal axis: ${p.features[0]}. The line is the model's prediction.`)
  if (b?.cls) out.push('The background is the class the model predicts there. Stronger color means more confident.')
  if (b?.value) out.push('The background is the value the model predicts there.')
  if (c?.centers) out.push('Crosses mark the centers of the clusters.')
  if (o) out.push(`The larger rings mark the ${o.label} (${o.points.length}).`)
  return out
}

function clusterNames(c: ClustersMsg): string[] {
  const ids = [...new Set(c.labels)].sort((a, b) => a - b)
  return ids.map((k) => (k === -1 ? 'noise' : `cluster ${k}`))
}
