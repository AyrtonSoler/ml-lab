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

export function ClassicView({ points, boundary, clusters, overlay, embedding }: {
  points: PointsMsg | null; boundary: BoundaryMsg | null; clusters: ClustersMsg | null
  overlay: OverlayMsg | null; embedding: EmbeddingMsg | null
}) {
  const T = useTheme()
  const canvas = useRef<HTMLCanvasElement>(null)
  const off = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const ctx = canvas.current!.getContext('2d')!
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

  return (
    <figure className="panel-figure">
      <canvas ref={canvas} width={SIZE} height={SIZE} className="square" />
      <figcaption>{caption(points, boundary, clusters, overlay, embedding)}</figcaption>
      {!embedding && clusters && <Legend classes={clusterNames(clusters)} offset={clusters.labels.includes(-1) ? -1 : 0} />}
      {!embedding && !clusters && points?.task === 'classification' && points.classes && <Legend classes={points.classes} />}
      {embedding?.task === 'classification' && embedding.classes && <Legend classes={embedding.classes} />}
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

function caption(p: PointsMsg | null, b: BoundaryMsg | null, c: ClustersMsg | null, o: OverlayMsg | null,
  e: EmbeddingMsg | null): string {
  if (e) return `${e.method}${e.step > 1 ? ` · iteración ${e.step}` : ''} · color = ${e.labels ? 'etiqueta real' : 'sin etiqueta'}`
  if (!p) return 'Esperando datos…'
  const parts: string[] = []
  if (p.mode === 'exact') parts.push(`${p.features[0]} vs ${p.features[1]}`)
  if (p.mode === 'pca' && p.explained) {
    parts.push(`PCA: PC1 ${(100 * p.explained[0]).toFixed(0)} %, PC2 ${(100 * p.explained[1]).toFixed(0)} % de la varianza`)
    if (b?.cls) parts.push('la frontera es un corte del espacio original por ese plano')
    if (b?.value) parts.push('el fondo es la predicción sobre ese plano')
  }
  if (p.mode === 'curve') parts.push(`${p.features[0]} → predicción`)
  if (b?.label) parts.push(b.label)
  if (c?.centers) parts.push('✕ = centroides · color = cluster asignado')
  if (o) parts.push(`○ = ${o.label} (${o.points.length})`)
  if (!c) parts.push('○ hueco = validación')
  return parts.join(' · ')
}

function clusterNames(c: ClustersMsg): string[] {
  const ids = [...new Set(c.labels)].sort((a, b) => a - b)
  return ids.map((k) => (k === -1 ? 'ruido' : `cluster ${k}`))
}

function Legend({ classes, offset = 0 }: { classes: string[]; offset?: number }) {
  return (
    <div className="legend">
      {classes.slice(0, 12).map((c, i) => (
        <span key={c}><i style={{ background: rgb(classColor(i + offset)) }} />{c}</span>
      ))}
    </div>
  )
}
