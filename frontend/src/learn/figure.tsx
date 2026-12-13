import { useEffect, useRef, type ReactNode } from 'react'
import { useTheme, type Theme } from '../theme'

/** Shared pieces for Learn figures: a canvas drawn in logical units, a frame, and small plot helpers. */

/** A canvas W×H in logical units that scales with its container and the screen's pixel density.
 *  `draw` runs on mount, on theme change and whenever `deps` change. */
export function Plot({ w, h, draw, deps, label, onPointer, onLeave, className = 'plot' }: {
  w: number; h: number
  draw: (ctx: CanvasRenderingContext2D, t: Theme) => void
  deps: unknown[]
  label: string
  onPointer?: (x: number, y: number, kind: 'down' | 'move' | 'up') => void
  onLeave?: () => void
  className?: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const T = useTheme()
  const drawRef = useRef(draw)
  drawRef.current = draw

  useEffect(() => {
    const cv = ref.current!
    const paint = () => {
      const scale = (cv.clientWidth / w) * devicePixelRatio
      cv.width = Math.round(w * scale); cv.height = Math.round(h * scale)
      const ctx = cv.getContext('2d')!
      ctx.setTransform(scale, 0, 0, scale, 0, 0)
      ctx.clearRect(0, 0, w, h)
      drawRef.current(ctx, T)
    }
    paint()
    const ro = new ResizeObserver(paint)
    ro.observe(cv)
    return () => ro.disconnect()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [T, w, h, ...deps])

  const pos = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect()
    return [((e.clientX - r.left) / r.width) * w, ((e.clientY - r.top) / r.height) * h] as const
  }
  return (
    <canvas ref={ref} role="img" aria-label={label} className={className} onPointerLeave={onLeave} style={{ aspectRatio: `${w} / ${h}` }}
      onPointerDown={onPointer && ((e) => { (e.target as Element).setPointerCapture(e.pointerId); onPointer(...pos(e), 'down') })}
      onPointerMove={onPointer && ((e) => onPointer(...pos(e), e.buttons ? 'move' : 'up'))}
      onPointerUp={onPointer && ((e) => onPointer(...pos(e), 'up'))} />
  )
}

export function Figure({ children, caption, wide }: { children: ReactNode; caption?: ReactNode; wide?: boolean }) {
  return (
    <figure className={`lfig${wide ? ' wide' : ''}`}>
      {children}
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  )
}

/** Linear map from a data range to a pixel range. */
export function scale(d0: number, d1: number, p0: number, p1: number) {
  const f = (v: number) => p0 + ((v - d0) / (d1 - d0)) * (p1 - p0)
  f.inv = (p: number) => d0 + ((p - p0) / (p1 - p0)) * (d1 - d0)
  return f
}

/** Light axes with a few round ticks, drawn inside the box [x0, x1] × [y0, y1] (pixels). */
export function axes(ctx: CanvasRenderingContext2D, t: Theme, box: { x0: number; x1: number; y0: number; y1: number },
  xr: [number, number], yr: [number, number], xLabel: string, yLabel: string) {
  const sx = scale(xr[0], xr[1], box.x0, box.x1), sy = scale(yr[0], yr[1], box.y1, box.y0)
  ctx.save()
  ctx.font = '12px system-ui, sans-serif'
  ctx.fillStyle = t.muted
  ctx.strokeStyle = t.grid
  ctx.lineWidth = 1
  for (const v of ticks(xr[0], xr[1])) {
    ctx.beginPath(); ctx.moveTo(sx(v), box.y0); ctx.lineTo(sx(v), box.y1); ctx.stroke()
    ctx.textAlign = 'center'; ctx.fillText(fmtTick(v), sx(v), box.y1 + 14)
  }
  for (const v of ticks(yr[0], yr[1])) {
    ctx.beginPath(); ctx.moveTo(box.x0, sy(v)); ctx.lineTo(box.x1, sy(v)); ctx.stroke()
    ctx.textAlign = 'right'; ctx.fillText(fmtTick(v), box.x0 - 6, sy(v) + 4)
  }
  ctx.textAlign = 'center'
  ctx.font = '13px system-ui, sans-serif'; ctx.fillStyle = t.text
  ctx.fillText(xLabel, (box.x0 + box.x1) / 2, box.y1 + 31)
  ctx.save(); ctx.translate(box.x0 - 34, (box.y0 + box.y1) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(yLabel, 0, 0); ctx.restore()
  ctx.restore()
  return { sx, sy }
}

/** Only a horizontal axis, for plots whose height has no unit worth reading (densities, counts at a glance). */
export function xAxis(ctx: CanvasRenderingContext2D, t: Theme, box: { x0: number; x1: number; y0: number; y1: number },
  xr: [number, number], label: string) {
  const sx = scale(xr[0], xr[1], box.x0, box.x1)
  ctx.save()
  ctx.font = '12px system-ui, sans-serif'; ctx.fillStyle = t.muted; ctx.strokeStyle = t.grid; ctx.lineWidth = 1
  ctx.textAlign = 'center'
  for (const v of ticks(xr[0], xr[1])) {
    ctx.beginPath(); ctx.moveTo(sx(v), box.y0); ctx.lineTo(sx(v), box.y1); ctx.stroke()
    ctx.fillText(fmtTick(v), sx(v), box.y1 + 14)
  }
  ctx.strokeStyle = t.axis; ctx.beginPath(); ctx.moveTo(box.x0, box.y1); ctx.lineTo(box.x1, box.y1); ctx.stroke()
  ctx.font = '13px system-ui, sans-serif'; ctx.fillStyle = t.text
  ctx.fillText(label, (box.x0 + box.x1) / 2, box.y1 + 31)
  ctx.restore()
  return sx
}

function ticks(a: number, b: number): number[] {
  const span = b - a, raw = span / 5, mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= 6) ?? mag * 10
  const out: number[] = []
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10))
  return out
}
const fmtTick = (v: number) => {
  const a = Math.abs(v)
  if (a >= 1e6) return `${+(v / 1e6).toPrecision(3)}M`
  if (a >= 1e4) return `${+(v / 1e3).toPrecision(3)}k`
  return String(+v.toPrecision(3))
}

export function dot(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, fill: string, ring?: string) {
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = fill; ctx.fill()
  if (ring) { ctx.lineWidth = 2; ctx.strokeStyle = ring; ctx.stroke() }
}

export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

export const fmt = (v: number, d = 2) => (Math.abs(v) >= 1e4 ? v.toExponential(1) : v.toFixed(d))

/** A canvas as wide as its container and `ratio` times as tall, drawn in CSS pixels at the screen's density, so
 *  text and points keep their real size and stay sharp whatever the layout does. */
export function FitPlot({ ratio, draw, deps, label }: {
  ratio: number
  draw: (ctx: CanvasRenderingContext2D, t: Theme, w: number, h: number) => void
  deps: unknown[]
  label: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const T = useTheme()
  const drawRef = useRef(draw)
  drawRef.current = draw

  useEffect(() => {
    const cv = ref.current!
    let lastW = -1
    const paint = (force: boolean) => {
      const w = cv.clientWidth
      if (!w || (!force && w === lastW)) return
      lastW = w
      const h = Math.round(w * ratio)
      cv.style.height = `${h}px`
      cv.width = Math.round(w * devicePixelRatio); cv.height = Math.round(h * devicePixelRatio)
      const ctx = cv.getContext('2d')!
      ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
      ctx.clearRect(0, 0, w, h)
      drawRef.current(ctx, T, w, h)
    }
    paint(true)
    const ro = new ResizeObserver(() => paint(false))
    ro.observe(cv)
    return () => ro.disconnect()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [T, ratio, ...deps])

  return <canvas ref={ref} role="img" aria-label={label} className="fit-plot" />
}

/** A data range widened a little on both sides, so points never sit on the frame. */
export function padRange(lo: number, hi: number, frac = 0.05): [number, number] {
  if (lo === hi) return [lo - 1, hi + 1]
  const p = (hi - lo) * frac
  return [lo - p, hi + p]
}

/** A seeded random generator, so figures show the same "random" data on every visit. */
export function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** A normally distributed number from a uniform generator (Box-Muller). */
export function gauss(r: () => number) {
  return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r())
}

/** A log-scale slider: position 0..1000 maps to [lo, hi]. */
export function LogSlider({ label, value, lo, hi, onChange, digits = 3 }: {
  label: string; value: number; lo: number; hi: number; onChange: (v: number) => void; digits?: number
}) {
  const pos = Math.round((Math.log(value / lo) / Math.log(hi / lo)) * 1000)
  return (
    <label className="lfig-slider">
      <span>{label}</span>
      <input type="range" min={0} max={1000} value={pos}
        onChange={(e) => onChange(+(lo * (hi / lo) ** (Number(e.target.value) / 1000)).toPrecision(2))} />
      <output>{digits > 0 ? value.toFixed(digits).replace(/0+$/, '').replace(/\.$/, '') : value.toFixed(0)}</output>
    </label>
  )
}

/** A plain slider with its label and current value. */
export function Slider({ label, value, min, max, step, onChange, show }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; show?: (v: number) => string
}) {
  return (
    <label className="lfig-slider">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      <output>{show ? show(value) : String(value)}</output>
    </label>
  )
}

/** Small facts under a figure, each with its name, instead of a line of numbers joined by dots. */
export function Readout({ items }: { items: [string, string][] }) {
  return (
    <dl className="lfig-readout">
      {items.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
    </dl>
  )
}

/** Least squares in a well-conditioned way: solves (AᵀA + λI) c = Aᵀy by Gaussian elimination with pivoting. */
export function leastSquares(A: number[][], y: number[], lambda = 0): number[] {
  const k = A[0].length
  const M = Array.from({ length: k }, (_, i) => Array.from({ length: k + 1 }, (_, j) => {
    if (j === k) return A.reduce((s, row, r) => s + row[i] * y[r], 0)
    return A.reduce((s, row) => s + row[i] * row[j], 0) + (i === j ? lambda : 0)
  }))
  for (let c = 0; c < k; c++) {
    let p = c
    for (let r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r
    ;[M[c], M[p]] = [M[p], M[c]]
    const d = M[c][c] || 1e-12
    for (let r = 0; r < k; r++) {
      if (r === c) continue
      const f = M[r][c] / d
      for (let j = c; j <= k; j++) M[r][j] -= f * M[c][j]
    }
  }
  return M.map((row, i) => row[k] / (M[i][i] || 1e-12))
}
