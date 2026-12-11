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
  ctx.font = '11px system-ui, sans-serif'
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
  ctx.fillText(xLabel, (box.x0 + box.x1) / 2, box.y1 + 30)
  ctx.save(); ctx.translate(box.x0 - 34, (box.y0 + box.y1) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(yLabel, 0, 0); ctx.restore()
  ctx.restore()
  return { sx, sy }
}

/** Only a horizontal axis, for plots whose height has no unit worth reading (densities, counts at a glance). */
export function xAxis(ctx: CanvasRenderingContext2D, t: Theme, box: { x0: number; x1: number; y0: number; y1: number },
  xr: [number, number], label: string) {
  const sx = scale(xr[0], xr[1], box.x0, box.x1)
  ctx.save()
  ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = t.muted; ctx.strokeStyle = t.grid; ctx.lineWidth = 1
  ctx.textAlign = 'center'
  for (const v of ticks(xr[0], xr[1])) {
    ctx.beginPath(); ctx.moveTo(sx(v), box.y0); ctx.lineTo(sx(v), box.y1); ctx.stroke()
    ctx.fillText(fmtTick(v), sx(v), box.y1 + 14)
  }
  ctx.strokeStyle = t.axis; ctx.beginPath(); ctx.moveTo(box.x0, box.y1); ctx.lineTo(box.x1, box.y1); ctx.stroke()
  ctx.font = '12px system-ui, sans-serif'; ctx.fillStyle = t.text
  ctx.fillText(label, (box.x0 + box.x1) / 2, box.y1 + 30)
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
