import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { fmt } from './DataTable'
import { classPalette, rgb } from './palette'
import { col, colA, useTheme } from '../theme'
import { useWidth } from './SeqViews'

const PAD = 66

// Continuous color ramp (dark blue -> teal -> yellow).
function ramp(t: number): string {
  const stops = [[49, 54, 149], [33, 145, 140], [253, 231, 37]]
  const s = Math.min(1, Math.max(0, t)) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(s))
  const f = s - i
  const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f))
  return `rgba(${c[0]},${c[1]},${c[2]},0.8)`
}

export function Scatter({ id, numeric, all, defaultColor, prefer }: {
  id: string; numeric: string[]; all: string[]; defaultColor?: string | null; prefer?: string[]
}) {
  const T = useTheme()
  const start = prefer && prefer.length >= 2 ? prefer : numeric
  const [x, setX] = useState(start[0] ?? '')
  const [y, setY] = useState(start[1] ?? start[0] ?? '')
  const [color, setColor] = useState(defaultColor ?? '')
  const [data, setData] = useState<Awaited<ReturnType<typeof api.scatter>> | null>(null)
  const [error, setError] = useState<string | null>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [wrap, width] = useWidth<HTMLDivElement>()
  const W = Math.max(280, Math.min(520, width)), H = Math.round(W * 0.82)

  useEffect(() => {
    if (!x || !y) return
    setError(null)
    api.scatter(id, x, y, color || undefined).then(setData).catch((e) => setError(String(e.message ?? e)))
  }, [id, x, y, color])

  useEffect(() => {
    const cv = canvas.current
    const ctx = cv?.getContext('2d')
    if (!cv || !ctx) return
    const dpr = window.devicePixelRatio || 1
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, W, H)
    if (!data) return
    const xs = data.x.filter((v): v is number => v !== null)
    const ys = data.y.filter((v): v is number => v !== null)
    if (!xs.length) return
    const [x0, x1] = [Math.min(...xs), Math.max(...xs)]
    const [y0, y1] = [Math.min(...ys), Math.max(...ys)]
    const sx = (v: number) => PAD + 6 + ((v - x0) / (x1 - x0 || 1)) * (W - PAD - 24)
    const sy = (v: number) => H - PAD - 6 - ((v - y0) / (y1 - y0 || 1)) * (H - PAD - 24)

    ctx.strokeStyle = col('grid')
    ctx.fillStyle = col('muted')
    ctx.font = '12px system-ui'
    for (let k = 0; k <= 4; k++) {
      const vx = x0 + ((x1 - x0) * k) / 4
      const vy = y0 + ((y1 - y0) * k) / 4
      ctx.beginPath(); ctx.moveTo(sx(vx), H - PAD); ctx.lineTo(sx(vx), 12); ctx.globalAlpha = 0.35; ctx.stroke(); ctx.globalAlpha = 1
      ctx.textAlign = 'center'; ctx.fillText(fmt(+vx.toPrecision(3)), sx(vx), H - PAD + 17)
      ctx.beginPath(); ctx.moveTo(PAD, sy(vy)); ctx.lineTo(W - 12, sy(vy)); ctx.globalAlpha = 0.35; ctx.stroke(); ctx.globalAlpha = 1
      ctx.textAlign = 'right'; ctx.fillText(fmt(+vy.toPrecision(3)), PAD - 6, sy(vy) + 4)
    }
    ctx.font = '13px system-ui'; ctx.fillStyle = col('text'); ctx.textAlign = 'center'
    ctx.fillText(x, (PAD + W - 12) / 2, H - 10)
    ctx.save(); ctx.translate(13, (12 + H - PAD) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(y, 0, 0); ctx.restore()
    ctx.textAlign = 'left'

    const cc = data.color
    let cmin = 0, cmax = 1
    if (cc?.kind === 'continuous') {
      const v = cc.values.filter((c): c is number => c !== null)
      cmin = Math.min(...v); cmax = Math.max(...v)
    }
    const r = data.x.length > 3000 ? 1.8 : 3
    for (let i = 0; i < data.x.length; i++) {
      const px = data.x[i], py = data.y[i]
      if (px === null || py === null) continue
      if (!cc) ctx.fillStyle = colA(1, 0.7)
      else if (cc.kind === 'categorical') ctx.fillStyle = cc.values[i] < 0 ? col('axis') : rgb(classPalette()[cc.values[i] % classPalette().length], 0.8)
      else ctx.fillStyle = cc.values[i] === null ? col('axis') : ramp(((cc.values[i] as number) - cmin) / (cmax - cmin || 1))
      ctx.beginPath(); ctx.arc(sx(px), sy(py), r, 0, Math.PI * 2); ctx.fill()
    }
  }, [T, data, W, H, x, y])

  return (
    <div className="scatter" ref={wrap}>
      <div className="row-controls">
        <label>Across<select value={x} onChange={(e) => setX(e.target.value)}>{numeric.map((c) => <option key={c}>{c}</option>)}</select></label>
        <label>Up<select value={y} onChange={(e) => setY(e.target.value)}>{numeric.map((c) => <option key={c}>{c}</option>)}</select></label>
        <label>Color<select value={color} onChange={(e) => setColor(e.target.value)}>
          <option value="">no color</option>{all.map((c) => <option key={c}>{c}</option>)}
        </select></label>
      </div>
      {error && <p className="error">{error}</p>}
      <canvas ref={canvas} style={{ width: W, height: H, display: 'block' }} role="img"
        aria-label={`Scatter plot of ${y} against ${x}${color ? `, colored by ${color}` : ''}`} />
      {data && (
        <div className="legend">
          {data.color?.kind === 'categorical' && data.color.categories.slice(0, 12).map((c, i) => (
            <span key={c}><i style={{ background: rgb(classPalette()[i % classPalette().length]) }} />{c}</span>
          ))}
          {data.color?.kind === 'continuous' && <span className="ramp">low {color} <i className="ramp-bar" /> high</span>}
          {data.x.length < data.total && <span className="muted">A sample of {data.x.length.toLocaleString()} of the {data.total.toLocaleString()} rows.</span>}
        </div>
      )}
    </div>
  )
}

export function CorrHeatmap({ columns, matrix }: { columns: string[]; matrix: (number | null)[][] }) {
  const n = columns.length
  const [wrap, width] = useWidth<HTMLDivElement>()
  const cell = Math.max(12, Math.min(72, Math.floor((Math.min(width, 520) - 150) / n)))
  return (
    <div className="corr" ref={wrap}>
      <div className="corr-grid" style={{ gridTemplateColumns: `150px repeat(${n}, ${cell}px)` }}>
        <span />
        {columns.map((c) => <span key={c} className="corr-colhead" title={c}>{c}</span>)}
        {matrix.map((row, i) => [
          <span key={`h${i}`} className="corr-rowhead" title={columns[i]}>{columns[i]}</span>,
          ...row.map((v, j) => {
            const a = v === null ? 0 : Math.abs(v)
            const bg = v === null ? col('grid') : v >= 0 ? colA(1, a) : colA(8, a)
            return <span key={`${i}-${j}`} className="corr-cell" style={{ background: bg, width: cell, height: cell }}
              title={`${columns[i]} × ${columns[j]}: ${v === null ? '—' : v.toFixed(3)}`}>
              {cell >= 36 && v !== null ? v.toFixed(1) : ''}
            </span>
          }),
        ])}
      </div>
    </div>
  )
}
