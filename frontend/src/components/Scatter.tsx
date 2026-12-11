import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { fmt } from './DataTable'
import { CLASS_RGB, rgb } from './palette'

const W = 560
const H = 440
const PAD = 44
const EXTRA = [[167, 139, 250], [45, 212, 191], [248, 113, 113], [163, 230, 53], [148, 163, 184]] as [number, number, number][]
const COLORS = [...CLASS_RGB, ...EXTRA]

// Continuous color ramp (dark blue -> teal -> yellow).
function ramp(t: number): string {
  const stops = [[49, 54, 149], [33, 145, 140], [253, 231, 37]]
  const s = Math.min(1, Math.max(0, t)) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(s))
  const f = s - i
  const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f))
  return `rgba(${c[0]},${c[1]},${c[2]},0.8)`
}

export function Scatter({ id, numeric, all, defaultColor }: { id: string; numeric: string[]; all: string[]; defaultColor?: string | null }) {
  const [x, setX] = useState(numeric[0] ?? '')
  const [y, setY] = useState(numeric[1] ?? numeric[0] ?? '')
  const [color, setColor] = useState(defaultColor ?? '')
  const [data, setData] = useState<Awaited<ReturnType<typeof api.scatter>> | null>(null)
  const [error, setError] = useState<string | null>(null)
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (!x || !y) return
    setError(null)
    api.scatter(id, x, y, color || undefined).then(setData).catch((e) => setError(String(e.message ?? e)))
  }, [id, x, y, color])

  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, W, H)
    if (!data) return
    const xs = data.x.filter((v): v is number => v !== null)
    const ys = data.y.filter((v): v is number => v !== null)
    if (!xs.length) return
    const [x0, x1] = [Math.min(...xs), Math.max(...xs)]
    const [y0, y1] = [Math.min(...ys), Math.max(...ys)]
    const sx = (v: number) => PAD + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * PAD)
    const sy = (v: number) => H - PAD - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * PAD)

    ctx.strokeStyle = '#374151'
    ctx.fillStyle = '#9ca3af'
    ctx.font = '11px system-ui'
    for (let k = 0; k <= 4; k++) {
      const vx = x0 + ((x1 - x0) * k) / 4
      const vy = y0 + ((y1 - y0) * k) / 4
      ctx.beginPath(); ctx.moveTo(sx(vx), H - PAD); ctx.lineTo(sx(vx), PAD); ctx.globalAlpha = 0.35; ctx.stroke(); ctx.globalAlpha = 1
      ctx.fillText(fmt(+vx.toPrecision(3)), sx(vx) - 12, H - PAD + 16)
      ctx.beginPath(); ctx.moveTo(PAD, sy(vy)); ctx.lineTo(W - PAD, sy(vy)); ctx.globalAlpha = 0.35; ctx.stroke(); ctx.globalAlpha = 1
      ctx.fillText(fmt(+vy.toPrecision(3)), 4, sy(vy) + 4)
    }

    const col = data.color
    let cmin = 0, cmax = 1
    if (col?.kind === 'continuous') {
      const v = col.values.filter((c): c is number => c !== null)
      cmin = Math.min(...v); cmax = Math.max(...v)
    }
    const r = data.x.length > 3000 ? 1.6 : 2.6
    for (let i = 0; i < data.x.length; i++) {
      const px = data.x[i], py = data.y[i]
      if (px === null || py === null) continue
      if (!col) ctx.fillStyle = 'rgba(96,165,250,0.7)'
      else if (col.kind === 'categorical') ctx.fillStyle = col.values[i] < 0 ? '#6b7280' : rgb(COLORS[col.values[i] % COLORS.length], 0.8)
      else ctx.fillStyle = col.values[i] === null ? '#6b7280' : ramp(((col.values[i] as number) - cmin) / (cmax - cmin || 1))
      ctx.beginPath(); ctx.arc(sx(px), sy(py), r, 0, Math.PI * 2); ctx.fill()
    }
  }, [data])

  return (
    <div className="scatter">
      <div className="row-controls">
        <label>Eje X<select value={x} onChange={(e) => setX(e.target.value)}>{numeric.map((c) => <option key={c}>{c}</option>)}</select></label>
        <label>Eje Y<select value={y} onChange={(e) => setY(e.target.value)}>{numeric.map((c) => <option key={c}>{c}</option>)}</select></label>
        <label>Color<select value={color} onChange={(e) => setColor(e.target.value)}>
          <option value="">(ninguno)</option>{all.map((c) => <option key={c}>{c}</option>)}
        </select></label>
      </div>
      {error && <p className="error">{error}</p>}
      <canvas ref={canvas} width={W} height={H} className="plot" />
      {data && (
        <div className="legend">
          {data.color?.kind === 'categorical' && data.color.categories.slice(0, 12).map((c, i) => (
            <span key={c}><i style={{ background: rgb(COLORS[i % COLORS.length]) }} />{c}</span>
          ))}
          {data.color?.kind === 'continuous' && <span className="ramp">bajo <i className="ramp-bar" /> alto ({color})</span>}
          <small className="muted">{data.x.length < data.total ? `muestra de ${data.x.length.toLocaleString()} de ${data.total.toLocaleString()} filas` : `${data.total.toLocaleString()} filas`}</small>
        </div>
      )}
    </div>
  )
}

export function CorrHeatmap({ columns, matrix }: { columns: string[]; matrix: (number | null)[][] }) {
  const n = columns.length
  const cell = Math.max(14, Math.min(40, Math.floor(520 / n)))
  return (
    <div className="corr">
      <div className="corr-grid" style={{ gridTemplateColumns: `140px repeat(${n}, ${cell}px)` }}>
        <span />
        {columns.map((c) => <span key={c} className="corr-colhead" title={c}>{c}</span>)}
        {matrix.map((row, i) => [
          <span key={`h${i}`} className="corr-rowhead" title={columns[i]}>{columns[i]}</span>,
          ...row.map((v, j) => {
            const a = v === null ? 0 : Math.abs(v)
            const bg = v === null ? '#1f2937' : v >= 0 ? `rgba(96,165,250,${a})` : `rgba(251,146,60,${a})`
            return <span key={`${i}-${j}`} className="corr-cell" style={{ background: bg, width: cell, height: cell }}
              title={`${columns[i]} × ${columns[j]}: ${v === null ? '—' : v.toFixed(3)}`}>
              {cell >= 34 && v !== null ? v.toFixed(1) : ''}
            </span>
          }),
        ])}
      </div>
      <small className="muted">Correlación de Pearson: azul = positiva, naranja = negativa, intensidad = fuerza. Pasa el cursor para ver el valor.</small>
    </div>
  )
}
