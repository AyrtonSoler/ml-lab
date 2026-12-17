import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { api, ApiError, type DatasetRow } from '../api'
import { classPalette, rgb } from './palette'
import { col, useTheme } from '../theme'

const SIZE = 420
const EXT = 1.2
type Pt = { x: number; y: number; label: number }

const GENERATORS: [string, string][] = [
  ['moons', 'Moons'], ['circles', 'Circles'], ['spirals', 'Spirals'], ['blobs', 'Blobs'],
  ['xor', 'XOR'], ['gaussian', 'Gaussian quantiles'], ['linear', 'Linearly separable'],
  ['sine', 'A sine curve (a number to predict)'], ['line', 'A straight line (a number to predict)'],
]

export function Editor2D({ onCreated }: { onCreated: (ds: DatasetRow) => void }) {
  const T = useTheme()
  const [mode, setMode] = useState<'draw' | 'generate'>('draw')
  const [points, setPoints] = useState<Pt[]>([])
  const [cls, setCls] = useState(0)
  const [brush, setBrush] = useState(1)
  const [name, setName] = useState('My 2D points')
  const [gen, setGen] = useState({ generator: 'moons', points: 400, classes: 3, noise: 0.15, seed: 0 })
  const [error, setError] = useState<string | null>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const drag = useRef(false)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return
      const n = Number(e.key)
      if (n >= 1 && n <= 5) setCls(n - 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  useEffect(() => {
    const cv = canvas.current
    if (!cv) return
    const dpr = window.devicePixelRatio || 1
    cv.width = SIZE * dpr; cv.height = SIZE * dpr
    const ctx = cv.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = col('canvas')
    ctx.fillRect(0, 0, SIZE, SIZE)
    ctx.strokeStyle = col('grid')
    for (let k = -1; k <= 1; k += 0.5) {
      const p = toPx(k)
      ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, SIZE); ctx.stroke()
      ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(SIZE, p); ctx.stroke()
    }
    for (const p of points) {
      ctx.beginPath()
      ctx.arc(toPx(p.x), SIZE - toPx(p.y), 3.5, 0, Math.PI * 2)
      ctx.fillStyle = rgb(classPalette()[p.label % classPalette().length])
      ctx.fill()
      ctx.strokeStyle = 'rgba(0,0,0,.6)'; ctx.stroke()
    }
  }, [T, points, mode])

  function toPx(v: number) { return ((v + EXT) / (2 * EXT)) * SIZE }
  function fromEvent(e: MouseEvent) {
    const r = canvas.current!.getBoundingClientRect()
    const px = ((e.clientX - r.left) / r.width) * SIZE, py = ((e.clientY - r.top) / r.height) * SIZE
    return { x: (px / SIZE) * 2 * EXT - EXT, y: EXT - (py / SIZE) * 2 * EXT }
  }

  function paint(e: MouseEvent) {
    const { x, y } = fromEvent(e)
    if (e.shiftKey || e.button === 2) {
      setPoints((ps) => ps.filter((p) => Math.hypot(p.x - x, p.y - y) > 0.08))
      return
    }
    const add: Pt[] = []
    for (let i = 0; i < brush; i++) {
      const jx = brush > 1 ? (Math.random() - 0.5) * 0.12 : 0
      const jy = brush > 1 ? (Math.random() - 0.5) * 0.12 : 0
      add.push({ x: clamp(x + jx), y: clamp(y + jy), label: cls })
    }
    setPoints((ps) => (ps.length + add.length > 5000 ? ps : [...ps, ...add]))
  }

  async function save() {
    setError(null)
    try {
      onCreated(mode === 'draw'
        ? await api.drawn(name, points.map((p) => ({ x: +p.x.toFixed(4), y: +p.y.toFixed(4), label: p.label })))
        : await api.synthetic(name, gen))
    } catch (e) {
      setError(e instanceof ApiError && Array.isArray(e.detail) ? e.detail.map((d: any) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join('; ') : (e as Error).message)
    }
  }

  const counts = classPalette().map((_, i) => points.filter((p) => p.label === i).length)
  return (
    <div className="editor2d">
      <div className="seg self-start">
        <button className={mode === 'draw' ? 'on' : ''} onClick={() => setMode('draw')}>Draw by hand</button>
        <button className={mode === 'generate' ? 'on' : ''} onClick={() => setMode('generate')}>Generate a shape</button>
      </div>
      <div className="row">
        {mode === 'draw' ? (
          <>
            <canvas ref={canvas} style={{ width: SIZE, height: SIZE }} className="square draw" role="img"
              aria-label="Point editor: click to place points of the current class. Without a mouse, use Generate a shape"
              onMouseDown={(e) => { drag.current = true; paint(e) }} onMouseUp={() => { drag.current = false }}
              onMouseLeave={() => { drag.current = false }} onMouseMove={(e) => drag.current && brush > 1 && paint(e)}
              onContextMenu={(e) => e.preventDefault()} />
            <div className="editor-side">
              <span className="small">Class to paint (or press 1 to 5)</span>
              <div className="classpick">
                {classPalette().slice(0, 5).map((c, i) => (
                  <button key={i} className={`swatch ${cls === i ? 'active' : ''}`} style={{ background: rgb(c) }} onClick={() => setCls(i)}>
                    {i + 1}<small>{counts[i]}</small>
                  </button>
                ))}
              </div>
              <label>Brush: {brush} point{brush > 1 ? 's' : ''}
                <input type="range" min={1} max={12} value={brush} onChange={(e) => setBrush(Number(e.target.value))} /></label>
              <p className="muted small">Click to add a point. With a brush above 1, drag to paint several. Shift-click or right-click erases.</p>
              <button className="self-start" onClick={() => setPoints([])}>Clear</button>
              <span className="muted small">{points.length} points so far. Save needs at least 4.</span>
            </div>
          </>
        ) : (
          <div className="grid2 gen-form">
            <label>Generator
              <select value={gen.generator} onChange={(e) => setGen({ ...gen, generator: e.target.value })}>
                {GENERATORS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select></label>
            <label>Points<input type="number" min={10} max={20000} value={gen.points} onChange={(e) => setGen({ ...gen, points: Number(e.target.value) })} /></label>
            {['spirals', 'blobs', 'gaussian'].includes(gen.generator) && (
              <label>Classes<input type="number" min={2} max={5} value={gen.classes} onChange={(e) => setGen({ ...gen, classes: Number(e.target.value) })} /></label>
            )}
            <label>Noise, 0 to 1<input type="number" step={0.05} min={0} max={1} value={gen.noise} onChange={(e) => setGen({ ...gen, noise: Number(e.target.value) })} /></label>
            <label>Seed<input type="number" min={0} value={gen.seed} onChange={(e) => setGen({ ...gen, seed: Number(e.target.value) })} /></label>
          </div>
        )}
      </div>
      <div className="row-controls">
        <label>Name<input value={name} maxLength={80} onChange={(e) => setName(e.target.value)} /></label>
        <button className="primary" onClick={save} disabled={mode === 'draw' && points.length < 4}>Save</button>
      </div>
      {error && <p className="error">{error}</p>}
    </div>
  )
}

const clamp = (v: number) => Math.max(-1.5, Math.min(1.5, v))
