import React, { useEffect, useRef, useState } from 'react'
import { api, type Generation } from '../api'
import { Pixels } from './NetViews'
import { viridis } from './palette'
import { col, colA } from '../theme'

/* ---------------------------------------------------------------------------------------------- messages */
export interface ImageProbe { pixels: string; shape: number[] }
export interface HiddenMsg {
  step: number; tokens: (string | number)[] | null; image: ImageProbe | null; t: number; units: number[]; hidden_size: number
  matrix: string; arch: string; gates?: Record<string, number[]>
}
export interface AttentionMsg {
  step: number; tokens: (string | number)[] | null; image: ImageProbe | null; t: number; causal: boolean
  maps: { layer: number; head: number; map: string }[]
}
export interface ForecastMsg {
  step: number; start: number; split_at: number; window: number; history: number[]; true: number[]; one_step: number[]
  rollout: number[]; column: string
}
export interface GenerateMsg { step: number; prompt: string; text: string }
export interface EmbeddingMsg { step: number; points: { ch: string; x: number; y: number }[] }

const decode = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
export const showCh = (ch: string | number) => (typeof ch === 'number' ? String(ch) : ch === '\n' ? '↵' : ch === ' ' ? '␣' : ch === '\t' ? '⇥' : ch)

// diverging blue (-1) / dark (0) / orange (+1) for hidden states
function diverging(v: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, v))
  return t >= 0 ? [20 + 231 * t, 24 + 122 * t, 38 + 22 * t] : [20 + 76 * -t, 24 + 141 * -t, 38 + 212 * -t]
}

/** Width of an element, kept up to date as the layout changes. */
export function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null)
  const [w, setW] = useState(0)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(el.clientWidth))
    ro.observe(el)
    setW(el.clientWidth)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

const GUTTER = 44  // left margin shared by the memory map and the gates chart so their columns line up

/* ---------------------------------------------------------------------------------------------- hidden states */
// Hidden state of every step (columns) for the most active units (rows); LSTM/GRU gates below.
export function HiddenView({ msg }: { msg: HiddenMsg | null }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [wrap, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<{ t: number; u: number; v: number } | null>(null)
  const units = msg?.units.length ?? 0
  const rows = !!msg?.image
  const avail = Math.max(200, width - GUTTER - (rows ? 170 : 0))
  const cell = msg ? Math.min(rows ? 48 : 24, avail / msg.t) : 8
  const plotW = msg ? Math.floor(cell * msg.t) : 0
  const rowH = Math.max(4, Math.min(8, Math.floor(320 / Math.max(1, units))))
  useEffect(() => {
    if (!msg || !ref.current) return
    const raw = decode(msg.matrix)
    const ctx = ref.current.getContext('2d')!
    const img = ctx.createImageData(msg.t, units)
    for (let t = 0; t < msg.t; t++) {
      for (let u = 0; u < units; u++) {
        const [r, g, b] = diverging(raw[t * units + u] / 127.5 - 1)
        const i = (u * msg.t + t) * 4
        img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b; img.data[i + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [msg, units, plotW])
  if (!msg) return <p className="muted">Waiting for the first frame…</p>
  const raw = decode(msg.matrix)
  const what = msg.tokens ? (typeof msg.tokens[0] === 'number' ? 'value' : 'character') : 'image row'
  return (
    <div className="hidden-view" ref={wrap}>
      <div className="hv-row">
        {msg.image && (
          <figure className="hv-image">
            <Pixels b64={msg.image.pixels} h={msg.image.shape[0]} w={msg.image.shape[1]} c={msg.image.shape[2]} size={140} />
            <figcaption>The image it reads, one row per step</figcaption>
          </figure>
        )}
        <div>
          <div className="hv-plot">
            <div className="hv-ylabel" style={{ width: GUTTER, height: units * rowH }}><span>{units} neurons</span></div>
            <canvas ref={ref} width={msg.t} height={units} role="img" aria-label={`Hidden state of ${units} neurons over ${msg.t} steps`} style={{ width: plotW, height: units * rowH, imageRendering: 'pixelated' }}
              onMouseMove={(e) => {
                const r = e.currentTarget.getBoundingClientRect()
                const t = Math.floor(((e.clientX - r.left) / r.width) * msg.t), u = Math.floor(((e.clientY - r.top) / r.height) * units)
                if (t >= 0 && t < msg.t && u >= 0 && u < units) setHover({ t, u, v: raw[t * units + u] / 127.5 - 1 })
              }} onMouseLeave={() => setHover(null)} />
          </div>
          <div style={{ marginLeft: GUTTER }}>
            {msg.tokens
              ? <TokenRow tokens={msg.tokens} cell={cell} active={hover?.t} />
              : <TokenRow tokens={Array.from({ length: msg.t }, (_, i) => i + 1)} cell={cell} active={hover?.t} />}
            <p className="hv-xlabel">{msg.tokens ? (what === 'value' ? 'Values it reads, oldest to newest' : 'Characters it reads, left to right')
              : 'Image rows, top to bottom'}</p>
          </div>
        </div>
      </div>
      <div className="hv-foot">
        <span className="hv-key"><span>negative</span><i className="hv-ramp" /><span>positive</span></span>
        <span className="muted">
          {hover ? `Neuron ${msg.units[hover.u]} at ${what} ${hover.t + 1}${msg.tokens ? ` (“${showCh(msg.tokens[hover.t])}”)` : ''} is ${hover.v.toFixed(2)}`
            : 'Hover the map to read one neuron at one step.'}
        </span>
      </div>
      {msg.gates && <GatesChart gates={msg.gates} tokens={msg.tokens} cell={cell} width={plotW} arch={msg.arch} offset={msg.image ? 170 : 0} />}
    </div>
  )
}

function TokenRow({ tokens, cell, active }: { tokens: (string | number)[]; cell: number; active?: number }) {
  const every = cell >= 11 ? 1 : Math.ceil(11 / cell)
  return (
    <div className="token-row">
      {tokens.map((t, i) => (
        <span key={i} style={{ width: cell }} className={i === active ? 'on' : ''}>{i % every === 0 || i === active ? showCh(t) : ''}</span>
      ))}
    </div>
  )
}

const GATE_COLORS: Record<string, string> = {
  input: 'c3', forget: 'c8', output: 'c1', reset: 'c5', update: 'c7',
}
// runs recorded before the English pass used Spanish gate names
const OLD_GATES: Record<string, string> = {
  entrada: 'input', olvido: 'forget', salida: 'output', celda: 'cell', reinicio: 'reset', 'actualización': 'update',
}
const GATE_HELP: Record<string, string> = {
  input: 'how much of the new character gets written into memory',
  forget: 'how much of the old memory it keeps',
  output: 'how much of the memory it uses to predict',
  reset: 'how much of the past it looks at when reading the new step',
  update: 'how much of the old state it keeps instead of replacing it',
}

function GatesChart({ gates: raw, tokens, cell, width, arch, offset }: {
  gates: Record<string, number[]>; tokens: (string | number)[] | null; cell: number; width: number; arch: string; offset: number
}) {
  const gates = Object.fromEntries(Object.entries(raw).map(([k, v]) => [OLD_GATES[k] ?? k, v]).filter(([k]) => k !== 'cell'))
  const names = Object.keys(gates) as string[]
  const H = 150, top = 6, bottom = 6
  const y = (v: number) => top + (1 - v) * (H - top - bottom)
  return (
    <section className="gates-section">
      <h4>How open each {arch.toUpperCase()} gate is</h4>
      <p className="card-sub">Gates are the valves that decide what the memory keeps. 0 means closed and 1 fully open, averaged over
        the neurons of the first layer.</p>
      <svg width={GUTTER + width} height={H} className="gates" role="img" aria-label={`How open each ${arch.toUpperCase()} gate is at each step, from 0 to 1`} style={{ marginLeft: offset }}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={GUTTER} x2={GUTTER + width} y1={y(v)} y2={y(v)} stroke={col('grid')} />
            <text x={GUTTER - 8} y={y(v) + 4} textAnchor="end" className="axis">{v}</text>
          </g>
        ))}
        {names.map((k) => (
          <polyline key={k} fill="none" stroke={col(GATE_COLORS[k] ?? 'text')} strokeWidth={2}
            points={(gates[k] as number[]).map((v, i) => `${GUTTER + i * cell + cell / 2},${y(Math.max(0, Math.min(1, v)))}`).join(' ')} />
        ))}
      </svg>
      {tokens && <div style={{ marginLeft: GUTTER + offset }}><TokenRow tokens={tokens} cell={cell} /></div>}
      <ul className="gate-key">
        {names.map((k) => <li key={k}><i style={{ background: col(GATE_COLORS[k]) }} /><b>{k[0].toUpperCase() + k.slice(1)}</b> {GATE_HELP[k]}</li>)}
      </ul>
    </section>
  )
}

/* ---------------------------------------------------------------------------------------------- attention */
// One attention map per layer and head; rows = position that looks, columns = position looked at.
export function AttentionView({ msg }: { msg: AttentionMsg | null }) {
  const [layer, setLayer] = useState(1)
  const [head, setHead] = useState(1)
  const [row, setRow] = useState<number | null>(null)
  const [wrap, width] = useWidth<HTMLDivElement>()
  if (!msg) return <p className="muted">Waiting for the first frame…</p>
  const layers = Math.max(...msg.maps.map((m) => m.layer))
  const L = Math.min(layer, layers)
  const heads = msg.maps.filter((m) => m.layer === L)
  const sel = heads.find((m) => m.head === head) ?? heads[0]
  const big = Math.max(220, Math.min(440, Math.floor((width - 40) / 2)))
  return (
    <div className="attention" ref={wrap}>
      <div className="att-pick">
        {layers > 1 && (
          <div className="chips" role="tablist" aria-label="Layer">
            {Array.from({ length: layers }, (_, i) => i + 1).map((l) => (
              <button key={l} role="tab" aria-selected={l === L} className={l === L ? 'chip on' : 'chip'} onClick={() => { setLayer(l); setRow(null) }}>Layer {l}</button>
            ))}
          </div>
        )}
        <div className="att-heads">
          {heads.map((m) => (
            <button key={m.head} className={m.head === sel.head ? 'on' : ''} onClick={() => { setHead(m.head); setRow(null) }}>
              <AttMap b64={m.map} t={msg.t} size={76} />
              <span>Head {m.head}</span>
            </button>
          ))}
        </div>
      </div>
      {msg.image && <Pixels b64={msg.image.pixels} h={msg.image.shape[0]} w={msg.image.shape[1]} c={msg.image.shape[2]} size={120} />}
      <div className="att-main">
        <figure className="att-big">
          <h4>Layer {sel.layer}, head {sel.head}</h4>
          <div className="att-axes">
            <span className="att-ylabel">position being read ←</span>
            <AttMap b64={sel.map} t={msg.t} size={big} onRow={setRow} row={row} />
          </div>
          <figcaption>position it looks at →</figcaption>
        </figure>
        {msg.tokens && (
          <div className="att-side">
            <h4>Where each position looks</h4>
            <p className="card-sub">Hover a row of the map or a {typeof msg.tokens[0] === 'number' ? 'point of the curve' : 'character'}.
              The brighter the highlight, the more attention it gets.</p>
            {typeof msg.tokens[0] === 'number'
              ? <AttSeries values={msg.tokens as number[]} map={decode(sel.map)} t={msg.t} row={row} onRow={setRow} />
              : <AttText tokens={msg.tokens} map={decode(sel.map)} t={msg.t} row={row} onRow={setRow} />}
          </div>
        )}
      </div>
    </div>
  )
}

function AttMap({ b64, t, size, onRow, row }: { b64: string; t: number; size: number; onRow?: (r: number | null) => void; row?: number | null }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const raw = decode(b64)
    const ctx = ref.current!.getContext('2d')!
    const img = ctx.createImageData(t, t)
    for (let i = 0; i < t * t; i++) {
      const [r, g, b] = viridis(Math.sqrt(raw[i] / 255))
      const dim = row !== null && row !== undefined && Math.floor(i / t) !== row ? 0.35 : 1
      img.data[i * 4] = r * dim; img.data[i * 4 + 1] = g * dim; img.data[i * 4 + 2] = b * dim; img.data[i * 4 + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [b64, t, row])
  return (
    <canvas ref={ref} width={t} height={t} style={{ width: size, height: size, imageRendering: 'pixelated', cursor: onRow ? 'crosshair' : 'pointer' }}
      role="img" aria-label={onRow ? `Attention map, ${t} by ${t}. ${row == null ? 'Use the up and down arrows to pick a position' : `Position ${row + 1} selected`}` : 'Attention map'}
      tabIndex={onRow ? 0 : undefined}
      onKeyDown={onRow ? (e) => {
        if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
        e.preventDefault()
        const cur = row ?? -1
        onRow(e.key === 'ArrowDown' ? Math.min(t - 1, cur + 1) : Math.max(0, cur - 1))
      } : undefined}
      onMouseMove={onRow ? (e) => {
        const r = e.currentTarget.getBoundingClientRect()
        onRow(Math.min(t - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * t))))
      } : undefined} />
  )
}

function AttText({ tokens, map, t, row, onRow }: { tokens: (string | number)[]; map: Uint8Array; t: number; row: number | null; onRow: (r: number) => void }) {
  return (
    <div className="att-text">
      {tokens.slice(0, t).map((ch, j) => {
        const w = row === null ? 0 : map[row * t + j] / 255
        return (
          <span key={j} onMouseEnter={() => onRow(j)} className={j === row ? 'query' : ''}
            style={{ background: w > 0.01 ? colA(4, Math.min(1, 0.15 + w)) : undefined }}
            title={row === null ? '' : `${(100 * w).toFixed(1)} %`}>{showCh(ch)}</span>
        )
      })}
    </div>
  )
}

// Numeric window: the curve, with the points the selected position attends to lit up.
function AttSeries({ values, map, t, row, onRow }: { values: number[]; map: Uint8Array; t: number; row: number | null; onRow: (r: number) => void }) {
  const W = 560, H = 180, P = 10
  const lo = Math.min(...values), hi = Math.max(...values)
  const x = (i: number) => P + (i / Math.max(1, t - 1)) * (W - 2 * P)
  const y = (v: number) => H - P - ((v - lo) / (hi - lo || 1)) * (H - 2 * P)
  const rowMax = row === null ? 1 : Math.max(1, ...Array.from(map.subarray(row * t, row * t + t)))
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="forecast" role="img" aria-label="The input series, with the points the selected position attends to lit up" onMouseMove={(e) => {
      const r = e.currentTarget.getBoundingClientRect()
      onRow(Math.min(t - 1, Math.max(0, Math.round((((e.clientX - r.left) / r.width) * W - P) / (W - 2 * P) * (t - 1)))))
    }}>
      <polyline points={values.map((v, i) => `${x(i)},${y(v)}`).join(' ')} fill="none" stroke={col('axis')} strokeWidth={1.2} />
      {values.slice(0, t).map((v, j) => {
        const w = row === null ? 0 : map[row * t + j] / rowMax  // relative to the strongest point of this row
        return <circle key={j} cx={x(j)} cy={y(v)} r={2 + 7 * Math.sqrt(w)} fill={col('c4')} fillOpacity={row === null ? 0.25 : 0.15 + 0.85 * Math.sqrt(w)} />
      })}
      {row !== null && <circle cx={x(row)} cy={y(values[row])} r={5} fill="none" stroke={col('c1')} strokeWidth={2} />}
    </svg>
  )
}

/* ---------------------------------------------------------------------------------------------- forecast */
function niceTicks(lo: number, hi: number, n = 4): number[] {
  const raw = (hi - lo) / n
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw
  const out: number[] = []
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10))
  return out
}

export function ForecastView({ msg }: { msg: ForecastMsg | null }) {
  const [hover, setHover] = useState<number | null>(null)
  if (!msg) return <p className="muted">Waiting for the first forecast…</p>
  const W = 900, H = 280, P = 48, B = 22
  const hist = msg.history.length
  const n = hist + Math.max(msg.true.length, msg.rollout.length)
  const all = [...msg.history, ...msg.true, ...msg.one_step, ...msg.rollout].filter(Number.isFinite)
  let lo = Math.min(...all), hi = Math.max(...all)
  if (hi - lo < 1e-9) { lo -= 1; hi += 1 }
  const pad = (hi - lo) * 0.08
  lo -= pad; hi += pad
  const x = (i: number) => P + (i / Math.max(1, n - 1)) * (W - P - 8)
  const y = (v: number) => H - B - ((v - lo) / (hi - lo)) * (H - B - 10)
  const line = (vals: number[], off: number) => vals.map((v, i) => `${x(i + off).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
  const at = hover !== null ? hover - hist : null
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="forecast" role="img" aria-label="The real series and the model's forecast" onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect()
          const i = Math.round((((e.clientX - r.left) / r.width) * W - P) / (W - P - 8) * (n - 1))
          setHover(i >= 0 && i < n ? i : null)
        }}>
        {niceTicks(lo, hi).map((v) => (
          <g key={v}>
            <line x1={P} x2={W - 8} y1={y(v)} y2={y(v)} stroke={col('grid')} />
            <text x={P - 8} y={y(v) + 4} textAnchor="end" className="axis">{fmt(v)}</text>
          </g>
        ))}
        <rect x={x(hist - msg.window)} y={10} width={x(hist) - x(hist - msg.window)} height={H - B - 10} fill={col('border')} opacity={0.7} />
        <text x={(x(hist - msg.window) + x(hist)) / 2} y={H - B - 10} textAnchor="middle" className="axis">what it reads</text>
        <line x1={x(hist)} x2={x(hist)} y1={10} y2={H - B} stroke={col('axis')} strokeDasharray="4 3" />
        <text x={x(hist) + 6} y={26} className="axis">new data →</text>
        <polyline points={line(msg.history, 0)} fill="none" stroke={col('axis')} strokeWidth={1.5} />
        <polyline points={line(msg.true, hist)} fill="none" stroke={col('text')} strokeWidth={1.5} />
        <polyline points={line(msg.one_step, hist)} fill="none" stroke={col('c3')} strokeWidth={2} />
        <polyline points={line(msg.rollout, hist)} fill="none" stroke={col('c5')} strokeWidth={2} strokeDasharray="6 4" />
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={10} y2={H - B} stroke={col('axis')} />}
      </svg>
      <div className="legend">
        <span><i style={{ background: col('axis') }} />earlier values</span>
        <span><i style={{ background: col('text') }} />what really happened</span>
        <span><i style={{ background: col('c3') }} />prediction, one step at a time</span>
        <span><i style={{ background: col('c5') }} />prediction that runs on its own guesses</span>
      </div>
      <p className="muted hover-line">
        {hover === null ? 'Hover the chart to read the values at one point.'
          : at !== null && at >= 0
            ? `Point ${msg.start + hover}: real ${fmt(msg.true[at])}, one step ${fmt(msg.one_step[at])}, on its own guesses ${fmt(msg.rollout[at])}`
            : `Point ${msg.start + hover}: ${fmt(msg.history[hover])}`}
      </p>
    </div>
  )
}

const fmt = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? '—' : Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(2))

/* ---------------------------------------------------------------------------------------------- embedding */
// Characters projected onto the 2 main directions of the embedding: similar roles end up close.
export function EmbeddingView({ msg }: { msg: EmbeddingMsg | null }) {
  if (!msg || msg.points.length === 0) return <p className="muted">Waiting…</p>
  const W = 560, H = 380, P = 20
  const xs = msg.points.map((p) => p.x), ys = msg.points.map((p) => p.y)
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const sx = (v: number) => P + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * P)
  const sy = (v: number) => H - P - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * P)
  const color = (ch: string) => (/[0-9]/.test(ch) ? col('c1') : /[a-záéíóúñü]/.test(ch) ? col('c3') : /[A-ZÁÉÍÓÚÑÜ]/.test(ch) ? col('c4') : /\s/.test(ch) ? col('axis') : col('c5'))
  return (
    <div className="center-col">
      <svg viewBox={`0 0 ${W} ${H}`} className="embedding" role="img" aria-label="Each character placed by its learned embedding, projected to two dimensions">
        {msg.points.map((p) => (
          <text key={p.ch} x={sx(p.x)} y={sy(p.y)} fill={color(p.ch)} textAnchor="middle" dominantBaseline="middle">{showCh(p.ch)}</text>
        ))}
      </svg>
      <div className="legend">
        <span><i style={{ background: col('c1') }} />digits</span><span><i style={{ background: col('c3') }} />lowercase</span>
        <span><i style={{ background: col('c4') }} />uppercase</span><span><i style={{ background: col('c5') }} />symbols</span>
        <span><i style={{ background: col('axis') }} />spaces and line breaks</span>
      </div>
    </div>
  )
}

/* ---------------------------------------------------------------------------------------------- writing sample */
const SUM = /^(\d+)\+(\d+)=(\d+)$/

/** The opening it was given, then what the model wrote. Lines of the form a+b=c are checked. */
export function WritingSample({ prompt, text }: { prompt: string; text: string }) {
  const full = prompt + text
  const lines = full.split('\n')
  const complete = text.endsWith('\n') ? lines.length : lines.length - 1  // the last line may be cut off
  let offset = 0, right = 0, wrong = 0
  const rendered = lines.map((ln, i) => {
    const from = offset
    offset += ln.length + 1
    const given = Math.max(0, Math.min(ln.length, prompt.length - from))
    const m = SUM.exec(ln)
    let mark: 'right' | 'wrong' | null = null
    let expect = 0
    if (m && given < ln.length && i < complete) {
      expect = Number(m[1]) + Number(m[2])
      mark = expect === Number(m[3]) ? 'right' : 'wrong'
      if (mark === 'right') right++; else wrong++
    }
    return (
      <div key={i} className={`ws-line${mark ? ` ${mark}` : ''}`}>
        <span className="ws-text">
          {given > 0 && <span className="ws-given">{ln.slice(0, given)}</span>}{ln.slice(given)}{ln === '' ? ' ' : ''}
        </span>
        {mark === 'right' && <span className="ws-mark">right</span>}
        {mark === 'wrong' && <span className="ws-mark">wrong, should be {expect}</span>}
      </div>
    )
  })
  return (
    <div className="writing-sample">
      <div className="ws-key">
        <span><span className="ws-given">shaded</span> was given to the model</span>
        <span><span className="ws-plain">plain</span> was written by the model</span>
        {right + wrong >= 3 && <span className="ws-score">{right} of {right + wrong} sums it wrote are right</span>}
      </div>
      <div className="ws-body">{rendered}</div>
    </div>
  )
}

/* ---------------------------------------------------------------------------------------------- generation */
// Interactive sampling from a finished language model; every character shows how sure the model was.
export function GeneratePanel({ runId, defaultPrompt }: { runId: string; defaultPrompt: string }) {
  const [prompt, setPrompt] = useState(defaultPrompt)
  const [temperature, setTemperature] = useState(0.8)
  const [topK, setTopK] = useState(0)
  const [length, setLength] = useState(200)
  const [out, setOut] = useState<Generation | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [focus, setFocus] = useState<number | null>(null)
  async function go() {
    setBusy(true); setErr(null)
    try { setOut(await api.generate(runId, { prompt, length, temperature, top_k: topK })); setFocus(null) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  useEffect(() => {  // the run's saved sample arrives after mount: offer its opening as a starting point
    if (defaultPrompt) setPrompt((p) => p || defaultPrompt)
  }, [defaultPrompt])
  const step = focus !== null ? out?.steps?.[focus] : null
  return (
    <div className="generate">
      <label className="gen-prompt"><span>Start of the text</span>
        <textarea className="prompt" rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)} maxLength={2000}
          placeholder="Type how the text begins. Ctrl or ⌘ + Enter also generates."
          onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) go() }} />
      </label>
      <div className="gen-controls">
        <label><span>Temperature <b>{temperature.toFixed(2)}</b></span>
          <input type="range" min={0.1} max={2} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
          <span className="hint">Low is safe and repetitive, high is varied and riskier.</span>
        </label>
        <label><span>Choose among the top</span>
          <input type="number" min={0} max={200} value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
          <span className="hint">0 lets it pick any character.</span>
        </label>
        <label><span>Characters to write</span>
          <input type="number" min={1} max={600} value={length} onChange={(e) => setLength(Number(e.target.value))} />
        </label>
        <button className="primary" onClick={go} disabled={busy}>{busy ? 'Writing…' : 'Write'}</button>
      </div>
      {err && <p className="error">{err}</p>}
      {out && (
        <>
          <p className="card-sub">Each written character is tinted by how sure the model was: green is confident, red is a guess.
            Hover one to see what else it considered.</p>
          <pre className="textview gen">
            <span className="muted">{out.prompt}</span>
            {(out.steps ?? []).map((s, i) => (
              <span key={i} className={i === focus ? 'tok on' : 'tok'} onMouseEnter={() => setFocus(i)}
                style={{ background: probColor(s.p) }}>{s.ch}</span>
            ))}
          </pre>
          <div className="topk">
            {step ? (
              <>
                <span className="muted">Character {(focus ?? 0) + 1}: it chose “{showCh(step.ch)}” with {(100 * step.p).toFixed(1)}%
                  {step.top.some(([c]) => c === step.ch) ? '' : ', a lucky pick outside its top 5'}. Its top choices were</span>
                {step.top.map(([ch, p]) => (
                  <span key={ch} className={ch === step.ch ? 'cand on' : 'cand'}>
                    <code>{showCh(ch)}</code><span className="bar" style={{ width: `${Math.max(2, 100 * p)}px` }} />{(100 * p).toFixed(1)}%
                  </span>
                ))}
              </>
            ) : <span className="muted">Hover a written character.</span>}
          </div>
        </>
      )}
    </div>
  )
}

function probColor(p: number): string {
  const t = Math.max(0, Math.min(1, p))
  const r = Math.round(248 - 196 * t), g = Math.round(113 + 98 * t), b = Math.round(113 + 40 * t)
  return `rgba(${r}, ${g}, ${b}, 0.28)`
}
