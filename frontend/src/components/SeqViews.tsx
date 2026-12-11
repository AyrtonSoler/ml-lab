import { useEffect, useRef, useState } from 'react'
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

/* ---------------------------------------------------------------------------------------------- hidden states */
// Hidden state of every step (columns) for the most active units (rows); LSTM/GRU gates below.
export function HiddenView({ msg }: { msg: HiddenMsg | null }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [hover, setHover] = useState<{ t: number; u: number; v: number } | null>(null)
  const units = msg?.units.length ?? 0
  const cell = msg ? Math.max(4, Math.min(16, Math.floor(720 / msg.t))) : 8
  useEffect(() => {
    if (!msg) return
    const raw = decode(msg.matrix)
    const ctx = ref.current!.getContext('2d')!
    const img = ctx.createImageData(msg.t, units)
    for (let t = 0; t < msg.t; t++) {
      for (let u = 0; u < units; u++) {
        const [r, g, b] = diverging(raw[t * units + u] / 127.5 - 1)
        const i = (u * msg.t + t) * 4
        img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b; img.data[i + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [msg, units])
  if (!msg) return <p className="muted small">Waiting for the first frame…</p>
  const raw = decode(msg.matrix)
  return (
    <div className="hidden-view">
      <p className="muted small">
        Each column is a step of the sequence and each row is one memory neuron ({units} of {msg.hidden_size}, the ones that
        change most). Orange is positive, blue is negative. It shows what the network keeps in mind as it reads.
      </p>
      {msg.image && <Pixels b64={msg.image.pixels} h={msg.image.shape[0]} w={msg.image.shape[1]} c={msg.image.shape[2]} size={96} />}
      <div className="hm-wrap" style={{ width: msg.t * cell }}>
        <canvas ref={ref} width={msg.t} height={units} style={{ width: msg.t * cell, height: units * 4, imageRendering: 'pixelated' }}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect()
            const t = Math.floor(((e.clientX - r.left) / r.width) * msg.t), u = Math.floor(((e.clientY - r.top) / r.height) * units)
            if (t >= 0 && t < msg.t && u >= 0 && u < units) setHover({ t, u, v: raw[t * units + u] / 127.5 - 1 })
          }} onMouseLeave={() => setHover(null)} />
        {msg.tokens && <TokenRow tokens={msg.tokens} cell={cell} active={hover?.t} />}
      </div>
      <p className="small muted" style={{ minHeight: 18 }}>
        {hover ? `step ${hover.t + 1}${msg.tokens ? ` (“${showCh(msg.tokens[hover.t])}”)` : ''} · neuron ${msg.units[hover.u]} · ${hover.v.toFixed(2)}` : ' '}
      </p>
      {msg.gates && <GatesChart gates={msg.gates} tokens={msg.tokens} cell={cell} arch={msg.arch} />}
    </div>
  )
}

function TokenRow({ tokens, cell, active }: { tokens: (string | number)[]; cell: number; active?: number }) {
  if (cell < 9) return null
  return (
    <div className="token-row">
      {tokens.map((t, i) => <span key={i} style={{ width: cell }} className={i === active ? 'on' : ''}>{showCh(t)}</span>)}
    </div>
  )
}

const GATE_COLORS: Record<string, string> = {
  input: 'c3', forget: 'c8', output: 'c1', cell: 'c4', reset: 'c5', update: 'c7',
}
// runs recorded before the English pass used Spanish gate names
const OLD_GATES: Record<string, string> = {
  entrada: 'input', olvido: 'forget', salida: 'output', celda: 'cell', reinicio: 'reset', 'actualización': 'update',
}
const GATE_HELP: Record<string, string> = {
  input: 'how much of the new input gets written', forget: 'how much of the memory is kept (1 = all of it)',
  output: 'how much of the memory is exposed', cell: 'size of the long-term memory',
  reset: 'how much of the past feeds the new candidate', update: 'how much of the previous state is kept (1 = all of it)',
}

function GatesChart({ gates: raw, tokens, cell, arch }: { gates: Record<string, number[]>; tokens: (string | number)[] | null; cell: number; arch: string }) {
  const gates = Object.fromEntries(Object.entries(raw).map(([k, v]) => [OLD_GATES[k] ?? k, v]))
  const names = Object.keys(gates)
  const n = gates[names[0]]?.length ?? 0
  const W = n * cell, H = 90
  const maxCell = Math.max(1, ...(gates.celda ?? [1]))
  const y = (k: string, v: number) => H - 4 - (k === 'cell' ? v / maxCell : v) * (H - 8)
  return (
    <div>
      <h3>{arch.toUpperCase()} gates <span className="muted small">(mean over the first layer at each step)</span></h3>
      <svg width={W} height={H} className="gates">
        <line x1={0} x2={W} y1={y('', 0.5)} y2={y('', 0.5)} stroke={col('axis')} strokeDasharray="3 3" />
        {names.map((k) => (
          <polyline key={k} fill="none" stroke={col(GATE_COLORS[k] ?? 'text')} strokeWidth={1.6}
            points={gates[k].map((v, i) => `${i * cell + cell / 2},${y(k, v)}`).join(' ')} />
        ))}
      </svg>
      {tokens && <TokenRow tokens={tokens} cell={cell} />}
      <div className="legend small">
        {names.map((k) => <span key={k} title={GATE_HELP[k]}><i style={{ background: col(GATE_COLORS[k]) }} />{k}{k === 'cell' ? ' (own scale)' : ''}</span>)}
      </div>
    </div>
  )
}

/* ---------------------------------------------------------------------------------------------- attention */
// One attention map per layer and head; rows = position that looks, columns = position looked at.
export function AttentionView({ msg }: { msg: AttentionMsg | null }) {
  const [pick, setPick] = useState(0)
  const [row, setRow] = useState<number | null>(null)
  if (!msg) return <p className="muted small">Waiting for the first frame…</p>
  const sel = msg.maps[Math.min(pick, msg.maps.length - 1)]
  const layers = Math.max(...msg.maps.map((m) => m.layer))
  return (
    <div className="attention">
      <p className="muted small">
        Each square is one attention head. A row is the position asking, a column is the position it looks at.
        {msg.causal ? ' The empty triangle is the causal mask: no position can look ahead.' : ''} Click one to enlarge it.
      </p>
      {msg.image && <Pixels b64={msg.image.pixels} h={msg.image.shape[0]} w={msg.image.shape[1]} c={msg.image.shape[2]} size={96} />}
      <div className="att-grid" style={{ gridTemplateColumns: `repeat(${msg.maps.length / layers}, auto)` }}>
        {msg.maps.map((m, i) => (
          <div key={i} className={i === pick ? 'on' : ''} onClick={() => { setPick(i); setRow(null) }}>
            <AttMap b64={m.map} t={msg.t} size={Math.min(110, 4 * msg.t)} />
            <span className="muted small">c{m.layer} · h{m.head}</span>
          </div>
        ))}
      </div>
      <div className="row">
        <div>
          <h3>Layer {sel.layer}, head {sel.head}</h3>
          <AttMap b64={sel.map} t={msg.t} size={Math.min(420, Math.max(200, 9 * msg.t))} onRow={setRow} row={row} />
        </div>
        {msg.tokens && (
          <div className="grow">
            <h3>Where each position looks</h3>
            <p className="muted small">Hover a row of the map (or {typeof msg.tokens[0] === 'number' ? 'the curve' : 'a character'}) to see where it attends.</p>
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
    <svg viewBox={`0 0 ${W} ${H}`} className="forecast" onMouseMove={(e) => {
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
export function ForecastView({ msg }: { msg: ForecastMsg | null }) {
  const [hover, setHover] = useState<number | null>(null)
  if (!msg) return <p className="muted small">Waiting for the first forecast…</p>
  const W = 900, H = 260, P = 34
  const hist = msg.history.length
  const n = hist + Math.max(msg.true.length, msg.rollout.length)
  const all = [...msg.history, ...msg.true, ...msg.one_step, ...msg.rollout].filter(Number.isFinite)
  let lo = Math.min(...all), hi = Math.max(...all)
  if (hi - lo < 1e-9) { lo -= 1; hi += 1 }
  const pad = (hi - lo) * 0.08
  lo -= pad; hi += pad
  const x = (i: number) => P + (i / Math.max(1, n - 1)) * (W - P - 8)
  const y = (v: number) => H - 20 - ((v - lo) / (hi - lo)) * (H - 30)
  const line = (vals: number[], off: number) => vals.map((v, i) => `${x(i + off).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
  const at = hover !== null ? hover - hist : null
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="forecast" onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect()
          const i = Math.round((((e.clientX - r.left) / r.width) * W - P) / (W - P - 8) * (n - 1))
          setHover(i >= 0 && i < n ? i : null)
        }}>
        <rect x={x(hist - msg.window)} y={8} width={x(hist) - x(hist - msg.window)} height={H - 28} fill={col('border')} />
        <text x={x(hist - msg.window) + 4} y={20} className="axis">ventana ({msg.window})</text>
        <line x1={x(hist)} x2={x(hist)} y1={8} y2={H - 20} stroke={col('axis')} strokeDasharray="4 3" />
        <text x={x(hist) + 4} y={20} className="axis">validation →</text>
        {[lo + pad, (lo + hi) / 2, hi - pad].map((v) => (
          <text key={v} x={2} y={y(v) + 4} className="axis">{fmt(v)}</text>
        ))}
        <polyline points={line(msg.history, 0)} fill="none" stroke={col('axis')} strokeWidth={1.3} />
        <polyline points={line(msg.true, hist)} fill="none" stroke={col('text')} strokeWidth={1.3} />
        <polyline points={line(msg.one_step, hist)} fill="none" stroke={col('c3')} strokeWidth={1.5} />
        <polyline points={line(msg.rollout, hist)} fill="none" stroke={col('c5')} strokeWidth={1.8} strokeDasharray="5 3" />
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={8} y2={H - 20} stroke={col('axis')} />}
      </svg>
      <div className="legend small">
        <span><i style={{ background: col('axis') }} />historia</span>
        <span><i style={{ background: col('text') }} />actual</span>
        <span title="Uses the real values in the window and predicts only the next one"><i style={{ background: col('c3') }} />one step ahead</span>
        <span title="Predicts, feeds its own prediction back in and keeps going, so errors add up"><i style={{ background: col('c5') }} />autoregressive (its own predictions)</span>
        <span className="muted">
          {hover !== null && (at !== null && at >= 0
            ? `t=${msg.start + hover} · actual ${fmt(msg.true[at])} · 1 step ${fmt(msg.one_step[at])} · autoreg. ${fmt(msg.rollout[at])}`
            : `t=${msg.start + hover} · ${fmt(msg.history[hover])}`)}
        </span>
      </div>
    </div>
  )
}

const fmt = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? '—' : Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(2))

/* ---------------------------------------------------------------------------------------------- embedding */
// Characters projected onto the 2 main directions of the embedding: similar roles end up close.
export function EmbeddingView({ msg }: { msg: EmbeddingMsg | null }) {
  if (!msg || msg.points.length === 0) return <p className="muted small">Waiting…</p>
  const W = 420, H = 320, P = 16
  const xs = msg.points.map((p) => p.x), ys = msg.points.map((p) => p.y)
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const sx = (v: number) => P + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * P)
  const sy = (v: number) => H - P - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * P)
  const color = (ch: string) => (/[0-9]/.test(ch) ? col('c1') : /[a-záéíóúñü]/.test(ch) ? col('c3') : /[A-ZÁÉÍÓÚÑÜ]/.test(ch) ? col('c4') : /\s/.test(ch) ? col('axis') : col('c5'))
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="embedding">
        {msg.points.map((p) => (
          <text key={p.ch} x={sx(p.x)} y={sy(p.y)} fill={color(p.ch)} textAnchor="middle" dominantBaseline="middle">{showCh(p.ch)}</text>
        ))}
      </svg>
      <div className="legend small">
        <span><i style={{ background: col('c1') }} />digits</span><span><i style={{ background: col('c3') }} />lowercase</span>
        <span><i style={{ background: col('c4') }} />uppercase</span><span><i style={{ background: col('c5') }} />symbols</span>
      </div>
    </div>
  )
}

/* ---------------------------------------------------------------------------------------------- generation */
// Interactive sampling from a finished language model; every character shows how sure the model was.
export function GeneratePanel({ runId, defaultPrompt }: { runId: string; defaultPrompt: string }) {
  const [prompt, setPrompt] = useState(() => defaultPrompt.split('\n').slice(-1)[0] || defaultPrompt)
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
  const step = focus !== null ? out?.steps?.[focus] : null
  return (
    <div className="generate">
      <div className="row-controls">
        <textarea className="grow prompt" rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} maxLength={2000}
          placeholder="Starting text (Ctrl/⌘+Enter to generate)" onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) go() }} />
        <label className="inline small" title="Higher is riskier and more varied, lower is more repetitive">temperature
          <input type="range" min={0.1} max={2} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
          <b>{temperature.toFixed(2)}</b></label>
        <label className="inline small" title="Only pick among the k most likely characters (0 = all)">top-k
          <input type="number" min={0} max={200} style={{ width: 56 }} value={topK} onChange={(e) => setTopK(Number(e.target.value))} /></label>
        <label className="inline small">largo
          <input type="number" min={1} max={600} style={{ width: 64 }} value={length} onChange={(e) => setLength(Number(e.target.value))} /></label>
        <button className="small" onClick={go} disabled={busy}>{busy ? 'Generating…' : 'Generate'}</button>
      </div>
      {err && <p className="error small">{err}</p>}
      {out && (
        <>
          <p className="muted small">Color shows how likely each chosen character was: green is confident, red is a guess. Hover to see the alternatives.</p>
          <pre className="textview gen">
            <span className="muted">{out.prompt}</span>
            {(out.steps ?? []).map((s, i) => (
              <span key={i} className={i === focus ? 'tok on' : 'tok'} onMouseEnter={() => setFocus(i)}
                style={{ background: probColor(s.p) }}>{s.ch}</span>
            ))}
          </pre>
          <div className="topk small">
            {step ? (
              <>
                <span className="muted">Character {(focus ?? 0) + 1}: chose “{showCh(step.ch)}” at {(100 * step.p).toFixed(1)}%
                  {step.top.some(([c]) => c === step.ch) ? '' : ' (a random pick outside the top 5)'}. Candidates:</span>
                {step.top.map(([ch, p]) => (
                  <span key={ch} className={ch === step.ch ? 'cand on' : 'cand'}>
                    <code>{showCh(ch)}</code><span className="bar" style={{ width: `${Math.max(2, 100 * p)}px` }} />{(100 * p).toFixed(1)} %
                  </span>
                ))}
              </>
            ) : <span className="muted">—</span>}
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
