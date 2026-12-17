import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type DatasetRow, type Run } from '../api'
import { Pixels } from './NetViews'
import { viridis } from './palette'
import { col, useTheme } from '../theme'
import { asButton } from '../a11y'

interface Explain {
  probs: number[]; classes: string[] | null; target: number; saliency: string; hw: number[]; channels: number
  gradcam: { map: string; layer: number; hw: number[] } | null
  layers: ({ block: number; type?: string; shape: number[]; kind: 'maps'; hw: number[]; channels: number[]; maps: string[] }
    | { block: number; type?: string; shape: number[]; kind: 'vector'; values: number[]; active: number })[]
}
interface ModelInfo { input_shape: number[]; classes: string[] | null }

const SIZE = 280
// layers that only rescale or switch off what the previous one produced: their picture repeats it
const ECHO = new Set(['batchnorm', 'activation', 'dropout', 'flatten'])
const TYPE_NAME: Record<string, string> = {
  conv: 'Convolution', pool: 'Pooling', globalpool: 'Global pooling', dense: 'Dense', residual: 'Residual block',
}
const decode = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))

/** Draw (or point the webcam at) something and see what a trained image classifier answers and why. */
export function DrawDemo() {
  const T = useTheme()
  const [runs, setRuns] = useState<Run[]>([])
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [runId, setRunId] = useState('')
  const [info, setInfo] = useState<ModelInfo | null>(null)
  const [ex, setEx] = useState<Explain | null>(null)
  const [input, setInput] = useState<string | null>(null)
  const [target, setTarget] = useState<number | null>(null)
  const [brush, setBrush] = useState(20)
  const [center, setCenter] = useState(true)
  const [cam, setCam] = useState(false)
  const [invert, setInvert] = useState(true)
  const [err, setErr] = useState<string | null>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const video = useRef<HTMLVideoElement>(null)
  const drawing = useRef(false)
  const last = useRef<[number, number] | null>(null)
  const busy = useRef(false)
  const pending = useRef(false)

  useEffect(() => {
    Promise.all([api.runs(), api.datasets()]).then(([r, l]) => {
      const images = new Set(l.datasets.filter((d) => d.kind === 'image').map((d) => d.id))
      const ok = r.filter((x) => x.kind === 'nn' && x.status === 'done' && images.has(String(x.config.dataset)))
      setRuns(ok); setDatasets(l.datasets)
      setRunId((cur) => cur || ok[0]?.id || '')
    }).catch(() => {})
  }, [])

  useEffect(() => {
    setInfo(null); setEx(null)
    if (runId) api.report(runId).then((r) => setInfo(r.model as ModelInfo)).catch(() => {})
  }, [runId])

  const clear = useCallback(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) return
    ctx.fillStyle = col('canvas'); ctx.fillRect(0, 0, SIZE, SIZE)
    setEx(null); setInput(null)
  }, [])
  useEffect(clear, [clear])

  // canvas (280×280) -> the model's input (H×W×C uint8), optionally centered by mass like MNIST
  const toInput = useCallback((): Uint8Array | null => {
    if (!info || !canvas.current) return null
    const [c, h, w] = info.input_shape
    const src = canvas.current
    let box: [number, number, number, number] | null = null
    if (center && c === 1) {
      const d = src.getContext('2d')!.getImageData(0, 0, SIZE, SIZE).data
      let x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1, mx = 0, my = 0, m = 0
      for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
        const v = d[(y * SIZE + x) * 4]
        if (v > 30) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); mx += x * v; my += y * v; m += v }
      }
      if (x1 < 0) return null
      const side = Math.max(x1 - x0, y1 - y0) / 0.7  // the ink fills ~70 % of the frame, as in MNIST
      const cx = mx / m, cy = my / m
      box = [cx - side / 2, cy - side / 2, side, side]
    }
    const small = document.createElement('canvas')
    small.width = w; small.height = h
    const sctx = small.getContext('2d')!
    sctx.fillStyle = col('canvas'); sctx.fillRect(0, 0, w, h)
    sctx.imageSmoothingQuality = 'high'
    if (box) sctx.drawImage(src, box[0], box[1], box[2], box[3], 0, 0, w, h)
    else sctx.drawImage(src, 0, 0, w, h)
    const px = sctx.getImageData(0, 0, w, h).data
    const out = new Uint8Array(h * w * c)
    for (let i = 0; i < h * w; i++) {
      if (c === 1) out[i] = Math.round((px[i * 4] + px[i * 4 + 1] + px[i * 4 + 2]) / 3)
      else for (let k = 0; k < 3; k++) out[i * 3 + k] = px[i * 4 + k]
    }
    return out
  }, [info, center])

  const ask = useCallback(async () => {
    if (!runId || !info) return
    if (busy.current) { pending.current = true; return }
    const px = toInput()
    if (!px) return
    busy.current = true
    const b64 = btoa(String.fromCharCode(...px))
    try {
      setEx(await api.explain(runId, b64, target))
      setInput(b64); setErr(null)
    } catch (e) { setErr((e as Error).message) } finally {
      busy.current = false
      if (pending.current) { pending.current = false; ask() }
    }
  }, [runId, info, target, toInput])
  useEffect(() => { if (input) ask() }, [target]) // eslint-disable-line react-hooks/exhaustive-deps
  const askRef = useRef(ask)
  askRef.current = ask

  // webcam: the browser keeps the video; only the small, downsampled image goes to the server
  useEffect(() => {
    if (!cam) return
    let stream: MediaStream | null = null
    let timer = 0
    navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } }).then((s) => {
      stream = s
      video.current!.srcObject = s
      video.current!.play()
      timer = window.setInterval(() => {
        const v = video.current, ctx = canvas.current?.getContext('2d')
        if (!v || !ctx || !v.videoWidth) return
        const side = Math.min(v.videoWidth, v.videoHeight)
        ctx.filter = `grayscale(${(info?.input_shape[0] ?? 1) === 1 ? 1 : 0}) ${invert ? 'invert(1)' : ''} contrast(1.6)`
        ctx.drawImage(v, (v.videoWidth - side) / 2, (v.videoHeight - side) / 2, side, side, 0, 0, SIZE, SIZE)
        ctx.filter = 'none'
        askRef.current()
      }, 350)
    }).catch((e) => { setErr(`Could not open the camera: ${e.message}`); setCam(false) })
    return () => { window.clearInterval(timer); stream?.getTracks().forEach((t) => t.stop()) }
  }, [T, cam, invert, info])

  function pos(e: React.PointerEvent): [number, number] {
    const r = canvas.current!.getBoundingClientRect()
    return [((e.clientX - r.left) / r.width) * SIZE, ((e.clientY - r.top) / r.height) * SIZE]
  }
  function stroke(e: React.PointerEvent) {
    if (!drawing.current || cam) return
    const ctx = canvas.current!.getContext('2d')!
    const p = pos(e)
    ctx.strokeStyle = e.buttons === 2 ? col('canvas') : col('text')
    ctx.lineWidth = e.buttons === 2 ? brush * 2 : brush
    ctx.lineCap = ctx.lineJoin = 'round'
    ctx.beginPath(); ctx.moveTo(...(last.current ?? p)); ctx.lineTo(...p); ctx.stroke()
    last.current = p
    ask()
  }

  const [c, h, w] = info?.input_shape ?? [1, 28, 28]
  const names = ex?.classes ?? info?.classes ?? []
  const order = ex ? ex.probs.map((p, i) => [p, i] as const).sort((a, b) => b[0] - a[0]) : []
  const dsName = (r: Run) => datasets.find((d) => d.id === r.config.dataset)?.name ?? String(r.config.dataset)
  const winner = ex ? names[ex.target] ?? String(ex.target) : ''
  return (
    <div className="bench">
      <aside className="bench-side">
        <div className="side-body">
          <section>
            <h3>Network</h3>
            <label>Image classifier
              <select value={runId} onChange={(e) => { setRunId(e.target.value); setTarget(null) }}>
                {runs.length === 0 && <option value="">None yet</option>}
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>{dsName(r)}
                    {r.summary?.accuracy !== undefined ? `, ${(100 * Number(r.summary.accuracy)).toFixed(1)}% right` : ''} ({r.id.slice(0, 6)})</option>
                ))}
              </select>
            </label>
            {runs.length === 0
              ? <p className="muted small">Train a network on an image dataset under Experiment, Neural networks. It shows up here when it finishes.</p>
              : info && <p className="muted small">It reads {h}×{w} {c === 3 ? 'color' : 'grayscale'} images and knows {names.length} classes.</p>}
          </section>
          <section>
            <h3>Your drawing</h3>
            <canvas ref={canvas} width={SIZE} height={SIZE} className="draw" role="img"
              aria-label="Drawing area: draw with the mouse, a finger or a pen; the camera button above is another way to give it an image" onContextMenu={(e) => e.preventDefault()}
              onPointerDown={(e) => { drawing.current = true; last.current = pos(e); canvas.current!.setPointerCapture(e.pointerId); stroke(e) }}
              onPointerMove={stroke} onPointerUp={() => { drawing.current = false; last.current = null; ask() }} />
            <video ref={video} hidden muted playsInline />
            <p className="muted small">Draw with the mouse. The right button erases.</p>
            <div className="draw-tools">
              <button className="small ghost" onClick={clear} disabled={cam}>Clear</button>
              <label className="inline small">Brush<input type="range" min={6} max={40} value={brush} onChange={(e) => setBrush(Number(e.target.value))} /></label>
            </div>
            {c === 1 && <label className="check small"><input type="checkbox" checked={center} onChange={(e) => setCenter(e.target.checked)} />
              Center and resize it like the training images</label>}
          </section>
          <section>
            <h3>Camera</h3>
            <button className="small" onClick={() => setCam(!cam)}>{cam ? 'Stop the camera' : 'Use the camera instead'}</button>
            {cam && <label className="check small"><input type="checkbox" checked={invert} onChange={(e) => setInvert(e.target.checked)} />
              Invert, for dark ink on light paper</label>}
            <p className="muted small">The video stays in your browser. Only the small image the network reads is sent.</p>
          </section>
          {err && <p className="error small">{err}</p>}
        </div>
      </aside>

      <section className="bench-main">
        {!ex && (
          <div className="empty-state">
            <h2>Draw something for the network</h2>
            <p>Draw a digit or an object from the classes it knows on the left. You will see its answer, the pixels it paid
              attention to and what each of its layers picked out.</p>
          </div>
        )}
        {ex && (
          <>
            <div className="card">
              <h3 className="card-title">Its answer</h3>
              <p className="card-sub">How sure it is of each class. Click a class to see why it would pick that one instead.</p>
              <div className="probs">
                {order.slice(0, 10).map(([p, i]) => (
                  <div key={i} className={i === ex.target ? 'on' : ''} onClick={() => setTarget(i === target ? null : i)} {...asButton} aria-pressed={i === ex.target}>
                    <span className="name">{names[i] ?? i}</span>
                    <span className="bar-track"><span className="bar" style={{ width: `${Math.max(1, p * 100)}%` }} /></span>
                    <span className="pct">{(100 * p).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="card">
              <h3 className="card-title">Why “{winner}”</h3>
              <div className="explain-maps">
                <figure><Pixels b64={input!} h={h} w={w} c={c} size={200} />
                  <figcaption><b>What it reads</b>Your drawing shrunk to {h}×{w}.</figcaption></figure>
                <figure><Overlay base={input!} heat={ex.saliency} h={h} w={w} c={c} />
                  <figcaption><b>Sensitive pixels</b>Bright pixels would change the answer most if you drew on them.</figcaption></figure>
                {ex.gradcam && <figure><Overlay base={input!} heat={ex.gradcam.map} h={h} w={w} c={c} />
                  <figcaption><b>Evidence (Grad-CAM)</b>Areas of the last layer that still keeps an image that count in favor of “{winner}”.</figcaption></figure>}
              </div>
            </div>
            <div className="card">
              <h3 className="card-title">What each layer sees</h3>
              <p className="card-sub">The image goes through these layers from top to bottom. For the ones that still keep an image, the
                8 filters that react most to your drawing, bright where they fire. For dense layers, one bar per neuron. Layers that only
                rescale the previous one are left out.</p>
              {ex.layers.filter((l) => !ECHO.has(l.type ?? '')).map((l) => (
                <div key={l.block} className="layer-row">
                  <span className="layer-name">{TYPE_NAME[l.type ?? ''] ?? 'Layer'} <span className="muted">layer {l.block}, {l.kind === 'maps' ? `${l.shape[0]} filters of ${l.hw[0]}×${l.hw[1]}` : `${l.values.length} neurons`}</span></span>
                  {l.kind === 'maps'
                    ? l.maps.map((m, j) => <Pixels key={j} b64={m} h={l.hw[0]} w={l.hw[1]} colormap size={Math.min(80, Math.max(48, l.hw[0] * 5))} title={`filter ${l.channels[j]}`} />)
                    : <Strip values={l.values} />}
                </div>
              ))}
            </div>
          </>
        )}
      </section>
    </div>
  )
}

function Overlay({ base, heat, h, w, c }: { base: string; heat: string; h: number; w: number; c: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const b = decode(base), m = decode(heat)
    const ctx = ref.current!.getContext('2d')!
    const img = ctx.createImageData(w, h)
    for (let i = 0; i < w * h; i++) {
      const g = c === 3 ? (b[i * 3] + b[i * 3 + 1] + b[i * 3 + 2]) / 3 : b[i]
      const t = m[i] / 255
      const [r, gg, bb] = viridis(t)
      const a = 0.25 + 0.75 * t
      img.data[i * 4] = g * 0.35 * (1 - a) + r * a
      img.data[i * 4 + 1] = g * 0.35 * (1 - a) + gg * a
      img.data[i * 4 + 2] = g * 0.35 * (1 - a) + bb * a
      img.data[i * 4 + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [base, heat, h, w, c])
  return <canvas ref={ref} width={w} height={h} role="img" aria-label="Your drawing with the pixels that pushed the answer most lit up"
    style={{ width: 200, height: 200, imageRendering: 'pixelated' }} />
}

function Strip({ values }: { values: number[] }) {
  const max = Math.max(1e-6, ...values.map(Math.abs))
  return (
    <div className="strip" title={`${values.length} neurons`}>
      {values.map((v, i) => <span key={i} style={{ height: `${(100 * Math.abs(v)) / max}%`, background: v >= 0 ? col('c2') : col('c1') }} />)}
    </div>
  )
}
