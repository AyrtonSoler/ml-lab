import { useEffect, useRef, useState } from 'react'
import { gauss, mulberry32 } from './figure'
import type { P } from './plane'

/** A small neural network in plain TypeScript for the Learn figures: dense layers, an activation, softmax output,
 *  cross-entropy, backpropagation, SGD/momentum/Adam, weight decay and dropout. Small enough to train in the page. */

export type ActName = 'sigmoid' | 'tanh' | 'relu' | 'leaky_relu' | 'gelu' | 'silu'

const sig = (z: number) => 1 / (1 + Math.exp(-z))
const geluF = (z: number) => 0.5 * z * (1 + Math.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))
export const ACT: Record<ActName, { f: (z: number) => number; d: (z: number) => number }> = {
  sigmoid: { f: sig, d: (z) => { const s = sig(z); return s * (1 - s) } },
  tanh: { f: Math.tanh, d: (z) => 1 - Math.tanh(z) ** 2 },
  relu: { f: (z) => (z > 0 ? z : 0), d: (z) => (z > 0 ? 1 : 0) },
  leaky_relu: { f: (z) => (z > 0 ? z : 0.01 * z), d: (z) => (z > 0 ? 1 : 0.01) },
  gelu: { f: geluF, d: (z) => (geluF(z + 1e-4) - geluF(z - 1e-4)) / 2e-4 },
  silu: { f: (z) => z * sig(z), d: (z) => { const s = sig(z); return s + z * s * (1 - s) } },
}
const reluLike = (a: ActName) => a === 'relu' || a === 'leaky_relu' || a === 'gelu' || a === 'silu'

export type Optim = 'sgd' | 'momentum' | 'adam'
export type TrainOpts = { lr: number; optimizer?: Optim; weightDecay?: number; dropout?: number }

export class Net {
  sizes: number[]
  act: ActName
  W: Float64Array[] = []
  b: Float64Array[] = []
  private m: Float64Array[] = []
  private v: Float64Array[] = []
  private t = 0
  private rand: () => number

  constructor(sizes: number[], act: ActName, seed = 1, initScale = 1) {
    this.sizes = sizes; this.act = act
    this.rand = mulberry32(seed)
    for (let l = 0; l < sizes.length - 1; l++) {
      const fin = sizes[l], fout = sizes[l + 1]
      const std = initScale * Math.sqrt((reluLike(act) ? 2 : 1) / fin)
      this.W.push(Float64Array.from({ length: fin * fout }, () => gauss(this.rand) * std))
      this.b.push(new Float64Array(fout))
    }
    const all = [...this.W, ...this.b]
    this.m = all.map((a) => new Float64Array(a.length))
    this.v = all.map((a) => new Float64Array(a.length))
  }

  get params() { return this.W.reduce((s, w) => s + w.length, 0) + this.b.reduce((s, b) => s + b.length, 0) }

  /** Values of every layer for one input. `zs[l]` before the activation, `as[l]` after (as[0] is the input). */
  forward(x: number[], dropout = 0) {
    const as: Float64Array[] = [Float64Array.from(x)], zs: Float64Array[] = [], masks: (Float64Array | null)[] = []
    const L = this.W.length
    for (let l = 0; l < L; l++) {
      const fin = this.sizes[l], fout = this.sizes[l + 1], a = as[l], W = this.W[l]
      const z = new Float64Array(fout)
      for (let j = 0; j < fout; j++) {
        let s = this.b[l][j]
        for (let i = 0; i < fin; i++) s += W[j * fin + i] * a[i]
        z[j] = s
      }
      zs.push(z)
      if (l === L - 1) { as.push(z); masks.push(null); break }
      const h = z.map(ACT[this.act].f)
      let mask: Float64Array | null = null
      if (dropout > 0) {
        mask = Float64Array.from({ length: fout }, () => (this.rand() < dropout ? 0 : 1 / (1 - dropout)))
        for (let j = 0; j < fout; j++) h[j] *= mask[j]
      }
      masks.push(mask)
      as.push(h)
    }
    return { zs, as, masks }
  }

  /** Class probabilities (softmax of the last layer). */
  predict(x: number[]) {
    const out = this.forward(x).as.at(-1)!
    const m = Math.max(...out), e = Array.from(out, (v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0)
    return e.map((v) => v / s)
  }

  /** One full-batch step on 2D points. Returns the mean cross-entropy before the step. */
  step(pts: P[], o: TrainOpts) {
    const L = this.W.length
    const gW = this.W.map((w) => new Float64Array(w.length)), gb = this.b.map((b) => new Float64Array(b.length))
    let loss = 0
    for (const p of pts) {
      const { zs, as, masks } = this.forward([p.x, p.y], o.dropout ?? 0)
      const out = as[L], m = Math.max(...out)
      const e = Array.from(out, (v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0)
      let d = Float64Array.from(e, (v, k) => v / s - (k === p.c ? 1 : 0))
      loss -= Math.log(Math.max(1e-12, e[p.c] / s))
      for (let l = L - 1; l >= 0; l--) {
        const fin = this.sizes[l], fout = this.sizes[l + 1], a = as[l]
        for (let j = 0; j < fout; j++) {
          gb[l][j] += d[j]
          for (let i = 0; i < fin; i++) gW[l][j * fin + i] += d[j] * a[i]
        }
        if (l === 0) break
        const prev = new Float64Array(fin)
        for (let i = 0; i < fin; i++) {
          let s2 = 0
          for (let j = 0; j < fout; j++) s2 += this.W[l][j * fin + i] * d[j]
          const mk = masks[l - 1]
          prev[i] = s2 * ACT[this.act].d(zs[l - 1][i]) * (mk ? mk[i] : 1)
        }
        d = prev
      }
    }
    const n = pts.length
    this.apply([...gW, ...gb].map((g) => g.map((v) => v / n)), o)
    return loss / n
  }

  private apply(grads: Float64Array[], o: TrainOpts) {
    const params = [...this.W, ...this.b], wd = o.weightDecay ?? 0, opt = o.optimizer ?? 'adam'
    this.t++
    params.forEach((p, k) => {
      const g = grads[k], m = this.m[k], v = this.v[k], isW = k < this.W.length
      for (let i = 0; i < p.length; i++) {
        let gi = g[i]
        if (isW && wd && opt !== 'adam') gi += wd * p[i]
        if (opt === 'sgd') p[i] -= o.lr * gi
        else if (opt === 'momentum') { m[i] = 0.9 * m[i] + gi; p[i] -= o.lr * m[i] }
        else {
          m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi
          const mh = m[i] / (1 - 0.9 ** this.t), vh = v[i] / (1 - 0.999 ** this.t)
          p[i] -= o.lr * (mh / (Math.sqrt(vh) + 1e-8) + (isW ? wd * p[i] : 0)) // decoupled decay, as in AdamW
        }
      }
    })
  }

  /** The value of one hidden unit for an input: for drawing what a single neuron responds to. */
  unit(x: number[], layer: number, j: number) {
    return this.forward(x).as[layer + 1][j]
  }

  weightNorm() { return Math.sqrt(this.W.reduce((s, w) => s + w.reduce((a, v) => a + v * v, 0), 0)) }
}

export function accuracyNet(net: Net, pts: P[]) {
  let ok = 0
  for (const p of pts) { const q = net.predict([p.x, p.y]); if (q.indexOf(Math.max(...q)) === p.c) ok++ }
  return pts.length ? ok / pts.length : 0
}

/** Runs training steps on a timer while `running`, and re-renders a few times a second. */
export function useTrainer(make: () => Net, pts: P[], opts: TrainOpts, deps: unknown[], stepsPerTick = 4, maxSteps = 3000) {
  const net = useRef<Net>(make())
  const [, setTick] = useState(0)
  const [running, setRunning] = useState(false)
  const info = useRef({ step: 0, loss: NaN })
  const optsRef = useRef(opts)
  optsRef.current = opts

  const reset = () => { net.current = make(); info.current = { step: 0, loss: NaN }; setTick((t) => t + 1) }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { reset(); setRunning(false) }, deps)
  useEffect(() => {
    if (!running) return
    const id = setInterval(() => {
      for (let k = 0; k < stepsPerTick && info.current.step < maxSteps; k++) {
        info.current.loss = net.current.step(pts, optsRef.current)
        info.current.step++
      }
      if (info.current.step >= maxSteps) setRunning(false)
      setTick((t) => t + 1)
    }, 30)
    return () => clearInterval(id)
  }, [running, pts, stepsPerTick, maxSteps])

  return { net: net.current, step: info.current.step, loss: info.current.loss, running, setRunning, reset }
}

/* ------------------------------------------------------------ a deep random network, for initialization and batch norm */

export type LayerStat = { std: number; hist: number[]; zStd: number; zHist: number[]; dead: number; grad: number }

/** Standard deviation of a batch of values, and their histogram in 30 bins over [-3, 3] as shares of the total. */
function spread(rows: Float64Array[]) {
  let n = 0, sum = 0, sq = 0
  const hist = new Array(30).fill(0)
  for (const v of rows) for (const x of v) {
    n++; sum += x; sq += x * x
    const k = Math.floor(((x + 3) / 6) * 30)
    if (k >= 0 && k < 30) hist[k]++
  }
  const mean = sum / n
  return { std: Math.sqrt(Math.max(0, sq / n - mean * mean)), hist: hist.map((h) => h / n) }
}

/** Sends a batch of random inputs through `depth` dense layers of `width` units with random weights of standard
 *  deviation scale/√width, optionally normalizing each layer over the batch, then sends a random gradient back.
 *  Returns, for each layer, the spread of its outputs and of the values going into its activation (after batch
 *  norm, when on), histograms of both over [-3, 3], the share of units that are
 *  zero for every input, and the typical size (root mean square) of the gradient that reaches it on the way back. */
export function deepStats(depth: number, width: number, act: ActName, scale: number, bn: boolean, seed = 3, batch = 200): LayerStat[] {
  const r = mulberry32(seed)
  let a: Float64Array[] = Array.from({ length: batch }, () => Float64Array.from({ length: width }, () => gauss(r)))
  const Ws: Float64Array[] = [], zs: Float64Array[][] = [], stds: number[][] = []
  const out: LayerStat[] = []
  for (let l = 0; l < depth; l++) {
    const W = Float64Array.from({ length: width * width }, () => (gauss(r) * scale) / Math.sqrt(width))
    Ws.push(W)
    const z = a.map((x) => {
      const o = new Float64Array(width)
      for (let j = 0; j < width; j++) { let s = 0; for (let i = 0; i < width; i++) s += W[j * width + i] * x[i]; o[j] = s }
      return o
    })
    const sd = new Array(width).fill(1)
    if (bn) {
      for (let j = 0; j < width; j++) {
        let m = 0; for (const v of z) m += v[j]; m /= batch
        let q = 0; for (const v of z) q += (v[j] - m) ** 2
        const s = Math.sqrt(q / batch + 1e-5)
        sd[j] = s
        for (const v of z) v[j] = (v[j] - m) / s
      }
    }
    stds.push(sd); zs.push(z)
    a = z.map((v) => v.map(ACT[act].f))
    const outSpread = spread(a), inSpread = spread(z)
    let dead = 0
    for (let j = 0; j < width; j++) if (a.every((v) => Math.abs(v[j]) < 1e-9)) dead++
    out.push({ std: outSpread.std, hist: outSpread.hist, zStd: inSpread.std, zHist: inSpread.hist, dead: dead / width, grad: 0 })
  }
  // backward: a random gradient at the top, pushed down layer by layer (batch norm treated as a fixed rescaling)
  let g: Float64Array[] = Array.from({ length: batch }, () => Float64Array.from({ length: width }, () => gauss(r)))
  for (let l = depth - 1; l >= 0; l--) {
    const gz = g.map((v, n) => v.map((gv, j) => (gv * ACT[act].d(zs[l][n][j])) / stds[l][j]))
    let sq = 0
    for (const v of gz) for (let j = 0; j < width; j++) sq += v[j] * v[j]
    out[l].grad = Math.sqrt(sq / (batch * width))
    const W = Ws[l]
    g = gz.map((v) => {
      const o = new Float64Array(width)
      for (let i = 0; i < width; i++) { let s = 0; for (let j = 0; j < width; j++) s += W[j * width + i] * v[j]; o[i] = s }
      return o
    })
  }
  return out
}
