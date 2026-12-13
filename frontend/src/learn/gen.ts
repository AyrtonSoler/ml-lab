/* Small autoencoders for the Generative models topics: points in a plane squeezed into one or two numbers. */
import { useEffect, useRef, useState } from 'react'
import { gauss, mulberry32 } from './figure'

/** A dense network with tanh hidden layers and a linear output, trained with Adam on gradients you hand it. */
export class MLP {
  sizes: number[]
  W: Float64Array[] = []
  b: Float64Array[] = []
  private gW: Float64Array[] = []
  private gb: Float64Array[] = []
  private m: Float64Array[] = []
  private v: Float64Array[] = []
  private t = 0

  constructor(sizes: number[], rand: () => number) {
    this.sizes = sizes
    for (let l = 0; l + 1 < sizes.length; l++) {
      const a = sizes[l], b = sizes[l + 1], s = Math.sqrt(1 / a)
      this.W.push(Float64Array.from({ length: a * b }, () => gauss(rand) * s))
      this.b.push(new Float64Array(b))
    }
    const zeros = () => [...this.W, ...this.b].map((x) => new Float64Array(x.length))
    this.gW = zeros().slice(0, this.W.length); this.gb = zeros().slice(this.W.length)
    this.m = zeros(); this.v = zeros()
  }

  /** Activations of every layer; the last one is the output. */
  forward(x: ArrayLike<number>): Float64Array[] {
    const acts = [Float64Array.from(x)]
    for (let l = 0; l < this.W.length; l++) {
      const a = this.sizes[l], n = this.sizes[l + 1], h = acts[l], out = new Float64Array(n), last = l === this.W.length - 1
      for (let j = 0; j < n; j++) {
        let z = this.b[l][j]
        for (let i = 0; i < a; i++) z += this.W[l][j * a + i] * h[i]
        out[j] = last ? z : Math.tanh(z)
      }
      acts.push(out)
    }
    return acts
  }

  out(x: ArrayLike<number>) { const a = this.forward(x); return a[a.length - 1] }

  /** Adds the gradients for one sample, given d loss / d output, and returns d loss / d input. */
  backward(acts: Float64Array[], dOut: ArrayLike<number>): Float64Array {
    let d = Float64Array.from(dOut)
    for (let l = this.W.length - 1; l >= 0; l--) {
      const a = this.sizes[l], n = this.sizes[l + 1], h = acts[l], dh = new Float64Array(a)
      for (let j = 0; j < n; j++) {
        this.gb[l][j] += d[j]
        for (let i = 0; i < a; i++) { this.gW[l][j * a + i] += d[j] * h[i]; dh[i] += d[j] * this.W[l][j * a + i] }
      }
      if (l > 0) for (let i = 0; i < a; i++) dh[i] *= 1 - h[i] * h[i]
      d = dh
    }
    return d
  }

  /** One Adam step on the gradients added since the last step, scaled by 1/n, then clears them. */
  step(lr: number, n: number) {
    this.t++
    const ps = [...this.W, ...this.b], gs = [...this.gW, ...this.gb]
    const c1 = 1 - 0.9 ** this.t, c2 = 1 - 0.999 ** this.t
    ps.forEach((p, k) => {
      const g = gs[k], m = this.m[k], v = this.v[k]
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] / n
        m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi
        p[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + 1e-8)
        g[i] = 0
      }
    })
  }
}

export type Pt = [number, number]

/** Points along a wave, the shape both autoencoder figures use. t runs from -1.3 to 1.3. */
export const wave = (t: number): Pt => [t, 0.55 * Math.sin(2.2 * t)]

export function waveData(n: number, seed: number, noise = 0.04): Pt[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => {
    const [x, y] = wave(-1.3 + 2.6 * r())
    return [x + gauss(r) * noise, y + gauss(r) * noise] as Pt
  })
}

/** Three groups along the same wave, for the VAE figure. Returns the points and their group. */
export function clusterData(n: number, seed: number): { p: Pt; c: number }[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, (_, i) => {
    const c = i % 3, [x, y] = wave(-1.05 + 1.05 * c + gauss(r) * 0.07)
    return { p: [x + gauss(r) * 0.03, y + gauss(r) * 0.03] as Pt, c }
  })
}

/** A plain autoencoder: 2 numbers in, `code` numbers in the middle, 2 numbers out. hidden=0 makes it linear. */
export class AE {
  enc: MLP
  dec: MLP
  code: number
  constructor(code: number, hidden: number, seed: number) {
    const r = mulberry32(seed)
    this.code = code
    this.enc = new MLP(hidden ? [2, hidden, code] : [2, code], r)
    this.dec = new MLP(hidden ? [code, hidden, 2] : [code, 2], r)
  }
  encode(p: Pt) { return Array.from(this.enc.out(p)) }
  decode(z: number[]): Pt { const o = this.dec.out(z); return [o[0], o[1]] }
  /** One full-batch step; returns the mean squared reconstruction error. */
  train(pts: Pt[], lr = 0.01) {
    let loss = 0
    for (const p of pts) {
      const ea = this.enc.forward(p), z = ea[ea.length - 1], da = this.dec.forward(z), o = da[da.length - 1]
      const d = [o[0] - p[0], o[1] - p[1]]
      loss += d[0] * d[0] + d[1] * d[1]
      const dz = this.dec.backward(da, [2 * d[0], 2 * d[1]])
      this.enc.backward(ea, dz)
    }
    this.enc.step(lr, pts.length); this.dec.step(lr, pts.length)
    return loss / pts.length
  }
}

/** A variational autoencoder with a one-number code. The encoder gives a mean and a log-variance. */
export class VAE {
  enc: MLP
  dec: MLP
  private r: () => number
  constructor(hidden: number, seed: number) {
    const r = mulberry32(seed)
    this.r = mulberry32(seed + 99)
    this.enc = new MLP([2, hidden, 2], r)
    this.dec = new MLP([1, hidden, 2], r)
  }
  encode(p: Pt) { const o = this.enc.out(p); return { mu: o[0], logvar: o[1] } }
  decode(z: number): Pt { const o = this.dec.out([z]); return [o[0], o[1]] }
  /**
   * One full-batch step. The reconstruction error is weighted as a Gaussian with spread `sigma`, and the KL term by `beta`.
   * beta = 0 turns it into an autoencoder that only adds noise to the code. Returns the mean squared error and the KL.
   */
  train(pts: Pt[], beta: number, lr = 0.01, sigma = 0.1) {
    let mse = 0, kl = 0
    const w = 1 / (sigma * sigma)
    for (const p of pts) {
      const ea = this.enc.forward(p), [mu, lv0] = ea[ea.length - 1]
      const lv = Math.max(-12, Math.min(6, lv0)), sd = Math.exp(0.5 * lv), eps = gauss(this.r), z = mu + sd * eps
      const da = this.dec.forward([z]), o = da[da.length - 1]
      const d = [o[0] - p[0], o[1] - p[1]]
      mse += d[0] * d[0] + d[1] * d[1]
      kl += 0.5 * (mu * mu + Math.exp(lv) - 1 - lv)
      const dz = this.dec.backward(da, [w * d[0], w * d[1]])[0]
      // z = mu + exp(lv/2)·eps, and KL = ½(mu² + e^lv − 1 − lv)
      const dmu = dz + beta * mu
      const dlv = dz * eps * 0.5 * sd + beta * 0.5 * (Math.exp(lv) - 1)
      this.enc.backward(ea, [dmu, lv0 === lv ? dlv : 0])
    }
    this.enc.step(lr, pts.length); this.dec.step(lr, pts.length)
    return { mse: mse / pts.length, kl: kl / pts.length }
  }
}

/** Runs `step` a few times per frame while `running`, up to `max` steps; `reset` rebuilds the model. */
export function useSteps<M>(make: () => M, step: (m: M) => number, deps: unknown[], perTick = 20, max = 1500) {
  const model = useRef<M>(null as M)
  if (model.current === null) model.current = make()
  const [, setTick] = useState(0)
  const [running, setRunning] = useState(false)
  const info = useRef({ step: 0, loss: NaN })
  const stepRef = useRef(step)
  stepRef.current = step
  const reset = () => { model.current = make(); info.current = { step: 0, loss: NaN }; setTick((t) => t + 1) }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { reset(); setRunning(false) }, deps)
  useEffect(() => {
    if (!running) return
    const id = setInterval(() => {
      for (let k = 0; k < perTick && info.current.step < max; k++) { info.current.loss = stepRef.current(model.current); info.current.step++ }
      if (info.current.step >= max) setRunning(false)
      setTick((t) => t + 1)
    }, 30)
    return () => clearInterval(id)
  }, [running, perTick, max])
  return { model: model.current, step: info.current.step, loss: info.current.loss, running, setRunning, reset, max }
}
