import { useEffect, useRef, useState } from 'react'
import { hexToRgb, theme } from '../../theme'

/** A real 2-16-16-3 network trained in the browser (tanh, softmax, Adam) on a three-arm spiral. It draws its
 *  decision regions every frame, restarts on a new spiral once it has learned one, and only runs while visible. */

const H1 = 16, H2 = 16, K = 3, N = 100 * K, GRID = 64

function rng(seed: number) {
  let s = seed >>> 0
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32)
}
function gauss(r: () => number) {
  return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r())
}

function spiral(seed: number) {
  const r = rng(seed), x = new Float32Array(N * 2), y = new Uint8Array(N)
  const turn = 0.8 + r() * 0.5
  for (let k = 0; k < K; k++) {
    for (let i = 0; i < N / K; i++) {
      const t = i / (N / K), j = k * (N / K) + i
      const a = (k * 2 * Math.PI) / K + t * turn * 2 * Math.PI + gauss(r) * 0.18
      x[2 * j] = t * Math.cos(a) * 0.92; x[2 * j + 1] = t * Math.sin(a) * 0.92; y[j] = k
    }
  }
  return { x, y }
}

class Net {
  // layer sizes 2 -> H1 -> H2 -> K, weights stored row-major [out][in]
  p: Float32Array[]; m: Float32Array[]; v: Float32Array[]; t = 0
  constructor(seed: number) {
    const r = rng(seed), shapes = [[H1, 2], [H1], [H2, H1], [H2], [K, H2], [K]]
    this.p = shapes.map(([o, i]) => Float32Array.from({ length: o * (i ?? 1) }, () => (i ? gauss(r) * Math.sqrt(1 / i) : 0)))
    this.m = this.p.map((a) => new Float32Array(a.length)); this.v = this.p.map((a) => new Float32Array(a.length))
  }
  /** Forward for one point; returns class scores and keeps hidden activations in the given buffers. */
  fwd(x0: number, x1: number, h1: Float32Array, h2: Float32Array, out: Float32Array) {
    const [W1, b1, W2, b2, W3, b3] = this.p
    for (let i = 0; i < H1; i++) h1[i] = Math.tanh(W1[2 * i] * x0 + W1[2 * i + 1] * x1 + b1[i])
    for (let i = 0; i < H2; i++) { let s = b2[i]; for (let j = 0; j < H1; j++) s += W2[i * H1 + j] * h1[j]; h2[i] = Math.tanh(s) }
    for (let i = 0; i < K; i++) { let s = b3[i]; for (let j = 0; j < H2; j++) s += W3[i * H2 + j] * h2[j]; out[i] = s }
  }
  /** One full-batch Adam step; returns accuracy on the batch. */
  step(x: Float32Array, y: Uint8Array, lr: number): number {
    const g = this.p.map((a) => new Float32Array(a.length))
    const [, , W2, , W3] = this.p
    const h1 = new Float32Array(H1), h2 = new Float32Array(H2), o = new Float32Array(K)
    const d3 = new Float32Array(K), d2 = new Float32Array(H2), d1 = new Float32Array(H1)
    let correct = 0
    for (let n = 0; n < N; n++) {
      const a = x[2 * n], b = x[2 * n + 1]
      this.fwd(a, b, h1, h2, o)
      let mx = -Infinity, arg = 0
      for (let i = 0; i < K; i++) if (o[i] > mx) { mx = o[i]; arg = i }
      if (arg === y[n]) correct++
      let z = 0
      for (let i = 0; i < K; i++) { d3[i] = Math.exp(o[i] - mx); z += d3[i] }
      for (let i = 0; i < K; i++) d3[i] = (d3[i] / z - (i === y[n] ? 1 : 0)) / N
      for (let i = 0; i < K; i++) { for (let j = 0; j < H2; j++) g[4][i * H2 + j] += d3[i] * h2[j]; g[5][i] += d3[i] }
      for (let j = 0; j < H2; j++) { let s = 0; for (let i = 0; i < K; i++) s += W3[i * H2 + j] * d3[i]; d2[j] = s * (1 - h2[j] * h2[j]) }
      for (let i = 0; i < H2; i++) { for (let j = 0; j < H1; j++) g[2][i * H1 + j] += d2[i] * h1[j]; g[3][i] += d2[i] }
      for (let j = 0; j < H1; j++) { let s = 0; for (let i = 0; i < H2; i++) s += W2[i * H1 + j] * d2[i]; d1[j] = s * (1 - h1[j] * h1[j]) }
      for (let i = 0; i < H1; i++) { g[0][2 * i] += d1[i] * a; g[0][2 * i + 1] += d1[i] * b; g[1][i] += d1[i] }
    }
    this.t++
    const b1c = 1 - 0.9 ** this.t, b2c = 1 - 0.999 ** this.t
    for (let k = 0; k < this.p.length; k++) {
      const P = this.p[k], M = this.m[k], V = this.v[k], G = g[k]
      for (let i = 0; i < P.length; i++) {
        M[i] = 0.9 * M[i] + 0.1 * G[i]; V[i] = 0.999 * V[i] + 0.001 * G[i] * G[i]
        P[i] -= (lr * M[i] / b1c) / (Math.sqrt(V[i] / b2c) + 1e-8)
      }
    }
    return correct / N
  }
}

export function HeroNet() {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [stats, setStats] = useState({ step: 0, acc: 0 })

  useEffect(() => {
    const cv = canvas.current!
    const ctx = cv.getContext('2d')!
    const off = document.createElement('canvas'); off.width = GRID; off.height = GRID
    const octx = off.getContext('2d')!
    const img = octx.createImageData(GRID, GRID)
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let seed = 1 + Math.floor(Math.random() * 1000)
    let data = spiral(seed), net = new Net(seed), step = 0, acc = 0, doneAt = 0
    let visible = true, raf = 0
    const h1 = new Float32Array(H1), h2 = new Float32Array(H2), o = new Float32Array(K)

    function draw() {
      const t = theme(), S = cv.width, cols = t.series.slice(0, K), bg = hexToRgb(t.canvas)
      for (let gy = 0; gy < GRID; gy++) {
        for (let gx = 0; gx < GRID; gx++) {
          net.fwd((gx / (GRID - 1)) * 2 - 1, 1 - (gy / (GRID - 1)) * 2, h1, h2, o)
          let mx = -Infinity, arg = 0, z = 0
          for (let i = 0; i < K; i++) if (o[i] > mx) { mx = o[i]; arg = i }
          for (let i = 0; i < K; i++) z += Math.exp(o[i] - mx)
          const conf = 1 / z, a = (t.dark ? 0.26 : 0.2) * Math.max(0, (conf - 1 / K) / (1 - 1 / K)) + 0.03
          const c = cols[arg], p = 4 * (gy * GRID + gx)
          img.data[p] = c[0] * a + bg[0] * (1 - a); img.data[p + 1] = c[1] * a + bg[1] * (1 - a)
          img.data[p + 2] = c[2] * a + bg[2] * (1 - a); img.data[p + 3] = 255
        }
      }
      octx.putImageData(img, 0, 0)
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(off, 0, 0, S, S)
      for (let n = 0; n < N; n++) {
        const px = ((data.x[2 * n] + 1) / 2) * S, py = ((1 - data.x[2 * n + 1]) / 2) * S
        ctx.beginPath(); ctx.arc(px, py, S / 120, 0, 2 * Math.PI)
        const c = cols[data.y[n]]
        ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fill()
        ctx.lineWidth = 1; ctx.strokeStyle = t.canvas; ctx.stroke()
      }
    }

    function restart() {
      seed += 1; data = spiral(seed); net = new Net(seed); step = 0; acc = 0; doneAt = 0
    }

    function frame(now: number) {
      raf = requestAnimationFrame(frame)
      if (!visible) return
      if (doneAt) { if (now - doneAt > 2500) restart(); else return }
      for (let i = 0; i < 4; i++) { acc = net.step(data.x, data.y, 0.02); step++ }
      draw()
      setStats({ step, acc })
      if ((acc > 0.985 && step > 400) || step > 4000) doneAt = now
    }

    const size = () => { const r = cv.getBoundingClientRect(); cv.width = Math.round(r.width * devicePixelRatio); cv.height = cv.width; draw() }
    size()
    const ro = new ResizeObserver(size); ro.observe(cv)
    const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting && !document.hidden }); io.observe(cv)
    const onVis = () => { visible = !document.hidden }
    document.addEventListener('visibilitychange', onVis)
    if (reduce) {
      while (step < 1500 && acc < 0.985) { acc = net.step(data.x, data.y, 0.02); step++ }
      draw(); setStats({ step, acc })
    } else {
      raf = requestAnimationFrame(frame)
    }
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); document.removeEventListener('visibilitychange', onVis) }
  }, [])

  return (
    <figure className="hero-net">
      <canvas ref={canvas} role="img" aria-label="A neural network learning to separate three spiral arms" />
      <figcaption>
        <span>Training in your browser right now</span>
        <span className="mono">step {stats.step.toLocaleString()} · {(100 * stats.acc).toFixed(0)}% correct</span>
      </figcaption>
    </figure>
  )
}
