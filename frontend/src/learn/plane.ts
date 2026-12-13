import { rgb, type Theme } from '../theme'
import { dot, gauss, mulberry32, scale } from './figure'

/** Shared pieces for the classic-model figures: small 2D datasets, and drawing a model's regions on a plane. */

export type P = { x: number; y: number; c: number }
export type Shape = 'blobs' | 'moons' | 'circles' | 'xor' | 'spiral'

/** The plane every figure uses: x in [-1.5, 1.5], y in [-1, 1], drawn in a 640 × 420 canvas. */
export const PLANE = { w: 640, h: 420, box: { x0: 20, x1: 620, y0: 10, y1: 410 }, xr: [-1.5, 1.5] as const, yr: [-1, 1] as const }
export const sx = scale(PLANE.xr[0], PLANE.xr[1], PLANE.box.x0, PLANE.box.x1)
export const sy = scale(PLANE.yr[0], PLANE.yr[1], PLANE.box.y1, PLANE.box.y0)

export function makeData(shape: Shape, n: number, seed: number, noise = 1): P[] {
  const r = mulberry32(seed)
  const g = () => gauss(r)
  const out: P[] = []
  for (let i = 0; i < n; i++) {
    let x = 0, y = 0, c = 0
    if (shape === 'blobs') {
      c = i % 3
      const cx = [-0.75, 0.75, 0][c], cy = [-0.4, -0.35, 0.5][c]
      x = cx + g() * 0.28 * noise; y = cy + g() * 0.24 * noise
    } else if (shape === 'moons') {
      c = i % 2
      const a = Math.PI * r()
      x = c ? 1 - Math.cos(a) - 0.5 : Math.cos(a) - 0.5
      y = c ? -Math.sin(a) * 0.9 + 0.35 : Math.sin(a) * 0.9 - 0.3
      x = x * 0.95 + g() * 0.1 * noise; y = y * 0.95 + g() * 0.1 * noise
    } else if (shape === 'circles') {
      c = i % 2
      const a = 2 * Math.PI * r(), rad = c ? 0.35 : 0.8
      x = Math.cos(a) * rad * 1.2 + g() * 0.08 * noise; y = Math.sin(a) * rad + g() * 0.08 * noise
    } else if (shape === 'spiral') {
      c = i % 2
      const u = r(), rad = 0.12 + u * 0.82, ang = u * 3.2 * Math.PI + c * Math.PI
      x = Math.cos(ang) * rad * 1.3 + g() * 0.04 * noise; y = Math.sin(ang) * rad + g() * 0.04 * noise
    } else {
      x = (r() * 2 - 1) * 1.3; y = r() * 2 - 1
      c = (x > 0) !== (y > 0) ? 1 : 0
      x += g() * 0.06 * noise; y += g() * 0.06 * noise
    }
    out.push({ x: clampX(x), y: clampY(y), c })
  }
  return out
}
const clampX = (v: number) => Math.max(-1.48, Math.min(1.48, v))
const clampY = (v: number) => Math.max(-0.98, Math.min(0.98, v))

/** Probabilities per class at a point. */
export type Predict = (x: number, y: number) => number[]

/** Colors the plane by the predicted class, stronger where the model is more sure. The model is sampled every
 *  `cell` pixels into a small image, which is then scaled up smoothly, so there are no seams between cells. */
export function drawRegions(ctx: CanvasRenderingContext2D, t: Theme, predict: Predict, cell = 6) {
  const { x0, x1, y0, y1 } = PLANE.box
  ctx.fillStyle = t.canvas
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0)
  const W = Math.ceil((x1 - x0) / cell), H = Math.ceil((y1 - y0) / cell)
  const img = new ImageData(W, H)
  for (let j = 0; j < H; j++) {
    for (let i = 0; i < W; i++) {
      const p = predict(sx.inv(x0 + (i + 0.5) * cell), sy.inv(y0 + (j + 0.5) * cell))
      let k = 0
      for (let q = 1; q < p.length; q++) if (p[q] > p[k]) k = q
      const sure = p.length > 1 ? Math.max(0, (p[k] - 1 / p.length) / (1 - 1 / p.length)) : 1
      const c = t.series[k], o = (j * W + i) * 4
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = Math.round(255 * (0.07 + 0.2 * sure))
    }
  }
  const off = document.createElement('canvas')
  off.width = W; off.height = H
  off.getContext('2d')!.putImageData(img, 0, 0)
  ctx.save()
  ctx.imageSmoothingEnabled = true
  ctx.drawImage(off, x0, y0, W * cell, H * cell)
  ctx.restore()
}

/** Training points filled, held-out points as rings. */
export function drawPoints(ctx: CanvasRenderingContext2D, t: Theme, pts: P[], held = false, r = 4.5) {
  for (const p of pts) {
    if (held) {
      ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), r, 0, Math.PI * 2)
      ctx.strokeStyle = rgb(t.series[p.c]); ctx.lineWidth = 2; ctx.stroke()
    } else dot(ctx, sx(p.x), sy(p.y), r, rgb(t.series[p.c]), t.panel)
  }
}

export function frame(ctx: CanvasRenderingContext2D, t: Theme) {
  const { x0, x1, y0, y1 } = PLANE.box
  ctx.strokeStyle = t.border; ctx.lineWidth = 1
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1)
}

export function accuracy(predict: Predict, pts: P[]) {
  let ok = 0
  for (const p of pts) {
    const q = predict(p.x, p.y)
    let k = 0
    for (let j = 1; j < q.length; j++) if (q[j] > q[k]) k = j
    if (k === p.c) ok++
  }
  return pts.length ? ok / pts.length : 0
}

export const pct = (v: number) => `${Math.round(v * 100)}%`
export const nClasses = (pts: P[]) => Math.max(...pts.map((p) => p.c)) + 1

/* ------------------------------------------------------------ a small CART tree, used by the tree and ensemble figures */

export type Node = { leaf: true; p: number[]; v: number; n: number } | { leaf: false; f: 0 | 1; at: number; l: Node; r: Node; n: number }

/** Grows a tree. For classes (k > 0) it splits on Gini impurity and leaves hold class shares. For numbers (k = 0,
 *  targets in `val`) it splits on squared error and leaves hold the mean. `features` limits the features tried at each
 *  split (random forests try one at random). */
export function grow(pts: P[], k: number, depth: number, opts: { minLeaf?: number; rand?: () => number; val?: number[] } = {},
  idx: number[] = pts.map((_, i) => i)): Node {
  const minLeaf = opts.minLeaf ?? 1
  const leaf = (): Node => {
    if (k === 0) return { leaf: true, p: [], v: idx.reduce((s, i) => s + opts.val![i], 0) / idx.length, n: idx.length }
    const p = Array(k).fill(0)
    for (const i of idx) p[pts[i].c]++
    return { leaf: true, p: p.map((v) => v / idx.length), v: 0, n: idx.length }
  }
  if (depth === 0 || idx.length < 2 * minLeaf) return leaf()
  const impurity = (ids: number[]) => {
    if (!ids.length) return 0
    if (k === 0) { const m = ids.reduce((s, i) => s + opts.val![i], 0) / ids.length; return ids.reduce((s, i) => s + (opts.val![i] - m) ** 2, 0) }
    const c = Array(k).fill(0)
    for (const i of ids) c[pts[i].c]++
    return ids.length * (1 - c.reduce((s, v) => s + (v / ids.length) ** 2, 0))
  }
  const base = impurity(idx)
  if (base < 1e-9) return leaf()
  let best: { f: 0 | 1; at: number; gain: number } | null = null
  const feats: (0 | 1)[] = opts.rand ? [opts.rand() < 0.5 ? 0 : 1] : [0, 1]
  for (const f of feats) {
    const key = (i: number) => (f === 0 ? pts[i].x : pts[i].y)
    const sorted = [...idx].sort((a, b) => key(a) - key(b))
    // running sums make each candidate split O(1)
    const cL = Array(Math.max(k, 1)).fill(0), cR = Array(Math.max(k, 1)).fill(0)
    let sL = 0, qL = 0, sR = 0, qR = 0
    for (const i of sorted) { if (k) cR[pts[i].c]++; else { sR += opts.val![i]; qR += opts.val![i] ** 2 } }
    for (let j = 0; j < sorted.length - 1; j++) {
      const i = sorted[j]
      if (k) { cL[pts[i].c]++; cR[pts[i].c]-- } else { const v = opts.val![i]; sL += v; qL += v * v; sR -= v; qR -= v * v }
      const nl = j + 1, nr = sorted.length - nl
      if (nl < minLeaf || nr < minLeaf || key(sorted[j]) === key(sorted[j + 1])) continue
      const imp = k
        ? nl * (1 - cL.reduce((s, v) => s + (v / nl) ** 2, 0)) + nr * (1 - cR.reduce((s, v) => s + (v / nr) ** 2, 0))
        : (qL - sL * sL / nl) + (qR - sR * sR / nr)
      const gain = base - imp
      if (!best || gain > best.gain) best = { f, at: (key(sorted[j]) + key(sorted[j + 1])) / 2, gain }
    }
  }
  if (!best || best.gain < 1e-9) return leaf()
  const L = idx.filter((i) => (best!.f === 0 ? pts[i].x : pts[i].y) < best!.at)
  const R = idx.filter((i) => (best!.f === 0 ? pts[i].x : pts[i].y) >= best!.at)
  return { leaf: false, f: best.f, at: best.at, n: idx.length, l: grow(pts, k, depth - 1, opts, L), r: grow(pts, k, depth - 1, opts, R) }
}

export function walk(node: Node, x: number, y: number): Node & { leaf: true } {
  let n = node
  while (!n.leaf) n = (n.f === 0 ? x : y) < n.at ? n.l : n.r
  return n
}
export const leaves = (n: Node): number => (n.leaf ? 1 : leaves(n.l) + leaves(n.r))
