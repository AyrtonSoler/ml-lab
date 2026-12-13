/* Helpers for the In practice topics: a made-up validation loss over two settings, learning rate schedules as
   PyTorch computes them, the lab's GPU memory estimate, and rounding weights to fewer bits. */
import { gauss, mulberry32 } from './figure'

/** Validation loss over log10(learning rate) in [-5, -1] and dropout in [0, 0.6]: the learning rate matters a lot,
    dropout only a little. */
export const valLoss = (lg: number, drop: number) =>
  0.2 + 0.6 * (1 - Math.exp(-((lg + 2.6) ** 2) / (2 * 0.32 ** 2))) + 0.05 * ((drop - 0.2) / 0.4) ** 2

export const LG: [number, number] = [-5, -1], DROP: [number, number] = [0, 0.6]

/** k × k trials on an even grid, with the end points included. */
export function gridTrials(k: number): [number, number][] {
  const out: [number, number][] = []
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++)
    out.push([LG[0] + ((LG[1] - LG[0]) * i) / (k - 1), DROP[0] + ((DROP[1] - DROP[0]) * j) / (k - 1)])
  return out
}

export function randomTrials(n: number, seed: number): [number, number][] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => [LG[0] + (LG[1] - LG[0]) * r(), DROP[0] + (DROP[1] - DROP[0]) * r()])
}

export const best = (ts: [number, number][]) => Math.min(...ts.map(([a, b]) => valLoss(a, b)))

/* ------------------------------------------------------------ schedules, as torch.optim.lr_scheduler computes them */

export type Sched = 'none' | 'step' | 'cosine' | 'onecycle'

/** Learning rate during epoch e (0-based) of E, for a base rate of 1. */
export function lrAt(s: Sched, e: number, E: number, stepSize: number, gamma: number) {
  if (s === 'step') return gamma ** Math.floor(e / stepSize)
  if (s === 'cosine') return (1 + Math.cos((Math.PI * e) / E)) / 2
  if (s === 'onecycle') {
    // pct_start 0.3, cosine annealing, starts at 1/25 and ends at 1/25/1e4 of the maximum
    const up = 0.3 * E, lo = 1 / 25, end = lo / 1e4
    const cos = (a: number, b: number, p: number) => b + ((a - b) * (1 + Math.cos(Math.PI * p))) / 2
    return e <= up ? cos(lo, 1, e / up) : cos(1, end, (e - up) / (E - up))
  }
  return 1
}

/* ------------------------------------------------------------ the lab's GPU memory estimate (nn/estimate.py) */

export const OPT_STATES = { sgd: 0, momentum: 1, adam: 2 } as const
export type OptName = keyof typeof OPT_STATES

/** MiB for training: weights and gradients and optimizer state, activations kept for the backward pass (6× the
    forward ones, as calibrated in the lab), the CUDA context, and a 10 % margin. */
export function trainMiB(params: number, actsPerExample: number, batch: number, opt: OptName) {
  const weights = (params * 4) / 2 ** 20, grads = weights, state = weights * OPT_STATES[opt]
  const acts = (actsPerExample * batch * 4 * 6) / 2 ** 20, context = 450
  const total = (weights + grads + state + acts + context) * 1.1
  return { weights, grads, state, acts, context, margin: total / 1.1 * 0.1, total }
}

/* ------------------------------------------------------------ rounding weights to fewer bits */

export function weights(n: number, seed: number) {
  const r = mulberry32(seed)
  return Float64Array.from({ length: n }, () => gauss(r) * 0.05)
}

/** Symmetric quantization: the largest weight maps to the largest level, everything rounds to the nearest level. */
export function quantize(w: Float64Array, bits: number) {
  const levels = 2 ** (bits - 1) - 1
  let max = 0
  for (const v of w) max = Math.max(max, Math.abs(v))
  const step = max / levels
  const q = w.map((v) => Math.round(v / step) * step)
  let err = 0, sig = 0
  for (let i = 0; i < w.length; i++) { err += (q[i] - w[i]) ** 2; sig += w[i] ** 2 }
  return { q, step, levels, relErr: Math.sqrt(err / sig) }
}
