import { gauss, mulberry32 } from './figure'

/** A made-up screening test, shared by the evaluation topics: each person has a true label (sick or not) and a score
 *  from the model between 0 and 1. Sick people tend to score higher; `sep` says by how much. */
export type Person = { sick: boolean; score: number }

export function population(n: number, prevalence: number, sep: number, seed: number): Person[] {
  const r = mulberry32(seed)
  const nSick = Math.round(n * prevalence)
  const out: Person[] = []
  for (let i = 0; i < n; i++) {
    const sick = i < nSick
    const z = (sick ? sep / 2 : -sep / 2) + gauss(r)
    out.push({ sick, score: 1 / (1 + Math.exp(-z)) })
  }
  // shuffle, so the sick are scattered through the crowd
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [out[i], out[j]] = [out[j], out[i]] }
  return out
}

export type Counts = { tp: number; fp: number; fn: number; tn: number }

export function counts(ps: Person[], threshold: number): Counts {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 }
  for (const p of ps) {
    const flag = p.score >= threshold
    if (p.sick) { if (flag) c.tp++; else c.fn++ } else if (flag) c.fp++; else c.tn++
  }
  return c
}

export const accuracyOf = (c: Counts) => (c.tp + c.tn) / (c.tp + c.fp + c.fn + c.tn)
export const precisionOf = (c: Counts) => (c.tp + c.fp ? c.tp / (c.tp + c.fp) : NaN)
export const recallOf = (c: Counts) => (c.tp + c.fn ? c.tp / (c.tp + c.fn) : NaN)
export const fprOf = (c: Counts) => (c.fp + c.tn ? c.fp / (c.fp + c.tn) : NaN)
export const f1Of = (c: Counts) => {
  const p = precisionOf(c), r = recallOf(c)
  return p + r > 0 ? (2 * p * r) / (p + r) : NaN
}
export const pctOr = (v: number, dash = '–') => (Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : dash)

/** The ROC and precision-recall curves: one point per distinct threshold, from the highest score down. */
export function curves(ps: Person[]) {
  const sorted = [...ps].sort((a, b) => b.score - a.score)
  const P = ps.filter((p) => p.sick).length, N = ps.length - P
  const roc: [number, number][] = [[0, 0]], pr: [number, number][] = []
  let tp = 0, fp = 0, auc = 0, ap = 0, lastR = 0
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].sick) tp++; else fp++
    if (i < sorted.length - 1 && sorted[i + 1].score === sorted[i].score) continue
    const tpr = tp / P, fpr = fp / N, prec = tp / (tp + fp)
    const [px, py] = roc[roc.length - 1]
    auc += (fpr - px) * (tpr + py) / 2
    roc.push([fpr, tpr])
    ap += (tpr - lastR) * prec
    lastR = tpr
    pr.push([tpr, prec])
  }
  return { roc, pr, auc, ap, P, N }
}
