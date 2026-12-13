/* A small grid world for the Reinforcement learning topics, solved exactly (value iteration) or learned by trying
   (Q-learning), and a two-number fitness landscape for neuroevolution. */
import { rgb, type Theme } from '../theme'
import { gauss, mulberry32 } from './figure'

export const GW = 9, GH = 5
export const START = 3 * GW + 0
/** Exits end the game with their reward; pits end it with -10. */
export const SPECIAL: Record<number, { kind: 'exit' | 'pit'; r: number }> = (() => {
  const s: Record<number, { kind: 'exit' | 'pit'; r: number }> = { [1 * GW + 2]: { kind: 'exit', r: 1 }, [4 * GW + 8]: { kind: 'exit', r: 10 } }
  for (let c = 1; c <= 7; c++) s[4 * GW + c] = { kind: 'pit', r: -10 }
  return s
})()
export const N = GW * GH
export const MOVES = [[0, -1], [1, 0], [0, 1], [-1, 0]] as const // up, right, down, left
export const terminal = (s: number) => s in SPECIAL

function move(s: number, a: number) {
  const x = s % GW, y = Math.floor(s / GW), [dx, dy] = MOVES[a]
  const nx = Math.min(GW - 1, Math.max(0, x + dx)), ny = Math.min(GH - 1, Math.max(0, y + dy))
  return ny * GW + nx
}
const reward = (s2: number) => SPECIAL[s2]?.r ?? 0

/** Where action a can take you from s: the intended move with 1 - slip, each sideways move with slip / 2. */
export function outcomes(s: number, a: number, slip: number): [number, number][] {
  const out: [number, number][] = [[move(s, a), 1 - slip]]
  if (slip > 0) { out.push([move(s, (a + 1) % 4), slip / 2]); out.push([move(s, (a + 3) % 4), slip / 2]) }
  return out
}

/** The best value of every cell and the best move from it, by value iteration. */
export function solve(gamma: number, slip: number) {
  const V = new Float64Array(N)
  for (let it = 0; it < 500; it++) {
    let delta = 0
    for (let s = 0; s < N; s++) {
      if (terminal(s)) continue
      let best = -Infinity
      for (let a = 0; a < 4; a++) {
        let q = 0
        for (const [s2, p] of outcomes(s, a, slip)) q += p * (reward(s2) + gamma * V[s2])
        best = Math.max(best, q)
      }
      delta = Math.max(delta, Math.abs(best - V[s])); V[s] = best
    }
    if (delta < 1e-9) break
  }
  const policy = Array.from({ length: N }, (_, s) => {
    if (terminal(s)) return -1
    let best = -Infinity, ba = 0
    for (let a = 0; a < 4; a++) {
      let q = 0
      for (const [s2, p] of outcomes(s, a, slip)) q += p * (reward(s2) + gamma * V[s2])
      if (q > best + 1e-9) { best = q; ba = a }
    }
    return ba
  })
  return { V, policy }
}

/** The cells visited when following a policy from the start with no slips, up to 40 moves. */
export function path(policy: number[], from = START) {
  const out = [from]
  let s = from
  for (let k = 0; k < 40 && !terminal(s); k++) { s = move(s, policy[s]); out.push(s) }
  return out
}

/** Tabular Q-learning with ε-greedy exploration on the same grid, no slips. */
export class QLearner {
  Q = new Float64Array(N * 4)
  episodes = 0
  returns: number[] = []
  private r: () => number
  constructor(seed: number) { this.r = mulberry32(seed) }
  greedy(s: number) {
    let best = -Infinity, ties: number[] = []
    for (let a = 0; a < 4; a++) {
      const q = this.Q[s * 4 + a]
      if (q > best + 1e-12) { best = q; ties = [a] } else if (Math.abs(q - best) <= 1e-12) ties.push(a)
    }
    return ties[Math.floor(this.r() * ties.length)]
  }
  maxQ(s: number) { return Math.max(this.Q[s * 4], this.Q[s * 4 + 1], this.Q[s * 4 + 2], this.Q[s * 4 + 3]) }
  /** Plays one game and learns from every move; returns the points it scored. */
  episode(eps: number, gamma: number, alpha = 0.5, randomStart = false) {
    let s = START, total = 0
    if (randomStart) do s = Math.floor(this.r() * N); while (terminal(s))
    for (let k = 0; k < 100 && !terminal(s); k++) {
      const a = this.r() < eps ? Math.floor(this.r() * 4) : this.greedy(s)
      const s2 = move(s, a), r = reward(s2)
      const target = r + (terminal(s2) ? 0 : gamma * this.maxQ(s2))
      this.Q[s * 4 + a] += alpha * (target - this.Q[s * 4 + a])
      total += r; s = s2
    }
    this.episodes++; this.returns.push(total)
    return total
  }
  policy() { return Array.from({ length: N }, (_, s) => (terminal(s) ? -1 : this.greedy(s))) }
}

/* ------------------------------------------------------------ neuroevolution on a landscape of two numbers */

/** Height of the landscape: a broad low hill and a narrow higher one. */
export const fitness = (x: number, y: number) =>
  6 * Math.exp(-((x + 0.7) ** 2 + (y + 0.3) ** 2) / (2 * 0.35 ** 2)) + 10 * Math.exp(-((x - 0.3) ** 2 + (y - 0.3) ** 2) / (2 * 0.3 ** 2))

export type Ind = [number, number]

/** A population that starts bunched in one corner. */
export function startPop(n: number, seed: number): Ind[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => [-1.2 + gauss(r) * 0.08, -0.7 + gauss(r) * 0.08] as Ind)
}

/** One generation, as in the lab: keep the elites, fill the rest with mutated winners of 3-way tournaments. */
export function generation(pop: Ind[], elites: number, sigma: number, r: () => number): Ind[] {
  const fit = pop.map(([x, y]) => fitness(x, y))
  const order = fit.map((_, i) => i).sort((a, b) => fit[b] - fit[a])
  const next: Ind[] = order.slice(0, elites).map((i) => [...pop[i]] as Ind)
  while (next.length < pop.length) {
    let best = -1
    for (let k = 0; k < 3; k++) { const c = Math.floor(r() * pop.length); if (best < 0 || fit[c] > fit[best]) best = c }
    next.push([pop[best][0] + gauss(r) * sigma, pop[best][1] + gauss(r) * sigma])
  }
  return next
}

/* ------------------------------------------------------------ drawing the grid */

export const CELL = 64, GPAD = 12
export const GRID_W = GW * CELL + 2 * GPAD, GRID_H = GH * CELL + 2 * GPAD

/** Cells shaded by value (0 to 10), the number in each, an arrow for the chosen move, and a path from the start. */
export function drawGrid(ctx: CanvasRenderingContext2D, t: Theme, values: ArrayLike<number>, policy: number[], route: number[]) {
  ctx.font = '13px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
  for (let s = 0; s < N; s++) {
    const x = GPAD + (s % GW) * CELL, y = GPAD + Math.floor(s / GW) * CELL, sp = SPECIAL[s]
    if (sp?.kind === 'pit') ctx.fillStyle = rgb(t.series[7], 0.18)
    else if (sp) ctx.fillStyle = rgb(t.series[2], 0.35)
    else ctx.fillStyle = rgb(t.series[0], Math.max(0, Math.min(1, values[s] / 10)) * 0.7)
    ctx.fillRect(x + 1, y + 1, CELL - 2, CELL - 2)
    ctx.fillStyle = t.text
    if (sp) { ctx.font = '600 15px system-ui, sans-serif'; ctx.fillText(sp.r > 0 ? `+${sp.r}` : String(sp.r), x + CELL / 2, y + CELL / 2); ctx.font = '13px system-ui, sans-serif'; continue }
    ctx.fillText(values[s].toFixed(2), x + CELL / 2, y + CELL - 13)
    const a = policy[s]
    if (a >= 0) {
      const cx = x + CELL / 2, cy = y + CELL / 2 - 8, [dx, dy] = MOVES[a]
      ctx.fillStyle = t.muted; ctx.beginPath()
      ctx.moveTo(cx + dx * 10, cy + dy * 10); ctx.lineTo(cx - dy * 6 - dx * 4, cy + dx * 6 - dy * 4); ctx.lineTo(cx + dy * 6 - dx * 4, cy - dx * 6 - dy * 4); ctx.fill()
    }
  }
  ctx.strokeStyle = t.border; ctx.lineWidth = 1
  for (let i = 0; i <= GW; i++) { ctx.beginPath(); ctx.moveTo(GPAD + i * CELL + 0.5, GPAD); ctx.lineTo(GPAD + i * CELL + 0.5, GPAD + GH * CELL); ctx.stroke() }
  for (let j = 0; j <= GH; j++) { ctx.beginPath(); ctx.moveTo(GPAD, GPAD + j * CELL + 0.5); ctx.lineTo(GPAD + GW * CELL, GPAD + j * CELL + 0.5); ctx.stroke() }
  const c = (s: number): [number, number] => [GPAD + (s % GW) * CELL + CELL / 2, GPAD + Math.floor(s / GW) * CELL + CELL / 2 - 8]
  ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 3; ctx.lineJoin = 'round'; ctx.beginPath()
  route.forEach((s, i) => { const [x, y] = c(s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y) }); ctx.stroke()
  const [sx0, sy0] = c(START)
  ctx.fillStyle = rgb(t.series[1]); ctx.beginPath(); ctx.arc(sx0, sy0, 7, 0, Math.PI * 2); ctx.fill()
}
