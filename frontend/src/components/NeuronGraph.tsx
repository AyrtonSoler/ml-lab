import { useState } from 'react'
import { Plot } from '../learn/figure'
import type { Theme } from '../theme'
import { classColor, negColor, posColor, rgb } from './palette'

/** Dense layers as the backend sends them: weights capped at `shown` neurons per layer. */
export interface GraphMsg {
  step: number
  sizes: number[] // full width of every column: input, hidden layers..., output
  shown: number
  layers: { path: string; w: number[][] }[] // w[out][in]
  units: Record<string, number[]> // mean |activation| per neuron, by layer path
  inputs: string[]
  outputs: string[]
}

const W = 960
const HEAD = 58
const ROW = 30
const FOOT = 30
const NODE = 18
const LEFT = 150
const RIGHT = 140

type Hover = { c: number; i: number } | null

/** The network drawn node by node: edge color is the weight's sign, thickness its size; node fill is how active
 *  the neuron is. Hover a neuron to isolate its connections, click a column to inspect that layer. */
export function NeuronGraph({ g, task, selected, onSelect }: {
  g: GraphMsg; task: string; selected: string | null; onSelect: (path: string) => void
}) {
  const [hover, setHover] = useState<Hover>(null)
  const cols = g.sizes.length
  const shown = g.sizes.map((n) => Math.min(n, g.shown))
  const tallest = Math.max(...shown)
  const H = HEAD + tallest * ROW + FOOT
  const xs = g.sizes.map((_, c) => LEFT + (c * (W - LEFT - RIGHT)) / (cols - 1))
  const ys = shown.map((n) => Array.from({ length: n }, (_, i) => HEAD + (tallest * ROW) / 2 + (i - (n - 1) / 2) * ROW))
  const pathOf = (c: number) => (c === 0 ? null : g.layers[c - 1].path)
  const act = (c: number) => {
    const p = pathOf(c)
    return p && p !== 'output' ? g.units[p] : undefined
  }

  const hit = (x: number, y: number): Hover => {
    for (let c = 0; c < cols; c++) {
      if (Math.abs(x - xs[c]) > NODE) continue
      const i = ys[c].findIndex((yy) => Math.abs(y - yy) < ROW / 2)
      if (i >= 0) return { c, i }
    }
    return null
  }
  const columnAt = (x: number) => {
    let best = 0
    xs.forEach((xx, c) => { if (Math.abs(x - xx) < Math.abs(x - xs[best])) best = c })
    return Math.abs(x - xs[best]) < 60 ? best : -1
  }

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    // selected column
    const selCol = g.layers.findIndex((l) => l.path === selected) + 1
    if (selCol > 0) {
      ctx.fillStyle = t.hover
      roundRect(ctx, xs[selCol] - 46, 6, 92, H - 12, 10); ctx.fill()
    }

    // edges, faint first so strong ones sit on top
    g.layers.forEach((l, li) => {
      const max = Math.max(1e-9, ...l.w.flat().map(Math.abs))
      const edges: [number, number, number][] = []
      l.w.forEach((row, o) => row.forEach((v, i) => edges.push([o, i, v])))
      edges.sort((a, b) => Math.abs(a[2]) - Math.abs(b[2]))
      for (const [o, i, v] of edges) {
        const mine = !hover || (hover.c === li && hover.i === i) || (hover.c === li + 1 && hover.i === o)
        const s = Math.abs(v) / max
        ctx.strokeStyle = rgb(v < 0 ? negColor() : posColor(), mine ? 0.12 + 0.8 * s : 0.04)
        ctx.lineWidth = mine ? 0.6 + 3.4 * s : 0.6
        ctx.beginPath()
        ctx.moveTo(xs[li] + NODE / 2, ys[li][i])
        ctx.bezierCurveTo(xs[li] + 40, ys[li][i], xs[li + 1] - 40, ys[li + 1][o], xs[li + 1] - NODE / 2, ys[li + 1][o])
        ctx.stroke()
      }
    })

    // nodes
    for (let c = 0; c < cols; c++) {
      const a = act(c)
      const maxA = a ? Math.max(1e-9, ...a) : 1
      ys[c].forEach((y, i) => {
        const x = xs[c]
        let fill = t.panel
        let ring = t.axis
        if (c === 0) fill = t.hover
        else if (c === cols - 1) fill = task === 'classification' ? rgb(classColor(i), 0.9) : t.hover
        else if (a) {
          fill = rgb(t.series[2], 0.12 + 0.88 * (a[i] ?? 0) / maxA)
          if ((a[i] ?? 0) < 1e-6) ring = t.bad
        }
        if (hover && hover.c === c && hover.i === i) ring = t.text
        ctx.fillStyle = fill
        roundRect(ctx, x - NODE / 2, y - NODE / 2, NODE, NODE, 5); ctx.fill()
        ctx.lineWidth = ring === t.axis ? 1 : 2
        ctx.strokeStyle = ring; ctx.stroke()
      })
    }

    // headers, side labels and "+n more"
    ctx.textAlign = 'center'
    for (let c = 0; c < cols; c++) {
      const [title, sub] = c === 0 ? ['Input', `${g.sizes[0]} feature${g.sizes[0] === 1 ? '' : 's'}`]
        : c === cols - 1 ? ['Output', task === 'classification' ? `${g.sizes[c]} classes` : '1 value']
          : [`Layer ${pathOf(c)}`, `${g.sizes[c]} neurons`]
      ctx.fillStyle = t.text; ctx.font = '600 14px system-ui, sans-serif'
      ctx.fillText(title, xs[c], 22)
      ctx.fillStyle = t.muted; ctx.font = '13px system-ui, sans-serif'
      ctx.fillText(sub, xs[c], 40)
      if (g.sizes[c] > shown[c]) ctx.fillText(`+${g.sizes[c] - shown[c]} more`, xs[c], H - 10)
    }
    ctx.font = '13px system-ui, sans-serif'
    ctx.textAlign = 'right'
    ys[0].forEach((y, i) => {
      ctx.fillStyle = hover?.c === 0 && hover.i === i ? t.text : t.muted
      ctx.fillText(clip(ctx, g.inputs[i] ?? `x${i + 1}`, LEFT - 30), xs[0] - NODE, y + 4)
    })
    ctx.textAlign = 'left'
    ys[cols - 1].forEach((y, i) => {
      ctx.fillStyle = hover?.c === cols - 1 && hover.i === i ? t.text : t.muted
      ctx.fillText(clip(ctx, g.outputs[i] ?? `y${i + 1}`, RIGHT - 30), xs[cols - 1] + NODE, y + 4)
    })
  }

  return (
    <div className="netgraph">
      <Plot w={W} h={H} draw={draw} deps={[g, hover, selected, task]} className="netgraph-canvas"
        label="The network's neurons and the weights between them"
        onLeave={() => setHover(null)}
        onPointer={(x, y, kind) => {
          if (kind === 'down') {
            const c = columnAt(x)
            const p = c > 0 ? pathOf(c) : null
            if (p && p !== 'output') onSelect(p)
            return
          }
          const h = hit(x, y)
          setHover((old) => (old?.c === h?.c && old?.i === h?.i ? old : h))
        }} />
      <p className="netgraph-readout">{readout(g, hover, task)}</p>
      <div className="netgraph-key">
        <span><i className="line" style={{ background: rgb(posColor()) }} />positive weight</span>
        <span><i className="line" style={{ background: rgb(negColor()) }} />negative weight</span>
        <span>thicker means larger</span>
        <span><i className="box active" />filled neurons are more active</span>
        <span><i className="box dead" />never fires</span>
      </div>
    </div>
  )
}

function readout(g: GraphMsg, h: Hover, task: string): string {
  if (!h) return 'Hover a neuron to see its connections. Click a layer to see its statistics below.'
  const cols = g.sizes.length
  if (h.c === 0) {
    const out = g.layers[0].w.map((row, o) => [o, row[h.i]] as const)
    const top = out.reduce((a, b) => (Math.abs(b[1]) > Math.abs(a[1]) ? b : a))
    return `Input ${g.inputs[h.i] ?? h.i + 1}. Its largest outgoing weight is ${sign(top[1])}, to neuron ${top[0] + 1} of layer ${g.layers[0].path}.`
  }
  const layer = g.layers[h.c - 1]
  const row = layer.w[h.i] ?? []
  const best = row.reduce((bi, v, i) => (Math.abs(v) > Math.abs(row[bi] ?? 0) ? i : bi), 0)
  const fromName = h.c === 1 ? g.inputs[best] ?? `input ${best + 1}` : `neuron ${best + 1} of layer ${g.layers[h.c - 2].path}`
  const strongest = row.length ? ` Its largest incoming weight is ${sign(row[best])}, from ${fromName}.` : ''
  if (h.c === cols - 1) {
    const name = task === 'classification' ? `Output for ${g.outputs[h.i] ?? h.i + 1}.` : 'The output.'
    return name + strongest
  }
  const a = g.units[layer.path]?.[h.i]
  const level = a === undefined ? '' : a < 1e-6 ? ' It never fires on the sample, so it is not learning.' : ` Mean activation ${a.toFixed(2)}.`
  return `Layer ${layer.path}, neuron ${h.i + 1}.${level}${strongest}`
}

const sign = (v: number) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2)

function clip(ctx: CanvasRenderingContext2D, s: string, max: number) {
  if (ctx.measureText(s).width <= max) return s
  while (s.length > 1 && ctx.measureText(s + '…').width > max) s = s.slice(0, -1)
  return s + '…'
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath()
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath()
}
