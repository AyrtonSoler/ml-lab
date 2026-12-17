import { useEffect, useRef } from 'react'
import { weightColor } from './palette'
import { col, colA, useTheme } from '../theme'

export interface LayerStats {
  shape: [number, number] // [out, in]
  min: number
  max: number
  hist: number[]
  w_norm: number
  grad_norm: number
  weights: number[][] | null
}
export interface Weights { step: number; layers: LayerStats[] }
export interface Activations { step: number; layers: { mean_abs: number[]; dead_frac: number }[] }

const W = 560
const H = 360
const MAX_DRAWN = 24 // neurons drawn per layer

// The network as a graph: line color/opacity = weight sign/magnitude, neuron glow = mean |activation|.
export function NetworkView({ weights, activations }: { weights: Weights | null; activations: Activations | null }) {
  const T = useTheme()
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const ctx = canvas.current!.getContext('2d')!
    ctx.clearRect(0, 0, W, H)
    if (!weights) return
    const sizes = [weights.layers[0].shape[1], ...weights.layers.map((l) => l.shape[0])]
    const xs = sizes.map((_, i) => 40 + (i * (W - 80)) / (sizes.length - 1))
    const pos = sizes.map((n, li) => {
      const shown = Math.min(n, MAX_DRAWN)
      return Array.from({ length: shown }, (_, j) => [xs[li], H / 2 + (j - (shown - 1) / 2) * Math.min(26, (H - 40) / shown)])
    })

    weights.layers.forEach((l, li) => {
      if (!l.weights) return
      const maxAbs = Math.max(Math.abs(l.min), Math.abs(l.max))
      pos[li + 1].forEach(([x2, y2], o) => {
        pos[li].forEach(([x1, y1], i) => {
          ctx.strokeStyle = weightColor(l.weights![o][i], maxAbs)
          ctx.lineWidth = 0.4 + 2.2 * Math.min(1, Math.abs(l.weights![o][i]) / (maxAbs || 1))
          ctx.beginPath()
          ctx.moveTo(x1, y1)
          ctx.lineTo(x2, y2)
          ctx.stroke()
        })
      })
    })

    pos.forEach((layer, li) => {
      const act = li > 0 && li < pos.length - 1 ? activations?.layers[li - 1]?.mean_abs : undefined
      const maxA = act ? Math.max(...act, 1e-6) : 1
      layer.forEach(([x, y], j) => {
        const a = act ? act[j] / maxA : 0
        ctx.beginPath()
        ctx.arc(x, y, 7, 0, Math.PI * 2)
        ctx.fillStyle = act ? colA(3, 0.15 + 0.85 * a) : col('grid')
        ctx.fill()
        ctx.strokeStyle = act && act[j] < 1e-6 ? col('c8') : col('text')
        ctx.lineWidth = 1.2
        ctx.stroke()
      })
      if (sizes[li] > MAX_DRAWN) {
        ctx.fillStyle = col('muted')
        ctx.font = '11px system-ui'
        ctx.fillText(`+${sizes[li] - MAX_DRAWN}`, xs[li] - 10, H - 6)
      }
    })
  }, [T, weights, activations])

  const dead = activations?.layers.map((l) => Math.round(l.dead_frac * 100))
  return (
    <figure className="panel-figure">
      <canvas ref={canvas} width={W} height={H} className="wide" role="img"
        aria-label="The network drawn neuron by neuron: edge color is the sign of each weight, glow is the mean activation" />
      <figcaption>
        Blue edges are positive weights, orange are negative. Green glow is the mean activation.
        {dead && dead.some((d) => d > 0) ? ` · dead neurons per layer: ${dead.join('% / ')}%` : ''}
      </figcaption>
    </figure>
  )
}

export function WeightHistograms({ weights }: { weights: Weights | null }) {
  if (!weights) return null
  const n = weights.layers.length
  return (
    <div className="hists wide">
      {weights.layers.map((l, i) => {
        const max = Math.max(...l.hist, 1)
        return (
          <figure key={i} className="hist">
            <h4>{i === n - 1 ? 'Output layer' : `Layer ${i + 1}`} <span className="muted">{l.shape[1]} to {l.shape[0]} neurons</span></h4>
            <div className="hist-bars tall">
              {l.hist.map((h, j) => <span key={j} style={{ height: `${(100 * h) / max}%` }} />)}
            </div>
            <div className="hist-range"><span>{l.min.toFixed(2)}</span><span>{l.max.toFixed(2)}</span></div>
            <dl className="hist-facts">
              <div><dt>Size of all weights</dt><dd>{l.w_norm.toFixed(2)}</dd></div>
              <div><dt>Last gradient</dt><dd>{l.grad_norm.toExponential(1)}</dd></div>
            </dl>
          </figure>
        )
      })}
    </div>
  )
}
