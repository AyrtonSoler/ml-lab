import { useEffect, useRef } from 'react'
import { classPalette, rgb } from './palette'
import { col, hexToRgb, useTheme } from '../theme'

export interface Dataset { x: [number, number][]; y: number[]; classes: number; extent: number }
export interface Boundary { step: number; size: number; cls: number[]; conf: number[] }

const SIZE = 360

// Decision regions (color = predicted class, opacity = confidence) with the training points on top.
export function BoundaryView({ dataset, boundary }: { dataset: Dataset | null; boundary: Boundary | null }) {
  const T = useTheme()
  const canvas = useRef<HTMLCanvasElement>(null)
  const grid = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const ctx = canvas.current!.getContext('2d')!
    ctx.fillStyle = col('canvas')
    ctx.fillRect(0, 0, SIZE, SIZE)

    if (boundary) {
      const n = boundary.size
      grid.current ??= document.createElement('canvas')
      const g = grid.current
      g.width = n
      g.height = n
      const gctx = g.getContext('2d')!
      const img = gctx.createImageData(n, n)
      const bgc = hexToRgb(T.canvas)
      for (let i = 0; i < n * n; i++) {
        const c = classPalette()[boundary.cls[i] % classPalette().length]
        const a = boundary.conf[i] / 255
        img.data[i * 4] = c[0] * a + bgc[0] * (1 - a)
        img.data[i * 4 + 1] = c[1] * a + bgc[1] * (1 - a)
        img.data[i * 4 + 2] = c[2] * a + bgc[2] * (1 - a)
        img.data[i * 4 + 3] = 255
      }
      gctx.putImageData(img, 0, 0)
      ctx.globalAlpha = T.dark ? 0.55 : 0.35
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(g, 0, 0, SIZE, SIZE)
      ctx.globalAlpha = 1
    }

    if (dataset) {
      const e = dataset.extent
      const toPx = (v: number) => ((v + e) / (2 * e)) * SIZE
      for (let i = 0; i < dataset.x.length; i++) {
        const [px, py] = dataset.x[i]
        ctx.beginPath()
        ctx.arc(toPx(px), SIZE - toPx(py), 2.6, 0, Math.PI * 2)
        ctx.fillStyle = rgb(classPalette()[dataset.y[i] % classPalette().length])
        ctx.fill()
        ctx.strokeStyle = 'rgba(0,0,0,0.6)'
        ctx.lineWidth = 0.8
        ctx.stroke()
      }
    }
  }, [T, dataset, boundary])

  return (
    <figure className="panel-figure">
      <canvas ref={canvas} width={SIZE} height={SIZE} className="square" role="img"
        aria-label={`The data points over the regions the model assigns to each class${boundary ? `, step ${boundary.step}` : ''}`} />
      <figcaption>Decision boundary {boundary ? `· step ${boundary.step}` : ''}</figcaption>
    </figure>
  )
}
