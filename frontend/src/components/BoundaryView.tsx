import { useEffect, useRef } from 'react'
import { CLASS_RGB, rgb } from './palette'

export interface Dataset { x: [number, number][]; y: number[]; classes: number; extent: number }
export interface Boundary { step: number; size: number; cls: number[]; conf: number[] }

const SIZE = 360

// Decision regions (color = predicted class, opacity = confidence) with the training points on top.
export function BoundaryView({ dataset, boundary }: { dataset: Dataset | null; boundary: Boundary | null }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const grid = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const ctx = canvas.current!.getContext('2d')!
    ctx.fillStyle = '#0b1220'
    ctx.fillRect(0, 0, SIZE, SIZE)

    if (boundary) {
      const n = boundary.size
      grid.current ??= document.createElement('canvas')
      const g = grid.current
      g.width = n
      g.height = n
      const gctx = g.getContext('2d')!
      const img = gctx.createImageData(n, n)
      for (let i = 0; i < n * n; i++) {
        const c = CLASS_RGB[boundary.cls[i] % CLASS_RGB.length]
        const a = boundary.conf[i] / 255
        img.data[i * 4] = c[0] * a + 11 * (1 - a)
        img.data[i * 4 + 1] = c[1] * a + 18 * (1 - a)
        img.data[i * 4 + 2] = c[2] * a + 32 * (1 - a)
        img.data[i * 4 + 3] = 255
      }
      gctx.putImageData(img, 0, 0)
      ctx.globalAlpha = 0.55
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
        ctx.fillStyle = rgb(CLASS_RGB[dataset.y[i] % CLASS_RGB.length])
        ctx.fill()
        ctx.strokeStyle = 'rgba(0,0,0,0.6)'
        ctx.lineWidth = 0.8
        ctx.stroke()
      }
    }
  }, [dataset, boundary])

  return (
    <figure className="panel-figure">
      <canvas ref={canvas} width={SIZE} height={SIZE} className="square" />
      <figcaption>Frontera de decisión {boundary ? `· paso ${boundary.step}` : ''}</figcaption>
    </figure>
  )
}
