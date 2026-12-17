import { useEffect, useRef, useState } from 'react'
import { api } from '../api'

const PAGE = 120

function ImageTile({ pixels, shape, label }: { pixels: string; shape: number[]; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const [h, w, c] = shape
    const raw = Uint8Array.from(atob(pixels), (ch) => ch.charCodeAt(0))
    const ctx = ref.current!.getContext('2d')!
    const img = ctx.createImageData(w, h)
    for (let i = 0; i < w * h; i++) {
      const r = raw[i * c], g = c === 3 ? raw[i * c + 1] : r, b = c === 3 ? raw[i * c + 2] : r
      img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [pixels, shape])
  return (
    <figure className="imgtile" title={label}>
      <canvas ref={ref} width={shape[1]} height={shape[0]} role="img" aria-label={`An example image of ${label}`} />
      <figcaption>{label}</figcaption>
    </figure>
  )
}

export function ImageGrid({ id, classes }: { id: string; classes: { value: string; count: number }[] }) {
  const [label, setLabel] = useState<number | undefined>(undefined)
  const [items, setItems] = useState<{ index: number; label: number; pixels: string }[]>([])
  const [shape, setShape] = useState<number[]>([1, 1, 1])
  const [total, setTotal] = useState(0)

  useEffect(() => {
    setItems([])
    api.images(id, 0, PAGE, label).then((r) => { setItems(r.items); setShape(r.shape); setTotal(r.total) })
  }, [id, label])

  const more = () => api.images(id, items.length, PAGE, label).then((r) => setItems((xs) => [...xs, ...r.items]))

  return (
    <div>
      <div className="row-controls">
        <label className="inline">Show
          <select value={label ?? ''} onChange={(e) => setLabel(e.target.value === '' ? undefined : Number(e.target.value))}>
            <option value="">all classes</option>
            {classes.map((c, i) => <option key={i} value={i}>{c.value} ({c.count.toLocaleString()})</option>)}
          </select>
        </label>
        <span className="muted small">Showing {items.length.toLocaleString()} of {total.toLocaleString()}, each one {shape[1]}×{shape[0]} pixels and enlarged. The label under each image is its class.</span>
      </div>
      <div className="imggrid">
        {items.map((it) => <ImageTile key={it.index} pixels={it.pixels} shape={shape} label={classes[it.label]?.value ?? String(it.label)} />)}
      </div>
      {items.length < total && <button onClick={more}>Show more</button>}
    </div>
  )
}
