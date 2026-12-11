import { useEffect, useRef } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { col, resolveColor, useTheme } from '../theme'

export interface Series { key: string; label: string; color: string; scale?: string; width?: number }

interface Props {
  title: string
  series: Series[]
  // Column store: x (step) + one array per series. Mutated in place by the parent; `version` triggers redraws.
  data: { step: number[]; [k: string]: (number | null)[] }
  version: number
  height?: number
  legend?: boolean
}

// uPlot handles tens of thousands of points at 60 fps; redraws are coalesced to one per animation frame.
export function LiveChart({ title, series, data, version, height = 220, legend = true }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const frame = useRef(0)
  const T = useTheme()

  useEffect(() => {
    const el = box.current!
    const opts: uPlot.Options = {
      title, width: el.clientWidth, height,
      scales: { x: { time: false }, y2: { auto: true } },
      axes: [
        { stroke: col('muted'), grid: { stroke: col('grid') } },
        { stroke: col('muted'), grid: { stroke: col('grid') } },
        ...(series.some((s) => s.scale === 'y2') ? [{ scale: 'y2', side: 1, stroke: col('muted'), grid: { show: false } }] : []),
      ],
      series: [{ label: 'step' }, ...series.map((s) => ({ label: s.label, stroke: resolveColor(s.color), width: s.width ?? 1.6, scale: s.scale ?? 'y', spanGaps: true }))],
      legend: { show: legend, live: true },
      // When the cursor is not over the plot, the legend shows the latest values instead of "--".
      hooks: { setLegend: [(u) => { if (u.cursor.idx == null) showLast(u) }], ready: [showLast] },
    }
    plot.current = new uPlot(opts, [data.step, ...series.map((s) => data[s.key] ?? [])], el)
    const ro = new ResizeObserver(() => plot.current?.setSize({ width: el.clientWidth, height }))
    ro.observe(el)
    return () => { ro.disconnect(); plot.current?.destroy(); plot.current = null }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [T, title, height, legend, series.map((s) => `${s.key}:${s.color}:${s.width ?? ''}`).join()])

  useEffect(() => {
    cancelAnimationFrame(frame.current)
    frame.current = requestAnimationFrame(() => {
      const u = plot.current
      if (!u) return
      u.setData([data.step, ...series.map((s) => data[s.key] ?? [])])
      if (u.cursor.idx == null) requestAnimationFrame(() => showLast(u))
    })
  }, [version, data, series])

  return <div ref={box} className="chart" />
}

// Write each series' latest value into the legend (training and validation are logged at different steps,
// so there is no single step to point the legend at).
function showLast(u: uPlot) {
  const rows = u.root.querySelectorAll<HTMLElement>('.u-legend .u-series')
  u.data.forEach((col, si) => {
    const cell = rows[si]?.querySelector<HTMLElement>('.u-value')
    if (!cell) return
    let v: number | null | undefined = null
    for (let i = col.length - 1; i >= 0; i--) if (col[i] != null) { v = col[i]; break }
    cell.textContent = v == null ? '' : fmt(v)
  })
}

function fmt(v: number): string {
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2)
  return String(+v.toPrecision(4))
}
