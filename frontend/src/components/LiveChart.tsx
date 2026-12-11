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
      plot.current?.setData([data.step, ...series.map((s) => data[s.key] ?? [])])
    })
  }, [version, data, series])

  return <div ref={box} className="chart" />
}
