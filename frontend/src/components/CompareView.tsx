import { useEffect, useMemo, useState } from 'react'
import { api, type Run } from '../api'
import { LiveChart, type Series } from './LiveChart'

const COLORS = ['#60a5fa', '#f87171', '#34d399', '#fbbf24', '#a78bfa', '#22d3ee', '#f472b6', '#fb923c']

type Cols = Record<string, (number | null)[]>

// Overlays one metric of several runs. Runs are aligned on epochs when they have them (fair comparison across
// batch sizes), otherwise on steps.
export function CompareView({ runs, label }: { runs: Run[]; label: (r: Run) => string }) {
  const [data, setData] = useState<Record<string, Cols>>({})
  const [metric, setMetric] = useState('val_loss')

  useEffect(() => {
    for (const r of runs) {
      if (data[r.id]) continue
      api.metrics(r.id).then((m) => setData((d) => ({ ...d, [r.id]: m.columns }))).catch(() => {})
    }
  }, [runs, data])

  const metrics = useMemo(() => {
    const s = new Set<string>()
    for (const r of runs) for (const k of Object.keys(data[r.id] ?? {})) if (!['step', 'epoch', 'elapsed'].includes(k)) s.add(k)
    return [...s].sort()
  }, [runs, data])

  const { cols, series, xName } = useMemo(() => {
    const useEpoch = runs.every((r) => data[r.id]?.epoch)
    const xs = new Set<number>()
    const perRun: { id: string; pts: Map<number, number> }[] = []
    for (const r of runs) {
      const c = data[r.id]
      if (!c || !c[metric]) continue
      const x = useEpoch ? c.epoch : c.step
      const pts = new Map<number, number>()
      c[metric].forEach((v, i) => {
        if (v === null || v === undefined || x[i] === null || x[i] === undefined) return
        const xv = Math.round((x[i] as number) * 1000) / 1000
        pts.set(xv, v)
        xs.add(xv)
      })
      perRun.push({ id: r.id, pts })
    }
    const xsorted = [...xs].sort((a, b) => a - b)
    const out: { step: number[]; [k: string]: (number | null)[] } = { step: xsorted }
    const ser: Series[] = []
    perRun.forEach((p, i) => {
      out[p.id] = xsorted.map((x) => p.pts.get(x) ?? null)
      const r = runs.find((x) => x.id === p.id)!
      ser.push({ key: p.id, label: label(r), color: COLORS[i % COLORS.length] })
    })
    return { cols: out, series: ser, xName: useEpoch ? 'época' : 'paso' }
  }, [runs, data, metric, label])

  if (runs.length < 2) return <p className="muted small">Marca 2 o más runs en la lista para compararlos.</p>
  return (
    <div>
      <div className="row-controls">
        <label>Métrica
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {metrics.map((m) => <option key={m}>{m}</option>)}
          </select>
        </label>
        <span className="muted small">eje x: {xName}</span>
      </div>
      <LiveChart key={series.map((s) => s.key).join() + metric} title={`${metric} por run`} series={series} data={cols} version={series.length} />
      <table className="metrics">
        <thead><tr><th>Run</th><th>Resultado</th><th>Config</th></tr></thead>
        <tbody>
          {runs.map((r, i) => (
            <tr key={r.id}>
              <td style={{ color: COLORS[i % COLORS.length] }}>{label(r)}</td>
              <td>{summaryText(r)}</td>
              <td className="muted small cfg">{configText(r)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function summaryText(r: Run): string {
  const s = r.summary as Record<string, number> | null
  if (!s) return r.status
  if (s.accuracy !== undefined) return `exactitud ${(100 * s.accuracy).toFixed(1)} %`
  if (s.r2 !== undefined) return `R² ${s.r2.toFixed(3)}`
  return r.status
}

function configText(r: Run): string {
  const t = (r.config.train ?? {}) as Record<string, unknown>
  const g = (r.config.graph as { layers?: unknown[] } | undefined)?.layers?.length
  return [g !== undefined ? `${g} capas` : '', t.optimizer, t.lr !== undefined ? `lr ${t.lr}` : '',
    t.batch_size !== undefined ? `lote ${t.batch_size}` : '', t.epochs !== undefined ? `${t.epochs} ép.` : ''].filter(Boolean).join(' · ')
}
