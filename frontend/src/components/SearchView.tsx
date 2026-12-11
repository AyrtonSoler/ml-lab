import { useMemo } from 'react'
import { LiveChart, type Series } from './LiveChart'
import { col } from '../theme'

export interface TrialRec {
  n: number; params: Record<string, number | string>; state: string; curve: (number | null)[]; value: number | null
  val_acc?: number | null; val_r2?: number | null; error?: string; params_count?: number
}
export interface TrialsMsg {
  trials: TrialRec[]; best: number | null; metric: 'val_acc' | 'val_r2'; n_trials: number; epochs: number
  importances?: Record<string, number>
}

const STATE: Record<string, { name: string; color: string }> = {
  complete: { name: 'completa', color: 'c3' }, pruned: { name: 'cortada', color: 'axis' },
  running: { name: 'en curso', color: 'c1' }, diverged: { name: 'divergió', color: 'c8' },
  invalid: { name: 'inválida', color: 'c8' },
}
const PARAM_NAMES: Record<string, string> = {
  lr: 'learning rate', weight_decay: 'weight decay', dropout: 'dropout', width: 'ancho',
  optimizer: 'optimizador', batch_size: 'lote', activation: 'activación',
}

const fmt = (v: number | string) => typeof v === 'number' ? (Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(1) : String(Math.round(v * 1000) / 1000)) : v

export function SearchView({ msg, onApply }: { msg: TrialsMsg; onApply?: (t: TrialRec) => void }) {
  const metricName = msg.metric === 'val_acc' ? 'exactitud val.' : 'R² val.'
  const keys = useMemo(() => [...new Set(msg.trials.flatMap((t) => Object.keys(t.params)))], [msg.trials])

  // validation loss per epoch for every trial: pruned ones stop early, which is what the pruner decided on
  const { cols, series } = useMemo(() => {
    const shown = msg.trials.slice(-40)
    const c: { step: number[]; [k: string]: (number | null)[] } = { step: Array.from({ length: msg.epochs }, (_, i) => i + 1) }
    const s: Series[] = []
    for (const t of shown) {
      c[`t${t.n}`] = c.step.map((_, i) => t.curve[i] ?? null)
      const best = t.n === msg.best
      s.push({ key: `t${t.n}`, label: `#${t.n}`, color: best ? col('c4') : STATE[t.state]?.color ?? col('axis'), width: best ? 3 : 1 })
    }
    return { cols: c, series: s }
  }, [msg.trials, msg.best, msg.epochs])

  const sorted = [...msg.trials].sort((a, b) => (a.value ?? Infinity) - (b.value ?? Infinity))
  const best = msg.trials.find((t) => t.n === msg.best)
  const count = (st: string) => msg.trials.filter((t) => t.state === st).length

  return (
    <div className="search">
      <p className="muted small">
        {msg.trials.length} de {msg.n_trials} pruebas · {count('complete')} completas · {count('pruned')} cortadas por el
        pruner (su curva iba peor que la mediana) · objetivo: mínima pérdida de validación en {msg.epochs} épocas.
      </p>
      {best && (
        <div className="best-trial">
          <strong>Mejor: prueba #{best.n}</strong>
          <span>pérdida val. {best.value?.toFixed(4)}</span>
          {best[msg.metric] != null && <span>{metricName} {(msg.metric === 'val_acc' ? 100 * best[msg.metric]! : best[msg.metric]!).toFixed(msg.metric === 'val_acc' ? 1 : 3)}{msg.metric === 'val_acc' ? ' %' : ''}</span>}
          {Object.entries(best.params).map(([k, v]) => <span key={k} className="tag">{PARAM_NAMES[k] ?? k}: {fmt(v)}</span>)}
          {onApply && <button className="small" onClick={() => onApply(best)}>Usar esta configuración</button>}
        </div>
      )}
      <LiveChart legend={false} title="Pérdida de validación por época de cada prueba (amarillo = mejor, gris = cortada)" series={series} data={cols} version={msg.trials.length * 1000 + msg.trials.reduce((a, t) => a + t.curve.length, 0)} />
      {msg.importances && Object.keys(msg.importances).length > 0 && (
        <div className="importance">
          <h3>Qué tanto importó cada hiperparámetro</h3>
          {Object.entries(msg.importances).map(([k, v]) => (
            <div key={k} className="imp-row"><span className="imp-name">{PARAM_NAMES[k] ?? k}</span>
              <span className="imp-bar"><i style={{ width: `${100 * v}%` }} /></span><span className="imp-val">{(100 * v).toFixed(0)} %</span></div>
          ))}
          <p className="muted small">Estimado con fANOVA: qué parte de la variación de la pérdida explica cada uno.</p>
        </div>
      )}
      <table className="metrics trials">
        <thead><tr><th>#</th><th>estado</th><th>pérdida val.</th><th>{metricName}</th>{keys.map((k) => <th key={k}>{PARAM_NAMES[k] ?? k}</th>)}<th /></tr></thead>
        <tbody>
          {sorted.map((t) => (
            <tr key={t.n} className={t.n === msg.best ? 'best' : ''}>
              <td>{t.n}</td>
              <td style={{ color: col(STATE[t.state]?.color ?? 'muted') }} title={t.error ?? ''}>{STATE[t.state]?.name ?? t.state}</td>
              <td>{t.value?.toFixed(4) ?? '—'}</td>
              <td>{t[msg.metric] != null ? (msg.metric === 'val_acc' ? `${(100 * t[msg.metric]!).toFixed(1)} %` : t[msg.metric]!.toFixed(3)) : '—'}</td>
              {keys.map((k) => <td key={k}>{t.params[k] !== undefined ? fmt(t.params[k]) : ''}</td>)}
              <td>{onApply && t.state === 'complete' && <button className="small ghost" onClick={() => onApply(t)}>usar</button>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
