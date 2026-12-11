import type { ColumnProfile } from '../api'
import { fmt } from './DataTable'

const KIND_LABEL: Record<string, string> = {
  numeric: 'numérica', categorical: 'categórica', boolean: 'booleana', text: 'texto', datetime: 'fecha',
}

export function ColumnCards({ columns, rows, target, onTarget }: {
  columns: ColumnProfile[]; rows: number; target?: string | null; onTarget?: (c: string) => void
}) {
  return (
    <div className="colcards">
      {columns.map((c) => (
        <div key={c.name} className={`colcard ${c.name === target ? 'is-target' : ''}`}>
          <div className="colcard-head">
            <strong title={c.name}>{c.name}</strong>
            <span className="tag">{KIND_LABEL[c.kind] ?? c.kind}</span>
          </div>
          <small className="muted">
            {c.unique.toLocaleString()} únicos
            {c.missing > 0 && <span className="warn-text"> · {c.missing.toLocaleString()} faltantes ({((100 * c.missing) / rows).toFixed(1)}%)</span>}
          </small>
          {c.hist && <MiniHist counts={c.hist.counts} />}
          {c.hist && (
            <small className="muted stats">
              mín {fmt(c.min!)} · med {fmt(c.median!)} · máx {fmt(c.max!)}<br />
              media {fmt(c.mean!)} · σ {fmt(c.std ?? 0)}
            </small>
          )}
          {c.top && <TopValues top={c.top} others={c.others ?? 0} />}
          {onTarget && (c.name === target
            ? <small className="ok-text">● objetivo</small>
            : <button className="ghost small" onClick={() => onTarget(c.name)}>usar como objetivo</button>)}
        </div>
      ))}
    </div>
  )
}

export function MiniHist({ counts }: { counts: number[] }) {
  const max = Math.max(...counts, 1)
  return (
    <div className="hist-bars mini">
      {counts.map((h, i) => <span key={i} style={{ height: `${(100 * h) / max}%` }} title={String(h)} />)}
    </div>
  )
}

function TopValues({ top, others }: { top: { value: string; count: number }[]; others: number }) {
  const max = Math.max(...top.map((t) => t.count), 1)
  return (
    <div className="topvals">
      {top.slice(0, 6).map((t) => (
        <div key={t.value} className="topval">
          <span className="topval-label" title={t.value}>{t.value}</span>
          <span className="topval-bar"><span style={{ width: `${(100 * t.count) / max}%` }} /></span>
          <small>{t.count.toLocaleString()}</small>
        </div>
      ))}
      {(top.length > 6 || others > 0) && (
        <small className="muted">+ {top.length - 6 > 0 ? `${top.length - 6} valores` : ''}{others ? ` (${others.toLocaleString()} filas más)` : ''}</small>
      )}
    </div>
  )
}
