import type { ColumnProfile } from '../api'
import { fmt } from './DataTable'

const KIND_LABEL: Record<string, string> = {
  numeric: 'number', categorical: 'category', boolean: 'yes or no', text: 'text', datetime: 'date',
}

/** One row per column: what it holds, its shape, and a button to make it the target. */
export function ColumnList({ columns, rows, target, onTarget }: {
  columns: ColumnProfile[]; rows: number; target?: string | null; onTarget?: (c: string) => void
}) {
  return (
    <ul className="col-list">
      {columns.map((c) => (
        <li key={c.name} className={c.name === target ? 'is-target' : ''}>
          <div className="col-name">
            <strong title={c.name}>{c.name}</strong>
            <span className="muted">{KIND_LABEL[c.kind] ?? c.kind}, {c.unique.toLocaleString()} different values</span>
            {c.missing > 0 && <span className="warn-text">{c.missing.toLocaleString()} empty ({((100 * c.missing) / rows).toFixed(1)}%)</span>}
          </div>
          <div className="col-shape">
            {c.hist && <MiniHist counts={c.hist.counts} lo={c.min!} hi={c.max!} />}
            {!c.hist && c.top && <ClassCounts top={c.top} others={c.others ?? 0} max={5} />}
          </div>
          {c.hist ? (
            <dl className="col-stats">
              <div><dt>Median</dt><dd>{fmt(c.median!)}</dd></div>
              <div><dt>Mean</dt><dd>{fmt(c.mean!)}</dd></div>
              <div><dt>Spread (σ)</dt><dd>{fmt(c.std ?? 0)}</dd></div>
            </dl>
          ) : <div />}
          <div className="col-action">
            {onTarget && (c.name === target ? <span className="ok-text">Target</span>
              : <button className="ghost small" onClick={() => onTarget(c.name)}>Make target</button>)}
            {!onTarget && c.name === target && <span className="ok-text">Target</span>}
          </div>
        </li>
      ))}
    </ul>
  )
}

export function MiniHist({ counts, lo, hi }: { counts: number[]; lo?: number; hi?: number }) {
  const max = Math.max(...counts, 1)
  return (
    <div className="mini-hist">
      <div className="hist-bars mini">
        {counts.map((h, i) => <span key={i} style={{ height: `${(100 * h) / max}%` }} title={`${h.toLocaleString()} rows`} />)}
      </div>
      {lo !== undefined && hi !== undefined && <div className="hist-ends"><span>{fmt(lo)}</span><span>{fmt(hi)}</span></div>}
    </div>
  )
}

/** Horizontal bars for the most common values of a category, or images per class. */
export function ClassCounts({ top, others = 0, max = 20 }: { top: { value: string; count: number }[]; others?: number; max?: number }) {
  const big = Math.max(...top.map((t) => t.count), 1)
  const rest = top.length - max
  return (
    <div className="topvals">
      {top.slice(0, max).map((t) => (
        <div key={t.value} className="topval">
          <span className="topval-label" title={t.value}>{t.value}</span>
          <span className="topval-bar"><span style={{ width: `${(100 * t.count) / big}%` }} /></span>
          <span className="topval-n">{t.count.toLocaleString()}</span>
        </div>
      ))}
      {(rest > 0 || others > 0) && (
        <span className="muted small">{rest > 0 ? `${rest} more values` : ''}{rest > 0 && others ? ', ' : ''}{others ? `${others.toLocaleString()} rows with other values` : ''}</span>
      )}
    </div>
  )
}
