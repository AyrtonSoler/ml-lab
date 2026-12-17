import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { asButton } from '../a11y'

const ROW_H = 30
const PAGE = 200
const VIEW_H = 460

// Virtualized table: only the visible rows are rendered, and pages of 200 rows are fetched on demand.
export function DataTable({ id, total, columns }: { id: string; total: number; columns: string[] }) {
  const [scroll, setScroll] = useState(0)
  const [sort, setSort] = useState<{ col: string; desc: boolean } | null>(null)
  const pages = useRef(new Map<number, unknown[][]>())
  const loading = useRef(new Set<number>())
  const [, setTick] = useState(0)

  useEffect(() => { pages.current.clear(); loading.current.clear(); setTick((t) => t + 1) }, [id, sort])

  const ensure = useCallback((page: number) => {
    if (pages.current.has(page) || loading.current.has(page) || page * PAGE >= total) return
    loading.current.add(page)
    api.datasetRows(id, page * PAGE, PAGE, sort?.col, sort?.desc).then((r) => {
      pages.current.set(page, r.rows)
      loading.current.delete(page)
      setTick((t) => t + 1)
    }).catch(() => loading.current.delete(page))
  }, [id, sort, total])

  const first = Math.floor(scroll / ROW_H)
  const count = Math.ceil(VIEW_H / ROW_H) + 4
  const firstPage = Math.floor(first / PAGE)
  const lastPage = Math.floor(Math.min(total - 1, first + count) / PAGE)
  for (let p = firstPage; p <= lastPage; p++) ensure(p)

  const rows = []
  for (let i = first; i < Math.min(total, first + count); i++) {
    const row = pages.current.get(Math.floor(i / PAGE))?.[i % PAGE]
    rows.push(
      <div key={i} className="tr" style={{ top: i * ROW_H }}>
        <span className="td idx">{i}</span>
        {columns.map((_, j) => {
          const v = row?.[j]
          return <span key={j} className={`td ${typeof v === 'number' ? 'num' : ''} ${v === null ? 'null' : ''}`}>
            {row ? (v === null ? '∅' : typeof v === 'number' ? fmt(v) : String(v)) : '…'}
          </span>
        })}
      </div>,
    )
  }

  return (
    <div className="datatable">
      <div className="thead">
        <span className="td idx">#</span>
        {columns.map((c) => (
          <span key={c} className="td th" title="Sort by this column"
            aria-sort={sort?.col === c ? (sort.desc ? 'descending' : 'ascending') : undefined}
            onClick={() => setSort((s) => (s?.col === c ? (s.desc ? null : { col: c, desc: true }) : { col: c, desc: false }))} {...asButton}>
            {c}{sort?.col === c ? (sort.desc ? ' ▼' : ' ▲') : ''}
          </span>
        ))}
      </div>
      <div className="tbody" style={{ height: VIEW_H }} onScroll={(e) => setScroll(e.currentTarget.scrollTop)}>
        <div style={{ height: total * ROW_H, position: 'relative' }}>{rows}</div>
      </div>
      <p className="muted small">{total.toLocaleString()} rows. Click a column name to sort by it, and again to reverse. Empty cells show as ∅.</p>
    </div>
  )
}

export function fmt(v: number): string {
  if (Number.isInteger(v)) return v.toLocaleString()
  const a = Math.abs(v)
  return a !== 0 && (a < 1e-3 || a >= 1e6) ? v.toExponential(3) : v.toFixed(4).replace(/0+$/, '').replace(/\.$/, '')
}
