import { useEffect, useState } from 'react'
import { api, type DatasetDetail } from '../api'

const PAGE = 6000
const show = (ch: string) => (ch === '\n' ? '↵' : ch === ' ' ? '␠' : ch === '\t' ? '⇥' : ch)

// Text dataset: character statistics (what a language model has to learn) and a paged reader.
export function TextView({ ds, full }: { ds: DatasetDetail; full: boolean }) {
  const p = ds.profile
  const [offset, setOffset] = useState(0)
  const [chunk, setChunk] = useState<string>(p.sample ?? '')
  useEffect(() => {
    if (!full) return
    api.text(ds.id, offset, PAGE).then((r) => setChunk(r.text)).catch(() => {})
  }, [ds.id, offset, full])
  const max = Math.max(1, ...(p.chars_top ?? []).map((c) => c.count))
  const total = p.chars ?? 0
  if (full) {
    return (
      <div>
        <div className="row-controls">
          <button className="small ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>← anterior</button>
          <span className="muted small">characters {offset.toLocaleString()}–{Math.min(total, offset + PAGE).toLocaleString()} of {total.toLocaleString()}</span>
          <button className="small ghost" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>siguiente →</button>
        </div>
        <pre className="textview">{chunk}</pre>
      </div>
    )
  }
  return (
    <div>
      <p className="small">
        {total.toLocaleString()} characters · {p.lines?.toLocaleString()} lines · {p.words?.toLocaleString()} words ·
        <b>{p.vocab}</b> distinct characters
      </p>
      <p className="muted small">
        Entropy without context: <b>{p.unigram_bits} bits per character</b>. That is the best a model can do by counting
        letter frequencies. A language model that learns context should get below it.
      </p>
      <h3>Most common characters</h3>
      <div className="charbars">
        {(p.chars_top ?? []).slice(0, 60).map((c) => (
          <div key={c.ch} title={`${JSON.stringify(c.ch)}: ${c.count.toLocaleString()} (${(100 * c.count / total).toFixed(2)} %)`}>
            <span className="bar" style={{ height: `${(100 * c.count) / max}%` }} />
            <code>{show(c.ch)}</code>
          </div>
        ))}
      </div>
      <h3>Sample</h3>
      <pre className="textview short">{(p.sample ?? '').slice(0, 1500)}</pre>
    </div>
  )
}
