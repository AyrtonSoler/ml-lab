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
          <button className="small ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>← Previous</button>
          <span className="muted small">Characters {offset.toLocaleString()} to {Math.min(total, offset + PAGE).toLocaleString()} of {total.toLocaleString()}</span>
          <button className="small ghost" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>Next →</button>
        </div>
        <pre className="textview">{chunk}</pre>
      </div>
    )
  }
  return (
    <div>
      <dl className="facts">
        <div><dt>Characters</dt><dd>{total.toLocaleString()}</dd></div>
        <div><dt>Lines</dt><dd>{p.lines?.toLocaleString()}</dd></div>
        <div><dt>Words</dt><dd>{p.words?.toLocaleString()}</dd></div>
        <div><dt>Different characters</dt><dd>{p.vocab}</dd></div>
        <div><dt>Bits per character, no context</dt><dd>{p.unigram_bits}</dd></div>
      </dl>
      <p className="card-sub">The last number is what you get by only counting how often each character appears. A language
        model that learns from context should get below it.</p>
      <h3 className="card-title">Most common characters</h3>
      <p className="card-sub">↵ is a line break, ␠ a space. Hover a bar for its count.</p>
      <div className="charbars">
        {(p.chars_top ?? []).slice(0, 60).map((c) => (
          <div key={c.ch} title={`${JSON.stringify(c.ch)}: ${c.count.toLocaleString()} (${(100 * c.count / total).toFixed(2)} %)`}>
            <span className="bar" style={{ height: `${(100 * c.count) / max}%` }} />
            <code>{show(c.ch)}</code>
          </div>
        ))}
      </div>
      <h3 className="card-title">The beginning of the text</h3>
      <pre className="textview short">{(p.sample ?? '').slice(0, 1500)}</pre>
    </div>
  )
}
