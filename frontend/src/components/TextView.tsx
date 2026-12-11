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
          <span className="muted small">caracteres {offset.toLocaleString()}–{Math.min(total, offset + PAGE).toLocaleString()} de {total.toLocaleString()}</span>
          <button className="small ghost" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>siguiente →</button>
        </div>
        <pre className="textview">{chunk}</pre>
      </div>
    )
  }
  return (
    <div>
      <p className="small">
        {total.toLocaleString()} caracteres · {p.lines?.toLocaleString()} líneas · {p.words?.toLocaleString()} palabras ·
        vocabulario de <b>{p.vocab}</b> caracteres
      </p>
      <p className="muted small">
        Entropía sin contexto: <b>{p.unigram_bits} bits por carácter</b>. Es lo mejor que logra un modelo que solo cuenta
        frecuencias; un modelo de lenguaje que aprende el contexto debe quedar por debajo.
      </p>
      <h3>Caracteres más frecuentes</h3>
      <div className="charbars">
        {(p.chars_top ?? []).slice(0, 60).map((c) => (
          <div key={c.ch} title={`${JSON.stringify(c.ch)}: ${c.count.toLocaleString()} (${(100 * c.count / total).toFixed(2)} %)`}>
            <span className="bar" style={{ height: `${(100 * c.count) / max}%` }} />
            <code>{show(c.ch)}</code>
          </div>
        ))}
      </div>
      <h3>Muestra</h3>
      <pre className="textview short">{(p.sample ?? '').slice(0, 1500)}</pre>
    </div>
  )
}
