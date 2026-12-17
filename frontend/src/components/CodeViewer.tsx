import { useEffect, useRef, useState } from 'react'
import { api, type CodeFile, type Run } from '../api'

const PY_KEYWORDS = new Set(('False None True and as assert async await break class continue def del elif else except finally for from ' +
  'global if import in is lambda nonlocal not or pass raise return try while with yield').split(' '))
const PY_TOKENS = /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|[rbfu]{0,2}"(?:[^"\\\n]|\\.)*"|[rbfu]{0,2}'(?:[^'\\\n]|\\.)*')|(@[\w.]+)|\b(\d[\d_]*(?:\.\d+)?(?:e[-+]?\d+)?)\b|\b([A-Za-z_]\w*)\b/g
const JSON_TOKENS = /("(?:[^"\\]|\\.)*")(\s*:)?|\b(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|true|false|null)\b/g

type Piece = string | { cls: string; text: string }

/** Splits source into plain text and classed tokens (comments, strings, keywords, numbers): enough to read code. */
function highlight(path: string, text: string): Piece[] {
  const out: Piece[] = []
  let last = 0
  const push = (start: number, piece: Piece, len: number) => {
    if (start > last) out.push(text.slice(last, start))
    out.push(piece)
    last = start + len
  }
  if (path.endsWith('.py')) {
    for (const m of text.matchAll(PY_TOKENS)) {
      const [all, comment, str, deco, num, word] = m
      const cls = comment ? 'tok-comment' : str ? 'tok-string' : deco ? 'tok-deco' : num ? 'tok-number'
        : word && PY_KEYWORDS.has(word) ? 'tok-keyword' : word && (word === 'self' || word === 'cls') ? 'tok-self' : null
      if (cls) push(m.index, { cls, text: all }, all.length)
    }
  } else if (path.endsWith('.json')) {
    for (const m of text.matchAll(JSON_TOKENS)) {
      const [all, str, colon, lit] = m
      if (str) push(m.index, { cls: colon ? 'tok-key' : 'tok-string', text: all }, all.length)
      else if (lit) push(m.index, { cls: 'tok-number', text: all }, all.length)
    }
  } else if (path.endsWith('.md') || path.endsWith('.txt')) {
    for (const m of text.matchAll(/^(#{1,6} .*|```.*)$|(`[^`\n]+`)|(\s#[^\n]*)$/gm)) {
      const [all, head, code, comment] = m
      push(m.index, { cls: head ? 'tok-keyword' : code ? 'tok-string' : comment ? 'tok-comment' : '', text: all }, all.length)
    }
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

function size(n: number): string {
  return n < 1024 ? `${n} B` : n < 1024 ** 2 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1024 ** 2).toFixed(1)} MB`
}

/** "Python code" in a run's Export menu: the run as a folder of code (model, weights, predict.py, train.py,
 * README) to read, copy file by file, or download as a ZIP. A native modal dialog: focus stays inside, Esc closes. */
export function CodeViewer({ run, onClose }: { run: Run; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  const [data, setData] = useState<{ folder: string; files: CodeFile[] } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [sel, setSel] = useState(0)
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    const d = ref.current
    d?.showModal()
    return () => d?.close()
  }, [])
  useEffect(() => {
    api.code(run.id).then(setData, (e) => setErr((e as Error).message))
  }, [run.id])
  const file = data?.files[sel]
  async function copy() {
    if (!file?.text) return
    try {
      await navigator.clipboard.writeText(file.text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch { setErr('Could not copy: the browser blocked the clipboard') }
  }
  function onListKey(e: React.KeyboardEvent) {
    if (!data || (e.key !== 'ArrowDown' && e.key !== 'ArrowUp')) return
    e.preventDefault()
    const next = (sel + (e.key === 'ArrowDown' ? 1 : -1) + data.files.length) % data.files.length
    setSel(next)
    ;(e.currentTarget.querySelectorAll('[role="tab"]')[next] as HTMLElement | undefined)?.focus()
  }
  return (
    <dialog ref={ref} className="code-dialog" aria-labelledby="code-title" onClose={onClose}
      onClick={(e) => e.target === e.currentTarget && ref.current?.close()}>
      <div className="code-head">
        <div>
          <h2 id="code-title">Python code</h2>
          <p className="muted small">
            Everything needed to use this model in another project, and to train it again: unzip, <code>pip install -r requirements.txt</code>,
            and start with the README.
          </p>
        </div>
        <a className="code-zip" href={api.codeZipUrl(run.id)} download>Download ZIP</a>
        <button className="small ghost" onClick={() => ref.current?.close()} aria-label="Close">✕</button>
      </div>
      {err && <p className="error" role="alert">{err}</p>}
      {!data && !err && <p className="muted" role="status">Preparing the code…</p>}
      {data && file && (
        <div className="code-body">
          <div className="code-files" role="tablist" aria-label={`Files in ${data.folder}`} aria-orientation="vertical" onKeyDown={onListKey}>
            {data.files.map((f, i) => (
              <button key={f.path} role="tab" id={`code-tab-${i}`} aria-selected={i === sel} aria-controls="code-panel"
                tabIndex={i === sel ? 0 : -1} className={i === sel ? 'sel' : undefined} onClick={() => setSel(i)}>
                <span className="mono">{f.path}</span>
                <small>{size(f.size)}</small>
              </button>
            ))}
          </div>
          <div className="code-panel" id="code-panel" role="tabpanel" aria-labelledby={`code-tab-${sel}`}>
            <div className="code-panel-head">
              <span className="mono">{data.folder}/{file.path}</span>
              {file.text !== null && (
                <button className="small" onClick={copy} aria-live="polite">{copied ? 'Copied' : 'Copy'}</button>
              )}
            </div>
            {file.text !== null ? (
              <pre className={/\.(md|txt)$/.test(file.path) ? 'code-src wrap' : 'code-src'} tabIndex={0} aria-label={`Contents of ${file.path}`}>
                <code>{highlight(file.path, file.text).map((p, i) =>
                  typeof p === 'string' ? p : <span key={i} className={p.cls}>{p.text}</span>)}</code>
              </pre>
            ) : (
              <p className="muted code-binary">
                Binary file ({size(file.size)}): the trained {file.path.endsWith('.pt') ? 'weights, loaded by the code with torch.load(…, weights_only=True)' : 'model'}.
                It comes in the ZIP.
              </p>
            )}
          </div>
        </div>
      )}
    </dialog>
  )
}
