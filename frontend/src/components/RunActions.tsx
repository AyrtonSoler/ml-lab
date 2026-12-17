import { useEffect, useRef, useState } from 'react'
import { api, type Run } from '../api'
import { CodeViewer } from './CodeViewer'

const EXPORTABLE = new Set(['nn', 'seq', 'vae', 'rl'])
const AS_CODE = new Set(['nn', 'classic', 'seq', 'vae', 'rl'])
let formats: Promise<{ onnx: boolean; pt2: boolean }> | null = null

/** Buttons for a finished run: export the model, open the printable report, delete the run. */
export function RunActions({ run, onDeleted, weights }: { run: Run; onDeleted: () => void; weights?: boolean }) {
  const [fmt, setFmt] = useState<{ onnx: boolean; pt2: boolean } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [code, setCode] = useState(false)
  const menu = useRef<HTMLDetailsElement>(null)
  useEffect(() => {
    formats ??= api.exportFormats().catch(() => ({ onnx: false, pt2: false }))
    formats.then(setFmt)
  }, [])
  const finished = run.status === 'done' || run.status === 'stopped'
  if (['queued', 'running', 'paused', 'waiting-gpu'].includes(run.status)) return null
  async function remove() {
    if (!window.confirm(`Delete run ${run.id.slice(0, 6)} with its weights and metrics? This cannot be undone.`)) return
    try { await api.deleteRun(run.id); onDeleted() } catch (e) { setErr((e as Error).message) }
  }
  return (
    <>
      <details className="menu-btn" ref={menu}>
        <summary>Export</summary>
        <div className="menu-list">
          {finished && AS_CODE.has(run.kind) && (
            <button className="menu-item" onClick={() => { menu.current?.removeAttribute('open'); setCode(true) }}>
              Python code<small>The model with predict.py and train.py, to use it in your own project</small>
            </button>
          )}
          {finished && EXPORTABLE.has(run.kind) && fmt?.onnx && (
            <a href={api.exportUrl(run.id, 'onnx')} download>ONNX model<small>For ONNX Runtime in Python, C++ or the browser</small></a>
          )}
          {finished && EXPORTABLE.has(run.kind) && (
            <a href={api.exportUrl(run.id, 'pt2')} download>PyTorch model (.pt2)<small>Load with torch.export.load(file).module()</small></a>
          )}
          {finished && weights && (
            <a href={api.checkpointUrl(run.id)} download>Raw weights (.pt)<small>The PyTorch state dict, for this lab or your own code</small></a>
          )}
          <a href={api.reportUrl(run.id)} target="_blank" rel="noopener noreferrer">Report<small>One page with the settings, results and curves</small></a>
        </div>
      </details>
      <button className="small ghost danger-text" onClick={remove} title="Delete this run">Delete</button>
      {err && <span className="error small">{err}</span>}
      {code && <CodeViewer run={run} onClose={() => setCode(false)} />}
    </>
  )
}
