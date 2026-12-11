import { useEffect, useState } from 'react'
import { api, type Run } from '../api'

const EXPORTABLE = new Set(['nn', 'seq', 'vae', 'rl'])
let formats: Promise<{ onnx: boolean; pt2: boolean }> | null = null

/** Buttons for a finished run: export the model, open the printable report, delete the run. */
export function RunActions({ run, onDeleted }: { run: Run; onDeleted: () => void }) {
  const [fmt, setFmt] = useState<{ onnx: boolean; pt2: boolean } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    formats ??= api.exportFormats().catch(() => ({ onnx: false, pt2: false }))
    formats.then(setFmt)
  }, [])
  const finished = run.status === 'done' || run.status === 'stopped'
  if (['queued', 'running', 'paused', 'waiting-gpu'].includes(run.status)) return null
  async function remove() {
    if (!window.confirm(`¿Borrar el run ${run.id.slice(0, 6)} con sus pesos y métricas? No se puede deshacer.`)) return
    try { await api.deleteRun(run.id); onDeleted() } catch (e) { setErr((e as Error).message) }
  }
  return (
    <>
      {finished && EXPORTABLE.has(run.kind) && fmt?.onnx && (
        <a className="button small ghost" href={api.exportUrl(run.id, 'onnx')} download
          title="ONNX: para ONNX Runtime (Python, C++, navegador…). La descripción de la entrada va dentro del archivo">⬇ ONNX</a>
      )}
      {finished && EXPORTABLE.has(run.kind) && (
        <a className="button small ghost" href={api.exportUrl(run.id, 'pt2')} download
          title="torch.export: torch.export.load(archivo).module() lo ejecuta sin el código del laboratorio">⬇ .pt2</a>
      )}
      <a className="button small ghost" href={api.reportUrl(run.id)} target="_blank" rel="noopener noreferrer"
        title="Reporte en una página: configuración, resultados y curvas; se puede imprimir o guardar">📄 Reporte</a>
      <button className="small ghost danger-text" onClick={remove} title="Borrar el run">🗑</button>
      {err && <span className="error small">{err}</span>}
    </>
  )
}
