import { useEffect, useMemo, useRef, useState } from 'react'
import { api, LiveSocket, type ClassicAlgo, type DatasetRow, type ServerMsg } from '../api'
import { describeError } from '../pages/Nets'
import { ClassicView, type BoundaryMsg, type PointsMsg } from './ClassicView'

interface Cell { algo: string; run: string | null; status: string; points: PointsMsg | null; boundary: BoundaryMsg | null; acc: number | null; error?: string }
const DEFAULT = ['logistic', 'knn', 'tree', 'random_forest', 'svm', 'naive_bayes']
const NO_EXTRA = { clusters: null, overlay: null, embedding: null }

/** Same data, several models side by side: each one draws its own decision regions. Jobs run one after another
 *  (they are quick) so a guest never exceeds the simultaneous-jobs limit. */
export function BoundaryPlayground() {
  const [algos, setAlgos] = useState<ClassicAlgo[]>([])
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [dsId, setDsId] = useState('')
  const [chosen, setChosen] = useState<Set<string>>(new Set(DEFAULT))
  const [cells, setCells] = useState<Cell[]>([])
  const [err, setErr] = useState<string | null>(null)
  const socket = useMemo(() => new LiveSocket(), [])
  const cellsRef = useRef<Cell[]>([])
  cellsRef.current = cells
  const dsRef = useRef<DatasetRow | null>(null)

  useEffect(() => {
    api.classicAlgorithms().then((a) => setAlgos(a.filter((x) => x.tasks.includes('classification') && x.family !== 'clustering' && x.family !== 'dimred'))).catch(() => {})
    // only tables whose target is a class (the profile knows; there are few tables, so ask for each)
    api.datasets().then(async (l) => {
      const tables = l.datasets.filter((d) => d.kind === 'tabular' && d.meta.target)
      const details = await Promise.all(tables.map((d) => api.dataset(d.id).catch(() => null)))
      const ok = tables.filter((_, i) => details[i]?.profile.target?.task === 'classification')
      setDatasets(ok)
      setDsId((c) => c || ok.find((d) => d.cols <= 3)?.id || ok[0]?.id || '')
    }).catch(() => {})
    socket.connect()
    return () => socket.close()
  }, [socket])
  dsRef.current = datasets.find((d) => d.id === dsId) ?? null

  function update(run: string, patch: Partial<Cell>) {
    setCells((cs) => cs.map((c) => (c.run === run ? { ...c, ...patch } : c)))
  }

  async function launch(i: number) {
    const c = cellsRef.current[i]
    const ds = dsRef.current
    if (!c || !ds) return
    try {
      const { run } = await api.startJob('classic', { algo: c.algo, dataset: ds.id, delay_ms: 0, recipe: { target: ds.meta.target } })
      socket.subscribe(run, ['points', 'boundary'])
      setCells((cs) => cs.map((x, k) => (k === i ? { ...x, run, status: 'running' } : x)))
    } catch (e) {
      setCells((cs) => cs.map((x, k) => (k === i ? { ...x, status: 'failed', error: describeError(e) } : x)))
      next()
    }
  }
  function next() {
    const i = cellsRef.current.findIndex((c) => c.status === 'pending')
    if (i >= 0) setTimeout(() => launch(i), 0)
  }

  useEffect(() => socket.on((m: ServerMsg) => {
    if (!('run' in m) || !cellsRef.current.some((c) => c.run === m.run)) return
    if (m.type === 'channel' && (m.channel === 'points' || m.channel === 'boundary')) update(m.run, { [m.channel]: m.data })
    if (m.type === 'status' && ['done', 'failed', 'stopped'].includes(m.status)) {
      socket.unsubscribe(m.run)
      update(m.run, { status: m.status, error: m.error })
      if (m.status === 'done') {
        api.report(m.run).then((r) => {
          const s = r.eval?.splits?.[r.eval?.eval_split]
          update(m.run, { acc: s?.accuracy ?? null, ...(r.visuals?.boundary ? { boundary: r.visuals.boundary } : {}), ...(r.visuals?.points ? { points: r.visuals.points } : {}) })
        }).catch(() => {})
      }
      next()
    }
  }), [socket]) // eslint-disable-line react-hooks/exhaustive-deps

  function go() {
    setErr(null)
    const list = algos.filter((a) => chosen.has(a.key)).map((a): Cell => ({ algo: a.key, run: null, status: 'pending', points: null, boundary: null, acc: null }))
    if (!list.length) { setErr('elige al menos un modelo'); return }
    cellsRef.current = list
    setCells(list)
    setTimeout(() => launch(0), 0)
  }

  const running = cells.some((c) => c.status === 'pending' || c.status === 'running')
  return (
    <div className="playground">
      <div className="card">
        <div className="row-controls">
          <label className="inline">Datos
            <select value={dsId} onChange={(e) => setDsId(e.target.value)}>
              {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.cols - 1} variables)</option>)}
            </select>
          </label>
          <button onClick={go} disabled={running || !dsId}>▶ Comparar</button>
        </div>
        <div className="multi">
          {algos.map((a) => (
            <label key={a.key} className="check small" title={a.description}>
              <input type="checkbox" checked={chosen.has(a.key)} onChange={(e) => setChosen((s) => { const n = new Set(s); if (e.target.checked) n.add(a.key); else n.delete(a.key); return n })} />{a.name}
            </label>
          ))}
        </div>
        <p className="muted small">Los mismos puntos con distintos modelos: compara cómo cada uno separa las clases (líneas rectas, escalones,
          curvas suaves, islas). Con más de 2 variables el plano es una proyección PCA. Los datasets 2D se crean en Datasets → «Crear 2D».</p>
        {err && <p className="error small">{err}</p>}
      </div>
      <div className="pg-grid">
        {cells.map((c) => (
          <div key={c.algo} className="card">
            <div className="toolbar"><strong>{algos.find((a) => a.key === c.algo)?.name}</strong><div className="spacer" />
              {c.acc !== null ? <span className="tag">{(100 * c.acc).toFixed(1)} %</span> : <span className={`pill ${c.status}`}>{c.status === 'pending' ? 'en cola' : c.status}</span>}</div>
            {c.points ? <ClassicView {...NO_EXTRA} points={c.points} boundary={c.boundary} /> : <div className="empty muted small">{c.error ?? 'esperando…'}</div>}
          </div>
        ))}
      </div>
    </div>
  )
}
