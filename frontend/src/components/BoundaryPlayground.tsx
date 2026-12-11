import { useEffect, useMemo, useRef, useState } from 'react'
import { api, LiveSocket, type ClassicAlgo, type DatasetRow, type ServerMsg } from '../api'
import { describeError } from '../pages/Nets'
import { ClassicView, type BoundaryMsg, type PointsMsg } from './ClassicView'
import { classColor, rgb } from './palette'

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
    if (!list.length) { setErr('Choose at least one model.'); return }
    cellsRef.current = list
    setCells(list)
    setTimeout(() => launch(0), 0)
  }

  const running = cells.some((c) => c.status === 'pending' || c.status === 'running')
  const ds = datasets.find((d) => d.id === dsId)
  const shown = cells.find((c) => c.points)?.points ?? null
  return (
    <div className="bench">
      <aside className="bench-side">
        <div className="side-body">
          <section>
            <h3>Data</h3>
            <label>Points to separate
              <select value={dsId} onChange={(e) => setDsId(e.target.value)}>
                {datasets.length === 0 && <option value="">None yet</option>}
                {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.cols - 1} features)</option>)}
              </select>
            </label>
            <p className="muted small">{ds && ds.cols - 1 > 2
              ? 'This table has more than 2 features, so the plane is a flat projection of them (PCA). The regions are only a slice of what the model does.'
              : 'Two features: the plane is the data itself.'} You can draw your own points under Data, Create 2D.</p>
          </section>
          <section>
            <h3>Models</h3>
            <div className="model-checks">
              {algos.map((a) => (
                <label key={a.key} className="check" title={a.description}>
                  <input type="checkbox" checked={chosen.has(a.key)} onChange={(e) => setChosen((s) => { const n = new Set(s); if (e.target.checked) n.add(a.key); else n.delete(a.key); return n })} />{a.name}
                </label>
              ))}
            </div>
          </section>
        </div>
        <div className="side-foot">
          {err && <p className="error small">{err}</p>}
          <button className="primary wide" onClick={go} disabled={running || !dsId}>
            {running ? 'Training them one by one…' : `Compare ${chosen.size} model${chosen.size === 1 ? '' : 's'}`}</button>
        </div>
      </aside>

      <section className="bench-main">
        {cells.length === 0 && (
          <div className="empty-state">
            <h2>Same points, several models</h2>
            <p>Pick a table and the models to compare, then press Compare. Each one colors the plane by the class it would
              predict there, so you can see how differently they split the same data: straight lines, steps, smooth curves or
              islands.</p>
          </div>
        )}
        {cells.length > 0 && (
          <div className="card">
            <h3 className="card-title">{ds?.name ?? 'The data'}, {cells.length} model{cells.length === 1 ? '' : 's'}</h3>
            <p className="card-sub">The background color is the class each model predicts at that spot. Lighter means less sure.
              The percentage is how many of the rows it did not train on it gets right.</p>
            <div className="pg-grid">
              {cells.map((c) => (
                <figure key={c.algo} className="pg-cell">
                  <h4>{algos.find((a) => a.key === c.algo)?.name}
                    <span className="muted">{c.acc !== null ? `${(100 * c.acc).toFixed(1)}% right`
                      : c.status === 'pending' ? 'waiting its turn' : c.status === 'running' ? 'training…' : c.status}</span></h4>
                  {c.points ? <ClassicView {...NO_EXTRA} points={c.points} boundary={c.boundary} bare />
                    : <div className="pg-empty muted">{c.error ?? ''}</div>}
                </figure>
              ))}
            </div>
            {shown?.classes && (
              <div className="legend pg-key">
                {shown.classes.slice(0, 12).map((name, i) => <span key={name}><i style={{ background: rgb(classColor(i)) }} />{name}</span>)}
                <span><i className="ring-key" />validation rows have a ring</span>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  )
}
