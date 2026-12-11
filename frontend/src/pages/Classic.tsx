import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api, ApiError, LiveSocket, type Availability, type ClassicAlgo, type DatasetDetail, type DatasetRow, type Run,
  type ServerMsg, type User,
} from '../api'
import { useOpenRun } from '../nav'
import { ClassicView, type BoundaryMsg, type ClustersMsg, type EmbeddingMsg, type OverlayMsg, type PointsMsg } from '../components/ClassicView'
import { EvalReport } from '../components/EvalReport'
import { ChartPair, type Series } from '../components/LiveChart'
import { RunActions } from '../components/RunActions'
import { SchemaForm, schemaDefaults } from '../components/SchemaForm'
import { TreeView, type TreeMsg } from '../components/TreeView'

const CHANNELS = ['points', 'boundary', 'clusters', 'tree', 'overlay', 'embedding']
const ACTIVE = new Set(['queued', 'running', 'paused'])
const FAMILIES: Record<string, string> = {
  regression: 'Regression', classification: 'Classification', supervised: 'Classification and regression',
  clustering: 'Clustering', dimred: 'Dimensionality reduction',
}
const SERIES_COLORS = ['c8', 'c2', 'c1', 'c3', 'c7', 'c4', 'c6', 'c5']
const SCORE_KEYS = /(acc|r2|explained|cumulative|auc|f1)$/

type Cols = { step: number[]; [k: string]: (number | null)[] }

interface Visuals {
  points: PointsMsg | null; boundary: BoundaryMsg | null; clusters: ClustersMsg | null; tree: TreeMsg | null
  overlay: OverlayMsg | null; embedding: EmbeddingMsg | null
}
const NO_VISUALS: Visuals = { points: null, boundary: null, clusters: null, tree: null, overlay: null, embedding: null }

export function Classic({ user }: { user: User }) {
  const [algos, setAlgos] = useState<ClassicAlgo[]>([])
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [dsId, setDsId] = useState<string>('')
  const [ds, setDs] = useState<DatasetDetail | null>(null)
  const [algoKey, setAlgoKey] = useState('logistic')
  const [params, setParams] = useState<Record<string, unknown>>({})
  const [target, setTarget] = useState<string | null>(null)
  const [split, setSplit] = useState({ val: 0.15, test: 0.15, scaling: 'standard' })
  const [delay, setDelay] = useState<number | null>(null)
  const [maxRows, setMaxRows] = useState(20000)

  const [runs, setRuns] = useState<Run[]>([])
  const [avail, setAvail] = useState<Availability | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [logs, setLogs] = useState<string[]>([])
  const [vis, setVis] = useState<Visuals>(NO_VISUALS)
  const [report, setReport] = useState<Record<string, any> | null>(null)
  const cols = useRef<Cols>({ step: [] })
  const [series, setSeries] = useState<Series[]>([])
  const [version, setVersion] = useState(0)

  const socket = useMemo(() => new LiveSocket(), [])
  const selectedRef = useRef<string | null>(null)
  selectedRef.current = selected

  const refreshRuns = useCallback(() => api.runs().then((r) => setRuns(r.filter((x) => x.kind === 'classic'))).catch(() => {}), [])

  useEffect(() => {
    api.classicAlgorithms().then(setAlgos).catch(() => {})
    api.availability().then(setAvail).catch(() => {})
    refreshRuns()
    socket.connect()
    return () => socket.close()
  }, [socket, refreshRuns])

  const loadDatasets = useCallback(() => {
    api.datasets().then((l) => {
      const usable = l.datasets.filter((d) => d.kind !== 'text')
      setDatasets(usable)
      setDsId((cur) => cur || usable[0]?.id || '')
    }).catch(() => {})
  }, [])
  useEffect(loadDatasets, [loadDatasets])

  useEffect(() => {
    if (!dsId) { setDs(null); return }
    api.dataset(dsId).then((d) => { setDs(d); setTarget(d.meta.target ?? null) }).catch(() => setDs(null))
  }, [dsId])

  const algo = algos.find((a) => a.key === algoKey)
  useEffect(() => {
    if (algo) { setParams(schemaDefaults(algo.schema.properties)); setDelay(null) }
  }, [algo])

  const fetchReport = useCallback((runId: string) => {
    api.report(runId).then((r) => {
      if (selectedRef.current !== runId) return
      setReport(r.eval)
      if (r.visuals) setVis((v) => ({ ...v, ...r.visuals }))
    }).catch(() => {})
  }, [])

  useEffect(() => socket.on((m: ServerMsg) => {
    if (m.type === 'availability') { api.availability().then(setAvail).catch(() => {}); return }
    if (m.type === 'status') {
      refreshRuns()
      if (m.run === selectedRef.current && m.status === 'done') fetchReport(m.run)
      if (m.run === selectedRef.current && m.status === 'failed' && m.error) setError(m.error)
    }
    if (!('run' in m) || m.run !== selectedRef.current) return
    if (m.type === 'metrics') {
      const c = cols.current
      let added = false
      for (const p of m.points) {
        for (const k of Object.keys(p)) {
          if (k !== 'step' && !(k in c)) { c[k] = c.step.map(() => null); added = true }
        }
        c.step.push(p.step)
        for (const k of Object.keys(c)) if (k !== 'step') c[k].push(p[k] ?? null)
      }
      if (added) setSeries(seriesFor(Object.keys(c).filter((k) => k !== 'step')))
      setVersion((v) => v + 1)
    } else if (m.type === 'channel' && CHANNELS.includes(m.channel)) {
      setVis((v) => ({ ...v, [m.channel]: m.data }))
    } else if (m.type === 'log') {
      setLogs((l) => [...l.slice(-30), m.text])
    }
  }), [socket, refreshRuns, fetchReport])

  useOpenRun(['classic'], (id) => { void select(id) })

  function select(runId: string) {
    if (selected) socket.unsubscribe(selected)
    cols.current = { step: [] }
    setSeries([]); setVersion((v) => v + 1); setVis(NO_VISUALS); setReport(null); setLogs([]); setError(null)
    setSelected(runId)
    socket.subscribe(runId, CHANNELS)
    const r = runs.find((x) => x.id === runId)
    if (r && !ACTIVE.has(r.status)) fetchReport(runId)
  }

  async function start() {
    if (!algo || !dsId) return
    setError(null)
    const isImage = ds?.kind === 'image'
    try {
      const { run } = await api.startJob('classic', {
        algo: algo.key, dataset: dsId, params, max_rows: maxRows,
        ...(delay !== null ? { delay_ms: delay } : {}),
        recipe: {
          ...(isImage ? {} : { target }), val: split.val, test: split.test, scaling: split.scaling,
          ...(target === null && !isImage ? { stratify: false } : {}),
        },
      }, algo.gpu && params.use_gpu !== false ? undefined : 'cpu')
      await refreshRuns()
      select(run)
    } catch (e) {
      setError(describeError(e))
    }
  }

  const run = runs.find((r) => r.id === selected) ?? null
  const blocked = avail ? !avail.you_can_train : false
  const runAlgo = run ? algos.find((a) => a.key === run.config.algo) : undefined
  const targetTask = ds?.profile.target?.name === target ? ds?.profile.target?.task : undefined
  // A dataset whose target is numeric should not open on a classifier (and the other way round).
  useEffect(() => {
    if (!algo || !targetTask || algo.tasks.includes(targetTask)) return
    const fallback = algos.find((a) => a.key === (targetTask === 'regression' ? 'linear' : 'logistic'))
    if (fallback) setAlgoKey(fallback.key)
  }, [algo, algos, targetTask])
  const mismatch = algo && targetTask && !algo.tasks.includes(targetTask)
    ? `${algo.name} does not do ${targetTask}. Pick another algorithm or another target.` : null
  const needsTarget = algo && !algo.tasks.includes('none') && ds?.kind === 'tabular' && !target

  const grouped = useMemo(() => {
    const g: Record<string, ClassicAlgo[]> = {}
    for (const a of algos) (g[a.family] ??= []).push(a)
    return g
  }, [algos])

  return (
    <div className="lab">
      {blocked && <div className="banner warn">⚠ {avail?.message ?? 'The lab is not available right now'}</div>}
      <main>
        <aside>
          <section className="card">
            <h2>Classic ML</h2>
            <label>Dataset
              <select value={dsId} onChange={(e) => setDsId(e.target.value)} onFocus={loadDatasets}>
                {datasets.length === 0 && <option value="">Add one under Data first</option>}
                {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} · {d.kind === 'image' ? 'images' : 'table'} ({d.rows})</option>)}
              </select>
            </label>
            {ds?.kind === 'tabular' && (
              <label>Target (what to predict)
                <select value={target ?? ''} onChange={(e) => setTarget(e.target.value || null)}>
                  <option value="">None (clustering or projection only)</option>
                  {ds.profile.columns?.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
                </select>
              </label>
            )}
            <label>Algorithm
              <select value={algoKey} onChange={(e) => setAlgoKey(e.target.value)}>
                {Object.entries(grouped).map(([fam, list]) => (
                  <optgroup key={fam} label={FAMILIES[fam] ?? fam}>
                    {list.map((a) => <option key={a.key} value={a.key}>{a.name}{a.gpu ? ' ⚡' : ''}</option>)}
                  </optgroup>
                ))}
              </select>
            </label>
            {algo && <p className="muted small">{algo.description}</p>}
            {mismatch && <p className="error">{mismatch}</p>}
            {needsTarget && <p className="error">This algorithm needs a target column.</p>}

            {algo && <SchemaForm props={algo.schema.properties} values={params} onChange={setParams} />}

            <details className="more">
              <summary>Data and speed</summary>
              <div className="grid2">
                <label>Validation<input type="number" min={0} max={0.4} step={0.05} value={split.val}
                  onChange={(e) => setSplit({ ...split, val: Number(e.target.value) })} /></label>
                <label>Test<input type="number" min={0} max={0.5} step={0.05} value={split.test}
                  onChange={(e) => setSplit({ ...split, test: Number(e.target.value) })} /></label>
                <label>Scaling
                  <select value={split.scaling} onChange={(e) => setSplit({ ...split, scaling: e.target.value })}>
                    <option value="standard">standardize</option><option value="minmax">min–max</option>
                    <option value="robust">robust</option><option value="none">none</option>
                  </select>
                </label>
                <label>Max rows<input type="number" min={100} max={200000} step={1000} value={maxRows}
                  onChange={(e) => setMaxRows(Number(e.target.value))} /></label>
              </div>
              <label>Pause between steps: {delay ?? algo?.default_delay_ms ?? 0} ms
                <input type="range" min={0} max={1500} step={10} value={delay ?? algo?.default_delay_ms ?? 0}
                  onChange={(e) => setDelay(Number(e.target.value))} />
              </label>
              <p className="muted small">Scaling is fitted on the training split only. The pause does not change the result;
                it only slows things down so you can see each step.</p>
            </details>
            {error && <p className="error">{error}</p>}
            <button onClick={start} disabled={blocked || !dsId || !algo || !!needsTarget}
              title={blocked ? avail?.message ?? '' : ''}>Train</button>
          </section>

          <section className="card runs">
            <h2>Runs</h2>
            {runs.length === 0 && <p className="muted small">No runs yet.</p>}
            <ul>
              {runs.map((r) => (
                <li key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => select(r.id)}>
                  <span className={`dot ${r.status}`} />
                  <code>{r.id.slice(0, 6)}</code>
                  <span>{algos.find((a) => a.key === r.config.algo)?.name ?? String(r.config.algo)}</span>
                  {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                  <span className="muted small right">{headline(r)}</span>
                </li>
              ))}
            </ul>
          </section>
        </aside>

        <section className="live">
          {!run && <div className="empty muted">Pick a dataset and an algorithm, then press Train. Or open a run from the list.</div>}
          {run && (
            <>
              <div className="card toolbar">
                <strong>{runAlgo?.name ?? String(run.config.algo)}</strong>
                <span className={`pill ${run.status}`}>{run.status}</span>
                <span className="muted small">{datasets.find((d) => d.id === run.config.dataset)?.name ?? String(run.config.dataset)} · {run.device}</span>
                <div className="spacer" />
                {ACTIVE.has(run.status) && (
                  <>
                    {run.status === 'paused'
                      ? <button className="small" onClick={() => api.control(run.id, 'resume').catch((e) => setError(describeError(e)))}>Resume</button>
                      : <button className="small" onClick={() => api.control(run.id, 'pause').catch((e) => setError(describeError(e)))}>Pause</button>}
                    <button className="small danger" onClick={() => api.control(run.id, 'stop').catch((e) => setError(describeError(e)))}>Stop</button>
                  </>
                )}
                <RunActions run={run} onDeleted={() => { setSelected(null); refreshRuns() }} />
              </div>
              {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? error ?? 'failed')}</div>}
              {logs.length > 0 && ACTIVE.has(run.status) && <div className="card small muted">{logs[logs.length - 1]}</div>}
              {series.length > 0 && (
                <ChartPair titles={[chartTitle(runAlgo), 'Score']} series={series} data={cols.current} version={version} />
              )}
              <div className="row">
                <div className="card"><ClassicView {...vis} /></div>
                {vis.tree && <div className="card grow"><h3>Tree</h3><TreeView tree={vis.tree} classes={vis.points?.classes ?? null} /></div>}
              </div>
              {report && <div className="card"><h3 className="card-title">Evaluation</h3><EvalReport report={report} /></div>}
            </>
          )}
        </section>
      </main>
    </div>
  )
}

function seriesFor(keys: string[]): Series[] {
  return keys.map((k, i) => ({
    key: k, label: k.replace(/_/g, ' '), color: SERIES_COLORS[i % SERIES_COLORS.length],
    scale: SCORE_KEYS.test(k) ? 'y2' : undefined,
  }))
}

function chartTitle(a: ClassicAlgo | undefined): string {
  switch (a?.key) {
    case 'knn': return 'Accuracy or R² for each k'
    case 'tree': return 'Metrics by depth'
    case 'random_forest': return 'Metrics by number of trees'
    case 'kmeans': return 'Inertia per iteration'
    case 'pca': return 'Variance explained per component'
    case 'tsne': return 'KL divergence per iteration'
    default: return a?.family === 'supervised' ? 'Metrics per round' : 'Training'
  }
}

function headline(r: Run): string {
  const s = r.summary as Record<string, number> | null
  if (!s || r.status !== 'done') return r.status
  if (s.accuracy !== undefined) return `acc ${(100 * s.accuracy).toFixed(1)}%`
  if (s.r2 !== undefined) return `R² ${s.r2.toFixed(3)}`
  if (s.silhouette !== undefined) return `sil ${s.silhouette.toFixed(2)}`
  return 'done'
}

function describeError(e: unknown): string {
  if (e instanceof ApiError) {
    if (Array.isArray(e.detail)) return e.detail.map((d: { loc?: string[]; msg?: string }) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join('; ')
    return e.message
  }
  return String(e)
}
