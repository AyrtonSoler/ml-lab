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
import { SchemaForm, hasLevel, schemaDefaults } from '../components/SchemaForm'
import { ModelView, type ModelMsg } from '../components/ModelView'
import { TreeView, type TreeMsg } from '../components/TreeView'
import { asButton } from '../a11y'

const CHANNELS = ['points', 'boundary', 'clusters', 'tree', 'overlay', 'embedding', 'model']
const ACTIVE = new Set(['queued', 'running', 'paused'])
const FAMILIES: Record<string, string> = {
  regression: 'Regression', classification: 'Classification', supervised: 'Classification and regression',
  clustering: 'Clustering', dimred: 'Dimensionality reduction',
}
const SCORE_KEYS = /(acc|r2|explained|cumulative|auc|f1)$/

type Cols = { step: number[]; [k: string]: (number | null)[] }

interface Visuals {
  points: PointsMsg | null; boundary: BoundaryMsg | null; clusters: ClustersMsg | null; tree: TreeMsg | null
  overlay: OverlayMsg | null; embedding: EmbeddingMsg | null; model: ModelMsg | null
}
const NO_VISUALS: Visuals = { points: null, boundary: null, clusters: null, tree: null, overlay: null, embedding: null, model: null }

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
  const [side, setSide] = useState<'setup' | 'runs'>('setup')
  const [runView, setRunView] = useState<'progress' | 'model' | 'results' | null>(null)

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

  // Curves already recorded (a finished run, or one that started before it was opened).
  const loadHistory = useCallback((runId: string) => {
    api.metrics(runId).then((m) => {
      if (selectedRef.current !== runId || !m.columns.step) return
      const c: Cols = { step: m.columns.step as number[] }
      for (const [k, v] of Object.entries(m.columns)) if (k !== 'step') c[k] = v
      cols.current = c
      setSeries(seriesFor(Object.keys(c).filter((k) => k !== 'step')))
      setVersion((v) => v + 1)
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
    setSelected(runId); setRunView(null)
    socket.subscribe(runId, CHANNELS)
    const r = runs.find((x) => x.id === runId)
    if (r && !ACTIVE.has(r.status)) { fetchReport(runId); loadHistory(runId) }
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

  const view = runView ?? (run && !ACTIVE.has(run.status) ? 'results' : 'progress')
  const dsName = (id: unknown) => datasets.find((d) => d.id === id)?.name ?? String(id ?? '')
  const props = algo?.schema.properties ?? {}
  const canTrain = !blocked && !!dsId && !!algo && !needsTarget && !mismatch
  const tabs: [typeof view, string][] = [['progress', 'Progress'], ...(vis.tree || vis.model ? [['model', 'The model'] as [typeof view, string]] : []), ['results', 'Results']]

  return (
    <div className="lab">
      {blocked && <div className="banner warn">{avail?.message ?? 'The lab is not available right now'}</div>}
      <div className="bench">
        <aside className="bench-side">
          <div className="side-tabs" role="tablist">
            <button role="tab" aria-selected={side === 'setup'} className={side === 'setup' ? 'on' : ''} onClick={() => setSide('setup')}>Setup</button>
            <button role="tab" aria-selected={side === 'runs'} className={side === 'runs' ? 'on' : ''} onClick={() => setSide('runs')}>
              Runs <span className="count">{runs.length}</span></button>
          </div>

          {side === 'setup' && (
            <div className="side-body">
              <section>
                <h3>Data</h3>
                <label>Dataset
                  <select value={dsId} onChange={(e) => setDsId(e.target.value)} onFocus={loadDatasets}>
                    {datasets.length === 0 && <option value="">No datasets yet</option>}
                    {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} · {d.kind === 'image' ? 'images' : 'table'} ({d.rows.toLocaleString()})</option>)}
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
              </section>

              <section>
                <h3>Algorithm</h3>
                <label>
                  <select value={algoKey} onChange={(e) => setAlgoKey(e.target.value)} aria-label="Algorithm">
                    {Object.entries(grouped).map(([fam, list]) => (
                      <optgroup key={fam} label={FAMILIES[fam] ?? fam}>
                        {list.map((a) => <option key={a.key} value={a.key}>{a.name}{a.gpu ? ' (GPU)' : ''}</option>)}
                      </optgroup>
                    ))}
                  </select>
                </label>
                {algo && <p className="muted small algo-desc">{algo.description}</p>}
                {mismatch && <p className="error small">{mismatch}</p>}
                {needsTarget && <p className="error small">This algorithm needs a target column.</p>}
                {algo && hasLevel(props, 'basic') && <SchemaForm props={props} values={params} onChange={setParams} level="basic" />}
                <details className="more">
                  <summary>More settings</summary>
                  {algo && hasLevel(props, 'advanced') && <SchemaForm props={props} values={params} onChange={setParams} level="advanced" />}
                  <div className="grid2">
                    <label>Validation share<input type="number" min={0} max={0.4} step={0.05} value={split.val}
                      onChange={(e) => setSplit({ ...split, val: Number(e.target.value) })} /></label>
                    <label>Test share<input type="number" min={0} max={0.5} step={0.05} value={split.test}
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
                  <p className="muted small">Scaling is fitted on the training rows only. The pause does not change the
                    result. It slows the run down so you can watch each step.</p>
                </details>
              </section>
            </div>
          )}

          {side === 'runs' && (
            <div className="side-body runs">
              {runs.length === 0 && <p className="muted small">No runs yet.</p>}
              <ul>
                {runs.map((r) => (
                  <li key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => select(r.id)} {...asButton} aria-current={(r.id === selected) || undefined}>
                    <span className={`dot ${r.status}`} aria-hidden />
                    <span className="grow">{dsName(r.config.dataset)} · {algos.find((a) => a.key === r.config.algo)?.name ?? String(r.config.algo)}</span>
                    {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                    <span className="muted small right">{headline(r)}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="side-foot">
            {error && <p className="error small">{error}</p>}
            <button className="primary wide" onClick={start} disabled={!canTrain} title={blocked ? avail?.message ?? '' : ''}>Train</button>
          </div>
        </aside>

        <section className="bench-main">
          {!run && (
            <div className="empty-state">
              <h2>Train a classic model</h2>
              {datasets.length === 0
                ? <p>You need a dataset first. Iris and a few others are one click away on the Data page.</p>
                : <p>Pick a dataset and an algorithm on the left, then press Train. You can watch it fit step by step,
                  and the evaluation shows up here when it finishes.</p>}
              {runs.length > 0 && <p className="muted">Or open one of your {runs.length} earlier runs from the Runs tab.</p>}
            </div>
          )}
          {run && (
            <>
              <div className="run-head">
                <div>
                  <h2>{runAlgo?.name ?? String(run.config.algo)} <code>{run.id.slice(0, 6)}</code>
                    <span className={`pill ${run.status}`}>{run.status}</span></h2>
                  <p className="muted small">{dsName(run.config.dataset)} · {run.device}{headline(run) !== run.status ? ` · ${headline(run)}` : ''}</p>
                </div>
                <div className="spacer" />
                {ACTIVE.has(run.status) && (
                  <>
                    {run.status === 'paused'
                      ? <button className="small" onClick={() => api.control(run.id, 'resume').catch((e) => setError(describeError(e)))}>Resume</button>
                      : <button className="small ghost" onClick={() => api.control(run.id, 'pause').catch((e) => setError(describeError(e)))}>Pause</button>}
                    <button className="small danger" onClick={() => api.control(run.id, 'stop').catch((e) => setError(describeError(e)))}>Stop</button>
                  </>
                )}
                {!ACTIVE.has(run.status) && <RunActions run={run} onDeleted={() => { setSelected(null); refreshRuns() }} />}
              </div>
              {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? error ?? 'failed')}</div>}

              <div className="view-tabs" role="tablist">
                {tabs.map(([k, label]) => (
                  <button key={k} role="tab" aria-selected={view === k} className={view === k ? 'on' : ''} onClick={() => setRunView(k)}>{label}</button>
                ))}
              </div>

              {view === 'progress' && (
                <>
                  {cols.current.step.length > 1
                    ? <ChartPair titles={chartTitles(series.map((x) => x.key))} series={series} data={cols.current} version={version}
                      xLabel={X_LABELS[String(run.config.algo)] ?? 'step'} />
                    : ACTIVE.has(run.status) && <div className="card muted small">Waiting for the first step…</div>}
                  {logs.length > 0 && ACTIVE.has(run.status) && <p className="muted small log-line">{logs[logs.length - 1]}</p>}
                  {(vis.points || vis.embedding || vis.clusters) && (
                    <div className="card"><h3 className="card-title">{planeTitle(vis)}</h3><ClassicView points={vis.points} boundary={vis.boundary} clusters={vis.clusters} overlay={vis.overlay} embedding={vis.embedding} /></div>
                  )}
                  {cols.current.step.length <= 1 && !vis.points && !vis.embedding && !vis.clusters && !ACTIVE.has(run.status) && (
                    <div className="card muted small">This run recorded nothing to watch. Its numbers are under Results.</div>
                  )}
                </>
              )}

              {view === 'model' && vis.model && (
                <div className="card"><ModelView m={vis.model} classes={vis.points?.classes ?? null} /></div>
              )}
              {view === 'model' && vis.model?.kind === 'svm' && vis.points && (
                <div className="card"><h3 className="card-title">Support vectors on the plane</h3>
                  <ClassicView points={vis.points} boundary={vis.boundary} clusters={null} overlay={vis.overlay} embedding={null} /></div>
              )}
              {view === 'model' && vis.tree && (
                <div className="card">
                  <h3 className="card-title">The tree</h3>
                  <p className="card-sub">Each box is a question about one column. Rows go left when the answer is yes. The
                    leaves at the bottom hold the prediction.</p>
                  <TreeView tree={vis.tree} classes={vis.points?.classes ?? null} />
                </div>
              )}

              {view === 'results' && (
                report
                  ? <div className="card"><h3 className="card-title">Evaluation</h3><EvalReport report={report} /></div>
                  : <div className="card muted small">{ACTIVE.has(run.status) ? 'Results appear when training finishes.' : 'This run has no evaluation.'}</div>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  )
}

function planeTitle(v: Visuals): string {
  if (v.embedding) return 'The data in two dimensions'
  if (v.clusters) return 'Clusters on the plane'
  return 'Predictions on the plane'
}

const METRIC_WORDS: Record<string, string> = {
  acc: 'accuracy', r2: 'R²', loss: 'loss', logloss: 'log loss', mlogloss: 'log loss', multi_logloss: 'log loss',
  binary_logloss: 'log loss', rmse: 'RMSE', l2: 'squared error', mae: 'MAE', l1: 'absolute error', error: 'error rate',
  merror: 'error rate', leaves: 'leaves', inertia: 'inertia', explained: 'this component', cumulative: 'all so far',
  kl: 'KL divergence', clusters: 'clusters', noise_frac: 'share of noise points',
}
// Training lines in one color family, validation in another, the same way on every page.
const PAIR_COLORS: Record<string, [string, string]> = { score: ['c1', 'c3'], other: ['c8', 'c2'] }

function seriesFor(keys: string[]): Series[] {
  let extra = 0
  return keys.map((k) => {
    const m = /^(train|val)_(.+)$/.exec(k)
    const metric = m ? m[2] : k
    const score = SCORE_KEYS.test(k)
    const word = METRIC_WORDS[metric] ?? metric.replace(/_/g, ' ')
    const label = m ? `${m[1] === 'train' ? 'training' : 'validation'} ${word}` : word
    const color = m ? PAIR_COLORS[score ? 'score' : 'other'][m[1] === 'train' ? 0 : 1] : ['c4', 'c6', 'c5', 'c7'][extra++ % 4]
    return { key: k, label, color, scale: score ? 'y2' : undefined }
  })
}

/** Titles for the two charts, read from the series the run recorded. */
function chartTitles(keys: string[]): [string, string] {
  const first = keys.includes('leaves') ? 'Leaves' : keys.includes('inertia') ? 'Inertia (lower means tighter clusters)'
    : keys.includes('kl') ? 'KL divergence' : keys.includes('clusters') ? 'Clusters' : 'Loss'
  const second = keys.some((k) => k.endsWith('acc')) ? 'Accuracy' : keys.some((k) => k.endsWith('r2')) ? 'R²'
    : keys.includes('explained') ? 'Share of the variance explained' : 'Score'
  return [first, second]
}

const X_LABELS: Record<string, string> = {
  linear: 'epoch', logistic: 'epoch', knn: 'k', tree: 'depth', random_forest: 'trees', gradient_boosting: 'round', xgboost: 'round',
  lightgbm: 'round', kmeans: 'iteration', pca: 'component', tsne: 'iteration',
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
