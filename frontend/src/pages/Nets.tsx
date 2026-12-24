import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api, ApiError, LiveSocket, type Availability, type DatasetDetail, type DatasetRow, type InferResult, type JsonSchemaProp,
  type NetGraph, type Run, type ServerMsg, type User,
} from '../api'
import { go, useOpenRun } from '../nav'
import { ClassicView, type BoundaryMsg, type PointsMsg } from '../components/ClassicView'
import { CompareView } from '../components/CompareView'
import { EvalReport } from '../components/EvalReport'
import { LayerEditor, PRESETS, fmtParams } from '../components/LayerEditor'
import { LiveChart, type Series } from '../components/LiveChart'
import { NeuronGraph, type GraphMsg } from '../components/NeuronGraph'
import {
  ArchView, FiltersView, GradientFlow, InspectView, LayerDetail, Mistakes, SamplesView,
  type FiltersMsg, type InspectMsg, type LayersMsg, type ProbeMsg, type SamplesMsg,
} from '../components/NetViews'
import { SCALING_HELP, ScalingOptions } from '../components/PreparePanel'
import { RunActions } from '../components/RunActions'
import { SchemaForm, schemaDefaults } from '../components/SchemaForm'
import { SearchView, type TrialRec, type TrialsMsg } from '../components/SearchView'
import { asButton } from '../a11y'

const CHANNELS = ['points', 'boundary', 'layers', 'graph', 'inspect', 'filters', 'probe', 'samples', 'trials']
const OPTIMIZERS = ['sgd', 'momentum', 'adam', 'adamw', 'rmsprop']
const ACTIVATIONS = ['relu', 'leaky_relu', 'gelu', 'silu', 'tanh', 'elu']
const ACTIVE = new Set(['queued', 'running', 'paused', 'waiting-gpu'])
const LOSS_COLORS: Record<string, string> = { train_loss: 'c8', val_loss: 'c2', train_acc: 'c1', val_acc: 'c3', val_r2: 'c3', lr: 'c7' }
const HIDDEN = new Set(['epoch', 'elapsed', 'lr'])
const BASIC_TRAIN = ['epochs', 'lr', 'optimizer', 'batch_size']

type Cols = { step: number[]; [k: string]: (number | null)[] }
interface Live {
  points: PointsMsg | null; boundary: BoundaryMsg | null; layers: LayersMsg | null; inspect: InspectMsg | null
  filters: FiltersMsg | null; probe: ProbeMsg | null; samples: SamplesMsg | null; trials: TrialsMsg | null
  graph: GraphMsg | null
}
const NO_LIVE: Live = { points: null, boundary: null, layers: null, inspect: null, filters: null, probe: null, samples: null, trials: null,
  graph: null }
const DEFAULT_SPACE = { lr: true, lr_min: 1e-4, lr_max: 3e-2, weight_decay: false, dropout: false, width: false,
  optimizers: [] as string[], batch_sizes: [] as number[], activations: [] as string[] }

export function Nets({ user }: { user: User }) {
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [dsId, setDsId] = useState('')
  const [ds, setDs] = useState<DatasetDetail | null>(null)
  const [target, setTarget] = useState<string | null>(null)
  const [scaling, setScaling] = useState('standard')
  const [graph, setGraph] = useState<NetGraph>(PRESETS[0].graph)
  const [trainSchema, setTrainSchema] = useState<Record<string, JsonSchemaProp> | null>(null)
  const [train, setTrain] = useState<Record<string, unknown>>({})
  const [maxRows, setMaxRows] = useState<number | null>(null)
  const [gpuPriority, setGpuPriority] = useState(false)
  const [initFrom, setInitFrom] = useState<string | null>(null)
  const [infer, setInfer] = useState<InferResult | null>(null)
  const [space, setSpace] = useState(DEFAULT_SPACE)
  const [search, setSearch] = useState({ n_trials: 20, trial_epochs: 8, pruning: true })
  const [batchText, setBatchText] = useState('')

  const [runs, setRuns] = useState<Run[]>([])
  const [avail, setAvail] = useState<Availability | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [compare, setCompare] = useState<Set<string>>(new Set())
  const [tab, setTab] = useState<'run' | 'compare'>('run')
  const [side, setSide] = useState<'setup' | 'runs'>('setup')
  const [runView, setRunView] = useState<'progress' | 'inside' | 'results' | null>(null)
  const [loadedFrom, setLoadedFrom] = useState<string | null>(null)
  const wantTarget = useRef<string | null | undefined>(undefined)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [logs, setLogs] = useState<string[]>([])
  const [live, setLive] = useState<Live>(NO_LIVE)
  const [report, setReport] = useState<Record<string, any> | null>(null)
  const [runInfer, setRunInfer] = useState<InferResult | null>(null)
  const [inspect, setInspect] = useState<number | null>(null)
  const [liveLr, setLiveLr] = useState<number | null>(null)
  const cols = useRef<Cols>({ step: [] })
  const [series, setSeries] = useState<Series[]>([])
  const [version, setVersion] = useState(0)

  const socket = useMemo(() => new LiveSocket(), [])
  const selectedRef = useRef<string | null>(null)
  selectedRef.current = selected

  const refreshRuns = useCallback(() => api.runs().then((r) => setRuns(r.filter((x) => x.kind === 'nn' || x.kind === 'nn_search'))).catch(() => {}), [])

  useEffect(() => {
    api.nnSchema().then((s) => { setTrainSchema(s.train.properties); setTrain({ ...schemaDefaults(s.train.properties), ...PRESETS[0].train }) }).catch(() => {})
    api.availability().then(setAvail).catch(() => {})
    refreshRuns()
    socket.connect()
    return () => socket.close()
  }, [socket, refreshRuns])

  const loadDatasets = useCallback(() => {
    api.datasets().then((l) => { const usable = l.datasets.filter((d) => d.kind !== 'text'); setDatasets(usable); setDsId((cur) => cur || usable[0]?.id || '') }).catch(() => {})
  }, [])
  useEffect(loadDatasets, [loadDatasets])

  useEffect(() => {
    if (!dsId) { setDs(null); return }
    api.dataset(dsId).then((d) => {
      setDs(d)
      setTarget(wantTarget.current !== undefined ? wantTarget.current : d.meta.target ?? null)
      wantTarget.current = undefined
      // switching between tables and images: start from a matching template
      setGraph((g) => {
        const wantImage = d.kind === 'image'
        const hasConvOrFlatten = g.layers.some((l) => l.type === 'conv' || l.type === 'flatten')
        if (wantImage === hasConvOrFlatten) return g
        const p = PRESETS.find((x) => x.for === (wantImage ? 'image' : 'tabular'))!
        setTrain((t) => ({ ...t, ...p.train }))
        return p.graph
      })
    }).catch(() => setDs(null))
  }, [dsId])

  const recipe = useMemo(() => ds?.kind === 'tabular' ? { target, scaling } : {}, [ds, target, scaling])

  // live shape inference while editing (debounced)
  useEffect(() => {
    if (!dsId || !ds || (ds.kind === 'tabular' && !target)) { setInfer(null); return }
    const t = setTimeout(() => {
      api.nnInfer({ graph, dataset: dsId, recipe, batch_size: Number(train.batch_size ?? 64), optimizer: String(train.optimizer ?? 'adam') })
        .then(setInfer).catch((e) => setInfer({ ok: false, error: describeError(e), path: '', input: [], task: '' }))
    }, 250)
    return () => clearTimeout(t)
  }, [graph, dsId, ds, recipe, target, train.batch_size, train.optimizer])

  const fetchReport = useCallback((runId: string) => {
    api.report(runId).then((r) => {
      if (selectedRef.current !== runId) return
      setReport(r.eval)
      if (r.visuals) setLive((v) => ({ ...v, ...r.visuals }))
    }).catch(() => {})
  }, [])

  const loadHistory = useCallback((runId: string) => {
    api.metrics(runId).then((m) => {
      if (selectedRef.current !== runId || !m.columns.step) return
      const c: Cols = { step: m.columns.step as number[] }
      for (const [k, v] of Object.entries(m.columns)) if (k !== 'step') c[k] = v
      cols.current = c
      setSeries(seriesFor(Object.keys(c)))
      setVersion((v) => v + 1)
    }).catch(() => {})
  }, [])

  useEffect(() => socket.on((m: ServerMsg) => {
    if (m.type === 'availability') { api.availability().then(setAvail).catch(() => {}); return }
    if (m.type === 'notice' && m.run === selectedRef.current) setNotice(m.message)
    if (m.type === 'status') {
      refreshRuns()
      if (m.run === selectedRef.current && ['done', 'stopped'].includes(m.status)) fetchReport(m.run)
      if (m.run === selectedRef.current && m.status === 'failed' && m.error) setError(m.error)
      if (m.run === selectedRef.current && m.status === 'running') setNotice(null)
    }
    if (!('run' in m) || m.run !== selectedRef.current) return
    if (m.type === 'metrics') {
      const c = cols.current
      let added = false
      for (const p of m.points) {
        for (const k of Object.keys(p)) if (k !== 'step' && !(k in c)) { c[k] = c.step.map(() => null); added = true }
        c.step.push(p.step)
        for (const k of Object.keys(c)) if (k !== 'step') c[k].push(p[k] ?? null)
      }
      if (added) setSeries(seriesFor(Object.keys(c)))
      setVersion((v) => v + 1)
    } else if (m.type === 'channel' && CHANNELS.includes(m.channel)) {
      setLive((v) => ({ ...v, [m.channel]: m.data }))
    } else if (m.type === 'log') {
      setLogs((l) => [...l.slice(-30), m.text])
    }
  }), [socket, refreshRuns, fetchReport])

  useOpenRun(['nn', 'nn_search'], (id) => { void select(id) })

  async function select(runId: string) {
    if (selected) socket.unsubscribe(selected)
    cols.current = { step: [] }
    setSeries([]); setVersion((v) => v + 1); setLive(NO_LIVE); setReport(null); setLogs([]); setError(null); setNotice(null)
    setRunInfer(null); setInspect(null); setLiveLr(null); setTab('run'); setRunView(null)
    setSelected(runId)
    selectedRef.current = runId
    socket.subscribe(runId, CHANNELS)
    // a run started a moment ago may not be in the list yet
    const r = runs.find((x) => x.id === runId) ?? await api.run(runId).catch(() => null)
    if (r && selectedRef.current === runId) {
      api.nnInfer({ graph: r.config.graph as NetGraph, dataset: String(r.config.dataset), recipe: r.config.recipe as Record<string, unknown> })
        .then((x) => selectedRef.current === runId && setRunInfer(x)).catch(() => {})
      loadHistory(runId)
      if (!ACTIVE.has(r.status)) fetchReport(runId)
      if (r.kind === 'nn') loadRunConfig(r)
    }
  }

  function pickLayer(n: number) {
    setInspect(n)
    if (run && ACTIVE.has(run.status)) api.control(run.id, 'set', { inspect: n }).catch(() => {})
  }

  async function start() {
    if (!dsId) return
    setError(null)
    try {
      const { run, gpu_lease } = await api.startJob('nn', {
        graph, dataset: dsId, train, recipe, gpu_priority: gpuPriority,
        ...(maxRows ? { max_rows: maxRows } : {}), ...(initFrom ? { init_from: initFrom } : {}),
      })
      if (gpu_lease) setNotice('Ollama was asked to free the GPU for this run.')
      await refreshRuns()
      await select(run)
    } catch (e) {
      setError(describeError(e))
    }
  }

  async function startSearch() {
    if (!dsId) return
    setError(null)
    const batches = batchText.split(/[\s,;]+/).map(Number).filter((n) => Number.isInteger(n) && n > 0)
    try {
      const { run } = await api.startJob('nn_search', {
        graph, dataset: dsId, train, recipe, ...search, gpu_priority: gpuPriority,
        space: { ...space, batch_sizes: batches }, ...(maxRows ? { max_rows: maxRows } : {}),
      })
      await refreshRuns()
      await select(run)
    } catch (e) {
      setError(describeError(e))
    }
  }

  function applyTrial(t: TrialRec, r: Run) {
    // same transformation as the server's nn_search.apply()
    const p = t.params
    const g = structuredClone(r.config.graph) as NetGraph
    const walk = (layers: NetGraph['layers']) => {
      for (const l of layers) {
        if (p.width !== undefined && l.type === 'dense') l.units = Math.max(1, Math.round(l.units * Number(p.width)))
        if (p.width !== undefined && l.type === 'conv') l.filters = Math.max(1, Math.round(l.filters * Number(p.width)))
        if (p.dropout !== undefined && l.type === 'dropout') l.p = Math.round(Number(p.dropout) * 1000) / 1000
        if (p.activation !== undefined && 'activation' in l && l.activation !== 'none') (l as { activation: string }).activation = String(p.activation)
        if (l.type === 'residual') walk(l.layers)
      }
    }
    walk(g.layers)
    const t2: Record<string, unknown> = { ...train, ...(r.config.train as Record<string, unknown>) }
    for (const k of ['lr', 'weight_decay', 'optimizer', 'batch_size']) if (p[k] !== undefined) t2[k] = p[k]
    setGraph(g)
    setTrain(t2)
    setScaling((r.config.recipe as { scaling?: string } | undefined)?.scaling ?? 'standard')
    setDsId(String(r.config.dataset))
    setLoadedFrom(null)
    setSide('setup')
    setNotice(`Trial #${t.n} settings are now in the form. Set the epochs and press Train.`)
  }

  // The form always shows the settings of the run you are looking at; Train starts a new run from them.
  function loadRunConfig(r: Run) {
    setGraph(r.config.graph as NetGraph)
    setTrain((t) => ({ ...t, ...(r.config.train as Record<string, unknown>) }))
    const rec = r.config.recipe as { target?: string; scaling?: string } | undefined
    const tgt = rec?.target ?? null
    setScaling(rec?.scaling ?? 'standard')
    if (String(r.config.dataset) !== dsId) wantTarget.current = tgt
    else setTarget(tgt)
    setDsId(String(r.config.dataset))
    setMaxRows((r.config.max_rows as number | undefined) ?? null)
    setInitFrom(null)
    setLoadedFrom(r.id)
  }

  function resetForm() {
    const p = PRESETS.find((x) => x.for === (ds?.kind === 'image' ? 'image' : 'tabular')) ?? PRESETS[0]
    setGraph(structuredClone(p.graph))
    if (trainSchema) setTrain({ ...schemaDefaults(trainSchema), ...p.train })
    setMaxRows(null); setInitFrom(null); setLoadedFrom(null); setScaling('standard')
  }

  const dsName = (r: Run) => datasets.find((d) => d.id === r.config.dataset)?.name ?? String(r.config.dataset ?? '')

  const run = runs.find((r) => r.id === selected) ?? null
  const blocked = avail ? !avail.you_can_train : false
  const rows = runInfer?.ok ? runInfer.layers : (report?.architecture?.layers ?? [])
  const inputShape = runInfer?.ok ? runInfer.input : (report?.architecture?.input ?? [])
  const layerPath = inspect !== null ? rows[inspect - 1]?.path ?? null : null
  const compareRuns = runs.filter((r) => compare.has(r.id))
  const isImageRun = !!live.probe || run?.config.dataset !== undefined && datasets.find((d) => d.id === run?.config.dataset)?.kind === 'image'
  const currentLr = [...(cols.current.lr ?? [])].reverse().find((v) => v !== null) ?? null
  const lossSeries = series.filter((x) => x.key.endsWith('loss'))
  const scoreSeries = series.filter((x) => !x.key.endsWith('loss'))
  const vramShort = infer?.ok && infer.free_vram_mib !== null && infer.vram_mib > infer.free_vram_mib - 256
  const canTrain = !blocked && !!dsId && !!infer?.ok
  const view = runView ?? (run && !ACTIVE.has(run.status) ? 'results' : 'progress')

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
              {loadedFrom && (
                <p className="synced">Settings from run <code>{loadedFrom.slice(0, 6)}</code>
                  <button className="link inline" onClick={resetForm}>Start fresh</button></p>
              )}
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
                      <option value="">Choose a column</option>
                      {ds.profile.columns?.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
                    </select>
                  </label>
                )}
                {ds?.kind === 'tabular' && (
                  <label>Scaling
                    <select value={scaling} onChange={(e) => setScaling(e.target.value)}
                      title={`${SCALING_HELP[scaling]} For columns that are already 0 or 1, leaving them as they are often works better.`}>
                      <ScalingOptions />
                    </select>
                  </label>
                )}
              </section>

              <section>
                <h3>Layers</h3>
                <div className="presets">
                  {PRESETS.filter((p) => !ds || p.for === 'any' || p.for === ds.kind).map((p) => (
                    <button key={p.key} className="chip" title="Replace the layers with this template"
                      onClick={() => { setGraph(structuredClone(p.graph)); setTrain((t) => ({ ...t, ...p.train })); setLoadedFrom(null) }}>{p.name}</button>
                  ))}
                </div>
                <LayerEditor graph={graph} onChange={setGraph} infer={infer} />
              </section>

              <section>
                <h3>Training</h3>
                {trainSchema && <SchemaForm props={trainSchema} values={train} onChange={setTrain} only={BASIC_TRAIN} />}
                <details className="more">
                  <summary>More settings</summary>
                  {trainSchema && <SchemaForm props={trainSchema} values={train} onChange={setTrain} omit={BASIC_TRAIN} />}
                  <div className="grid2">
                    <label>Max rows
                      <input type="number" min={100} max={200000} step={1000} value={maxRows ?? ''} placeholder="all"
                        onChange={(e) => setMaxRows(e.target.value ? Number(e.target.value) : null)} />
                    </label>
                    <label>Start from the weights of
                      <select value={initFrom ?? ''} onChange={(e) => setInitFrom(e.target.value || null)}>
                        <option value="">nothing (random start)</option>
                        {runs.filter((r) => r.kind === 'nn' && (r.status === 'done' || r.status === 'stopped')).map((r) => (
                          <option key={r.id} value={r.id}>{r.id.slice(0, 6)} · {headline(r)}</option>
                        ))}
                      </select>
                    </label>
                  </div>
                  {user.role === 'admin' && infer?.ok && infer.lease_available && (
                    <label className="check"><input type="checkbox" checked={gpuPriority} onChange={(e) => setGpuPriority(e.target.checked)} />
                      Ask Ollama to free the GPU even if there is room</label>
                  )}
                </details>
              </section>

              <details className="search-box">
                <summary>Search for good settings instead</summary>
                <p className="muted small">Trains this network several times with different values and keeps the one with the
                  lowest validation loss. Anything you leave unticked stays as set above.</p>
                <div className="grid2">
                  <label>Trials<input type="number" min={2} max={200} value={search.n_trials} onChange={(e) => setSearch({ ...search, n_trials: Number(e.target.value) })} /></label>
                  <label>Epochs per trial<input type="number" min={1} max={100} value={search.trial_epochs} onChange={(e) => setSearch({ ...search, trial_epochs: Number(e.target.value) })} /></label>
                </div>
                <label className="check"><input type="checkbox" checked={space.lr} onChange={(e) => setSpace({ ...space, lr: e.target.checked })} />learning rate from
                  <input type="number" step="any" style={{ width: 80 }} value={space.lr_min} onChange={(e) => setSpace({ ...space, lr_min: Number(e.target.value) })} /> to
                  <input type="number" step="any" style={{ width: 80 }} value={space.lr_max} onChange={(e) => setSpace({ ...space, lr_max: Number(e.target.value) })} /></label>
                <label className="check"><input type="checkbox" checked={space.weight_decay} onChange={(e) => setSpace({ ...space, weight_decay: e.target.checked })} />weight decay (1e-6 to 1e-2)</label>
                <label className="check"><input type="checkbox" checked={space.dropout} onChange={(e) => setSpace({ ...space, dropout: e.target.checked })} />dropout for every Dropout layer (0 to 0.6)</label>
                <label className="check"><input type="checkbox" checked={space.width} onChange={(e) => setSpace({ ...space, width: e.target.checked })} />network width (×0.5, ×1, ×1.5, ×2)</label>
                <div className="multi"><span className="muted small">Optimizers:</span>
                  {OPTIMIZERS.map((o) => <label key={o} className="check"><input type="checkbox" checked={space.optimizers.includes(o)}
                    onChange={(e) => setSpace({ ...space, optimizers: e.target.checked ? [...space.optimizers, o] : space.optimizers.filter((x) => x !== o) })} />{o}</label>)}
                </div>
                <div className="multi"><span className="muted small">Activations:</span>
                  {ACTIVATIONS.map((o) => <label key={o} className="check"><input type="checkbox" checked={space.activations.includes(o)}
                    onChange={(e) => setSpace({ ...space, activations: e.target.checked ? [...space.activations, o] : space.activations.filter((x) => x !== o) })} />{o}</label>)}
                </div>
                <label>Batch sizes to try (comma separated, empty = keep)<input value={batchText} placeholder="32, 64, 128" onChange={(e) => setBatchText(e.target.value)} /></label>
                <label className="check"><input type="checkbox" checked={search.pruning} onChange={(e) => setSearch({ ...search, pruning: e.target.checked })} />stop trials that are doing worse than the median</label>
                <button className="ghost" onClick={startSearch} disabled={!canTrain}>Run search</button>
              </details>
            </div>
          )}

          {side === 'runs' && (
            <div className="side-body runs">
              {runs.length === 0 && <p className="muted small">No networks trained yet.</p>}
              <ul>
                {runs.map((r) => (
                  <li key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => select(r.id)}>
                    <input type="checkbox" title="Add to comparison" aria-label={`Compare run ${r.id.slice(0, 6)}`} disabled={r.kind !== 'nn'} checked={compare.has(r.id)} onClick={(e) => e.stopPropagation()}
                      onChange={(e) => setCompare((s) => { const n = new Set(s); if (e.target.checked) n.add(r.id); else n.delete(r.id); return n })} />
                    <span className={`dot ${r.status}`} aria-hidden />
                    <span className="grow" {...asButton} aria-current={(r.id === selected) || undefined}>{r.kind === 'nn_search' ? `Search · ${String(r.config.n_trials)} trials` : `${dsName(r)} · ${(r.config.graph as NetGraph | undefined)?.layers.length ?? '?'} layers`}</span>
                    {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                    <span className="muted small right">{headline(r)}</span>
                  </li>
                ))}
              </ul>
              {compare.size >= 2 ? <button className="small" onClick={() => setTab('compare')}>Compare {compare.size} runs</button>
                : runs.length > 1 && <p className="muted small">Tick two or more runs to compare their curves.</p>}
            </div>
          )}

          <div className="side-foot">
            {infer?.ok && (
              <p className="muted small">{fmtParams(infer.params)} parameters · about {infer.vram_mib} MiB of GPU memory</p>
            )}
            {vramShort && <p className="warn small">{infer!.lease_available
              ? 'Not enough free GPU memory. Ollama will be asked to free the GPU when you train.'
              : 'Not enough free GPU memory right now.'}</p>}
            {error && <p className="error small">{error}</p>}
            <button className="primary wide" onClick={start} disabled={!canTrain} title={blocked ? avail?.message ?? '' : ''}>
              {initFrom ? `Keep training ${initFrom.slice(0, 6)}` : 'Train'}</button>
          </div>
        </aside>

        <section className="bench-main">
          {tab === 'compare' && (
            <div className="card">
              <div className="toolbar"><h2>Comparison</h2><div className="spacer" />
                {run && <button className="small ghost" onClick={() => setTab('run')}>Back to run {run.id.slice(0, 6)}</button>}</div>
              <CompareView runs={compareRuns} label={(r) => r.id.slice(0, 6)} />
            </div>
          )}
          {tab === 'run' && !run && (
            <div className="empty-state">
              <h2>Train a neural network</h2>
              {datasets.length === 0
                ? <p>You need a dataset first. Iris and MNIST are one click away on the <button className="link inline" onClick={() => go('data')}>Data</button> page.</p>
                : <p>Pick a dataset and a template on the left, then press Train. The loss curve, the layers and the
                  predictions show up here while it learns.</p>}
              {runs.length > 0 && <p className="muted">Or open one of your {runs.length} earlier runs from the Runs tab.</p>}
            </div>
          )}
          {tab === 'run' && run && (
            <>
              <div className="run-head">
                <div>
                  <h2>{run.kind === 'nn_search' ? 'Search' : 'Network'} <code>{run.id.slice(0, 6)}</code>
                    <span className={`pill ${run.status}`}>{run.status}</span></h2>
                  <p className="muted small">{dsName(run)} · {run.device}{headline(run) !== run.status ? ` · ${headline(run)}` : ''}</p>
                </div>
                <div className="spacer" />
                {ACTIVE.has(run.status) && (
                  <>
                    {run.kind === 'nn' && <label className="inline small" title="Change the learning rate without restarting. Press Enter to apply.">Learning rate
                      <input type="number" step="any" min={0} style={{ width: 90 }} value={liveLr ?? currentLr ?? ''}
                        onChange={(e) => setLiveLr(Number(e.target.value))}
                        onKeyDown={(e) => { if (e.key === 'Enter' && liveLr) api.control(run.id, 'set', { lr: liveLr }).catch((x) => setError(describeError(x))) }} />
                    </label>}
                    {run.status === 'paused'
                      ? <button className="small" onClick={() => api.control(run.id, 'resume').catch((e) => setError(describeError(e)))}>Resume</button>
                      : <button className="small ghost" onClick={() => api.control(run.id, 'pause').catch((e) => setError(describeError(e)))}>Pause</button>}
                    <button className="small danger" onClick={() => api.control(run.id, 'stop').catch((e) => setError(describeError(e)))}>Stop</button>
                  </>
                )}
                {!ACTIVE.has(run.status) && (
                  <>
                    {run.kind === 'nn' && (run.status === 'done' || run.status === 'stopped') && (
                      <>
                        <button className="small ghost" onClick={() => { setInitFrom(run.id); setSide('setup') }} title="Same network, starting from these weights">Keep training</button>
                      </>
                    )}
                    <RunActions run={run} weights={run.kind === 'nn'} onDeleted={() => { setSelected(null); setLoadedFrom(null); refreshRuns() }} />
                  </>
                )}
              </div>
              {notice && <div className="notice-line" role="status">{notice}</div>}
              {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? error ?? 'failed')}</div>}

              {run.kind === 'nn_search' && (live.trials || report?.trials) && (
                <div className="card">
                  <SearchView msg={live.trials ?? { trials: report!.trials, best: report!.best?.n ?? null, metric: report!.metric,
                    n_trials: Number(run.config.n_trials), epochs: Number(run.config.trial_epochs), importances: report!.importances }}
                    onApply={(t) => applyTrial(t, run)} />
                </div>
              )}

              {run.kind === 'nn' && (
                <>
                  <div className="view-tabs" role="tablist">
                    {([['progress', 'Progress'], ['inside', 'Inside the network'], ['results', 'Results']] as const).map(([k, label]) => (
                      <button key={k} role="tab" aria-selected={view === k} className={view === k ? 'on' : ''} onClick={() => setRunView(k)}>{label}</button>
                    ))}
                  </div>

                  {view === 'progress' && (
                    <>
                      {series.length > 0 ? (
                        <div className="charts2">
                          <div className="card"><LiveChart title="Loss" series={lossSeries} data={cols.current} version={version} /></div>
                          {scoreSeries.length > 0 && <div className="card"><LiveChart title={scoreSeries.some((x) => x.key.endsWith('r2')) ? 'R²' : 'Accuracy'} series={scoreSeries} data={cols.current} version={version} /></div>}
                        </div>
                      ) : <div className="card muted small">{ACTIVE.has(run.status) ? 'Waiting for the first epoch…' : 'No metrics were recorded for this run.'}</div>}
                      {logs.length > 0 && ACTIVE.has(run.status) && <p className="muted small log-line">{logs[logs.length - 1]}</p>}
                      {isImageRun && live.probe && <div className="card"><h3 className="card-title">Predictions on validation images</h3>
                        <p className="card-sub">A green frame is a correct answer and a red one a mistake. The number is how sure the network is.</p><SamplesView probe={live.probe} samples={live.samples} /></div>}
                      {live.points && <div className="card"><h3 className="card-title">Predictions on the plane</h3><ClassicView {...NO_CLASSIC} points={live.points} boundary={live.boundary} /></div>}
                    </>
                  )}

                  {view === 'inside' && (
                    <>
                      {live.graph ? (
                        <div className="card">
                          <h3 className="card-title">The network, neuron by neuron</h3>
                          <NeuronGraph g={live.graph} task={String(report?.task ?? live.points?.task ?? 'classification')}
                            selected={inspect !== null ? String(inspect) : null} onSelect={(p) => pickLayer(Number(p))} />
                        </div>
                      ) : rows.length > 0 && (
                        <div className="card">
                          <h3 className="card-title">Layers</h3>
                          <p className="card-sub">Click a layer to inspect it. A red band marks dead neurons and a yellow one saturated
                            neurons. This network is too wide to draw neuron by neuron.</p>
                          <ArchView rows={rows} input={inputShape} stats={live.layers} selected={inspect} onSelect={pickLayer} />
                        </div>
                      )}
                      <div className="charts2">
                        <div className="card"><h3 className="card-title">{layerPath ? `Layer ${layerPath}` : 'Layer statistics'}</h3><LayerDetail stats={live.layers} path={layerPath} /></div>
                        <div className="card"><h3 className="card-title">Gradient flow</h3><GradientFlow stats={live.layers} /></div>
                      </div>
                      {(live.inspect || inspect !== null) && (
                        <div className="card"><h3 className="card-title">What the layer outputs</h3>
                          {ACTIVE.has(run.status) ? <InspectView msg={live.inspect} probe={live.probe} />
                            : <p className="card-sub">Layer outputs can only be inspected while the network is training.</p>}
                        </div>
                      )}
                      {isImageRun && live.filters && <div className="card"><h3>First convolution filters</h3><FiltersView msg={live.filters} /></div>}
                    </>
                  )}

                  {view === 'results' && (
                    report ? (
                      <>
                        <div className="card"><h3 className="card-title">Evaluation <span className="muted">with the best weights</span></h3><EvalReport report={report as any} /></div>
                        {report.mistakes && <Mistakes m={report.mistakes} classes={live.probe?.classes ?? null} />}
                      </>
                    ) : <div className="card muted small">{ACTIVE.has(run.status) ? 'Results appear when training finishes.' : 'This run has no evaluation.'}</div>
                  )}
                </>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  )
}

const NO_CLASSIC = { points: null, boundary: null, clusters: null, overlay: null, embedding: null }

function seriesFor(keys: string[]): Series[] {
  return keys.filter((k) => k !== 'step' && !HIDDEN.has(k)).map((k, i) => ({
    key: k, label: k.replace(/^train_/, 'training ').replace(/^val_/, 'validation ').replace(/_/g, ' ').replace(/\bacc\b/, 'accuracy'),
    color: LOSS_COLORS[k] ?? ['c4', 'c6', 'c5'][i % 3],
  }))
}

function headline(r: Run): string {
  const s = r.summary as Record<string, number> | null
  if (!s || !['done', 'stopped'].includes(r.status)) return r.status
  if (s.accuracy !== undefined) return `acc ${(100 * s.accuracy).toFixed(1)}%`
  if (s.r2 !== undefined) return `R² ${s.r2.toFixed(3)}`
  return r.status
}

export function describeError(e: unknown): string {
  if (e instanceof ApiError) {
    if (Array.isArray(e.detail)) return e.detail.map((d: { loc?: string[]; msg?: string }) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join('; ')
    if (e.detail && typeof e.detail === 'object' && 'message' in (e.detail as object)) return String((e.detail as { message: string }).message)
    return e.message
  }
  return String(e)
}
