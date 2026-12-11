import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api, ApiError, LiveSocket, type Availability, type DatasetDetail, type DatasetRow, type InferResult, type JsonSchemaProp,
  type NetGraph, type Run, type ServerMsg, type User,
} from '../api'
import { useOpenRun } from '../nav'
import { ClassicView, type BoundaryMsg, type PointsMsg } from '../components/ClassicView'
import { CompareView } from '../components/CompareView'
import { EvalReport } from '../components/EvalReport'
import { LayerEditor, PRESETS, fmtParams } from '../components/LayerEditor'
import { LiveChart, type Series } from '../components/LiveChart'
import {
  ArchView, FiltersView, GradientFlow, InspectView, LayerDetail, Mistakes, SamplesView,
  type FiltersMsg, type InspectMsg, type LayersMsg, type ProbeMsg, type SamplesMsg,
} from '../components/NetViews'
import { RunActions } from '../components/RunActions'
import { SchemaForm, schemaDefaults } from '../components/SchemaForm'
import { SearchView, type TrialRec, type TrialsMsg } from '../components/SearchView'
import { col } from '../theme'

const CHANNELS = ['points', 'boundary', 'layers', 'inspect', 'filters', 'probe', 'samples', 'trials']
const OPTIMIZERS = ['sgd', 'momentum', 'adam', 'adamw', 'rmsprop']
const ACTIVATIONS = ['relu', 'leaky_relu', 'gelu', 'silu', 'tanh', 'elu']
const ACTIVE = new Set(['queued', 'running', 'paused', 'waiting-gpu'])
const LOSS_COLORS: Record<string, string> = { train_loss: 'c8', val_loss: 'c2', train_acc: 'c1', val_acc: 'c3', val_r2: 'c3', lr: 'c7' }
const HIDDEN = new Set(['epoch', 'elapsed', 'lr'])

type Cols = { step: number[]; [k: string]: (number | null)[] }
interface Live {
  points: PointsMsg | null; boundary: BoundaryMsg | null; layers: LayersMsg | null; inspect: InspectMsg | null
  filters: FiltersMsg | null; probe: ProbeMsg | null; samples: SamplesMsg | null; trials: TrialsMsg | null
}
const NO_LIVE: Live = { points: null, boundary: null, layers: null, inspect: null, filters: null, probe: null, samples: null, trials: null }
const DEFAULT_SPACE = { lr: true, lr_min: 1e-4, lr_max: 3e-2, weight_decay: false, dropout: false, width: false,
  optimizers: [] as string[], batch_sizes: [] as number[], activations: [] as string[] }

export function Nets({ user }: { user: User }) {
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [dsId, setDsId] = useState('')
  const [ds, setDs] = useState<DatasetDetail | null>(null)
  const [target, setTarget] = useState<string | null>(null)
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
      setTarget(d.meta.target ?? null)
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

  const recipe = useMemo(() => ds?.kind === 'tabular' ? { target } : {}, [ds, target])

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
    setRunInfer(null); setInspect(null); setLiveLr(null); setTab('run')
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
      if (gpu_lease) setNotice('Se pidió a Ollama que libere la GPU para este entrenamiento.')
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
    setDsId(String(r.config.dataset))
    setNotice(`Configuración de la prueba #${t.n} copiada al editor: ajusta las épocas y entrena.`)
  }

  function loadRunConfig(r: Run) {
    setGraph(r.config.graph as NetGraph)
    setTrain({ ...train, ...(r.config.train as Record<string, unknown>) })
    setDsId(String(r.config.dataset))
  }

  const run = runs.find((r) => r.id === selected) ?? null
  const blocked = avail ? !avail.you_can_train : false
  const rows = runInfer?.ok ? runInfer.layers : (report?.architecture?.layers ?? [])
  const inputShape = runInfer?.ok ? runInfer.input : (report?.architecture?.input ?? [])
  const layerPath = inspect !== null ? rows[inspect - 1]?.path ?? null : null
  const compareRuns = runs.filter((r) => compare.has(r.id))
  const isImageRun = !!live.probe || run?.config.dataset !== undefined && datasets.find((d) => d.id === run?.config.dataset)?.kind === 'image'
  const currentLr = [...(cols.current.lr ?? [])].reverse().find((v) => v !== null) ?? null

  return (
    <div className="lab">
      {blocked && <div className="banner warn">⚠ {avail?.message ?? 'El laboratorio no está disponible en este momento'}</div>}
      <main>
        <aside className="nets-aside">
          <section className="card">
            <h2>Red neuronal</h2>
            <label>Dataset
              <select value={dsId} onChange={(e) => setDsId(e.target.value)} onFocus={loadDatasets}>
                {datasets.length === 0 && <option value="">Carga uno en la pestaña Datasets</option>}
                {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} · {d.kind === 'image' ? 'imágenes' : 'tabla'} ({d.rows})</option>)}
              </select>
            </label>
            {ds?.kind === 'tabular' && (
              <label>Objetivo (lo que se predice)
                <select value={target ?? ''} onChange={(e) => setTarget(e.target.value || null)}>
                  <option value="">— elige una columna —</option>
                  {ds.profile.columns?.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
                </select>
              </label>
            )}
            <div className="presets">
              <span className="muted small">Plantillas:</span>
              {PRESETS.filter((p) => !ds || p.for === 'any' || p.for === ds.kind).map((p) => (
                <button key={p.key} className="chip" onClick={() => { setGraph(structuredClone(p.graph)); setTrain((t) => ({ ...t, ...p.train })) }}>{p.name}</button>
              ))}
            </div>
            <LayerEditor graph={graph} onChange={setGraph} infer={infer} />
            {infer?.ok && (
              <p className="muted small">
                {fmtParams(infer.params)} parámetros · {infer.task === 'classification' ? 'clasificación' : 'regresión'} ·
                VRAM estimada ~{infer.vram_mib} MiB{infer.free_vram_mib !== null ? ` (libres ${infer.free_vram_mib} de ${infer.total_vram_mib})` : ''}
              </p>
            )}
            {infer?.ok && infer.free_vram_mib !== null && infer.vram_mib > infer.free_vram_mib - 256 && (
              <p className="warn small">{infer.lease_available
                ? 'No hay VRAM libre suficiente: al entrenar se pedirá a Ollama que libere la GPU.'
                : 'No hay VRAM libre suficiente ahora mismo.'}</p>
            )}
          </section>

          <section className="card">
            <h2>Entrenamiento</h2>
            {trainSchema && <SchemaForm props={trainSchema} values={train} onChange={setTrain} />}
            <details className="more">
              <summary>Más opciones</summary>
              <label>Máx. filas (vacío = todas)
                <input type="number" min={100} max={200000} step={1000} value={maxRows ?? ''}
                  onChange={(e) => setMaxRows(e.target.value ? Number(e.target.value) : null)} />
              </label>
              <label>Continuar desde los pesos de
                <select value={initFrom ?? ''} onChange={(e) => setInitFrom(e.target.value || null)}>
                  <option value="">— desde cero —</option>
                  {runs.filter((r) => r.kind === 'nn' && (r.status === 'done' || r.status === 'stopped')).map((r) => (
                    <option key={r.id} value={r.id}>{r.id.slice(0, 6)} · {headline(r)}</option>
                  ))}
                </select>
              </label>
              {user.role === 'admin' && infer?.ok && infer.lease_available && (
                <label className="check"><input type="checkbox" checked={gpuPriority} onChange={(e) => setGpuPriority(e.target.checked)} />
                  Liberar la GPU de Ollama aunque haya VRAM libre</label>
              )}
            </details>
            {error && <p className="error">{error}</p>}
            <button onClick={start} disabled={blocked || !dsId || !infer?.ok} title={blocked ? avail?.message ?? '' : ''}>▶ Entrenar</button>
          </section>

          <section className="card">
            <details>
              <summary><strong>Búsqueda de hiperparámetros</strong> <span className="muted small">(Optuna)</span></summary>
              <p className="muted small">Entrena varias veces esta red con valores distintos y se queda con la de menor pérdida de
                validación. Lo que no marques se queda como en “Entrenamiento”.</p>
              <div className="grid2">
                <label>Pruebas<input type="number" min={2} max={200} value={search.n_trials} onChange={(e) => setSearch({ ...search, n_trials: Number(e.target.value) })} /></label>
                <label>Épocas por prueba<input type="number" min={1} max={100} value={search.trial_epochs} onChange={(e) => setSearch({ ...search, trial_epochs: Number(e.target.value) })} /></label>
              </div>
              <label className="check"><input type="checkbox" checked={space.lr} onChange={(e) => setSpace({ ...space, lr: e.target.checked })} />learning rate entre
                <input type="number" step="any" style={{ width: 80 }} value={space.lr_min} onChange={(e) => setSpace({ ...space, lr_min: Number(e.target.value) })} /> y
                <input type="number" step="any" style={{ width: 80 }} value={space.lr_max} onChange={(e) => setSpace({ ...space, lr_max: Number(e.target.value) })} /></label>
              <label className="check"><input type="checkbox" checked={space.weight_decay} onChange={(e) => setSpace({ ...space, weight_decay: e.target.checked })} />weight decay (1e-6 a 1e-2)</label>
              <label className="check"><input type="checkbox" checked={space.dropout} onChange={(e) => setSpace({ ...space, dropout: e.target.checked })} />dropout de todas las capas Dropout (0 a 0.6)</label>
              <label className="check"><input type="checkbox" checked={space.width} onChange={(e) => setSpace({ ...space, width: e.target.checked })} />ancho de la red (×0.5, ×1, ×1.5, ×2)</label>
              <div className="multi"><span className="muted small">Optimizadores:</span>
                {OPTIMIZERS.map((o) => <label key={o} className="check"><input type="checkbox" checked={space.optimizers.includes(o)}
                  onChange={(e) => setSpace({ ...space, optimizers: e.target.checked ? [...space.optimizers, o] : space.optimizers.filter((x) => x !== o) })} />{o}</label>)}
              </div>
              <div className="multi"><span className="muted small">Activaciones:</span>
                {ACTIVATIONS.map((o) => <label key={o} className="check"><input type="checkbox" checked={space.activations.includes(o)}
                  onChange={(e) => setSpace({ ...space, activations: e.target.checked ? [...space.activations, o] : space.activations.filter((x) => x !== o) })} />{o}</label>)}
              </div>
              <label>Tamaños de lote (separados por coma, vacío = fijo)<input value={batchText} placeholder="32, 64, 128" onChange={(e) => setBatchText(e.target.value)} /></label>
              <label className="check"><input type="checkbox" checked={search.pruning} onChange={(e) => setSearch({ ...search, pruning: e.target.checked })} />cortar pruebas que van peor que la mediana</label>
              <button onClick={startSearch} disabled={blocked || !dsId || !infer?.ok}>🔍 Buscar</button>
            </details>
          </section>

          <section className="card runs">
            <h2>Runs</h2>
            {runs.length === 0 && <p className="muted small">Aún no hay redes entrenadas.</p>}
            <ul>
              {runs.map((r) => (
                <li key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => select(r.id)}>
                  <input type="checkbox" title="Comparar" disabled={r.kind !== 'nn'} checked={compare.has(r.id)} onClick={(e) => e.stopPropagation()}
                    onChange={(e) => setCompare((s) => { const n = new Set(s); if (e.target.checked) n.add(r.id); else n.delete(r.id); return n })} />
                  <span className={`dot ${r.status}`} />
                  <code>{r.id.slice(0, 6)}</code>
                  <span>{r.kind === 'nn_search' ? `búsqueda · ${String(r.config.n_trials)} pruebas` : `${(r.config.graph as NetGraph | undefined)?.layers.length ?? '?'} capas`}</span>
                  {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                  <span className="muted small right">{headline(r)}</span>
                </li>
              ))}
            </ul>
            {compare.size >= 2 && <button className="small" onClick={() => setTab('compare')}>Comparar {compare.size} runs</button>}
          </section>
        </aside>

        <section className="live">
          {tab === 'compare' && (
            <div className="card">
              <div className="toolbar"><h2>Comparación</h2><div className="spacer" />
                {run && <button className="small ghost" onClick={() => setTab('run')}>← volver al run</button>}</div>
              <CompareView runs={compareRuns} label={(r) => r.id.slice(0, 6)} />
            </div>
          )}
          {tab === 'run' && !run && <div className="empty muted">Arma la red con capas o una plantilla, o elige un run para verlo.</div>}
          {tab === 'run' && run && (
            <>
              <div className="card toolbar">
                <strong>{run.kind === 'nn_search' ? 'Búsqueda' : 'Red'} {run.id.slice(0, 6)}</strong>
                <span className={`pill ${run.status}`}>{run.status}</span>
                <span className="muted small">{datasets.find((d) => d.id === run.config.dataset)?.name ?? String(run.config.dataset)} · {run.device}</span>
                <div className="spacer" />
                {ACTIVE.has(run.status) && (
                  <>
                    {run.kind === 'nn' && <label className="inline small" title="Cambia el learning rate sin reiniciar">lr
                      <input type="number" step="any" min={0} style={{ width: 90 }} value={liveLr ?? currentLr ?? ''}
                        onChange={(e) => setLiveLr(Number(e.target.value))}
                        onKeyDown={(e) => { if (e.key === 'Enter' && liveLr) api.control(run.id, 'set', { lr: liveLr }).catch((x) => setError(describeError(x))) }} />
                    </label>}
                    {run.status === 'paused'
                      ? <button className="small" onClick={() => api.control(run.id, 'resume').catch((e) => setError(describeError(e)))}>▶ Reanudar</button>
                      : <button className="small" onClick={() => api.control(run.id, 'pause').catch((e) => setError(describeError(e)))}>⏸ Pausar</button>}
                    <button className="small danger" onClick={() => api.control(run.id, 'stop').catch((e) => setError(describeError(e)))}>■ Detener</button>
                  </>
                )}
                {!ACTIVE.has(run.status) && (
                  <>
                    {run.kind === 'nn' && <button className="small ghost" onClick={() => loadRunConfig(run)} title="Copia la arquitectura y el entrenamiento al editor">Editar copia</button>}
                    {run.kind === 'nn' && (run.status === 'done' || run.status === 'stopped') && (
                      <>
                        <button className="small ghost" onClick={() => { loadRunConfig(run); setInitFrom(run.id) }} title="Misma red, partiendo de estos pesos">Seguir entrenando</button>
                        <a className="button small ghost" href={api.checkpointUrl(run.id)} download>⬇ Pesos</a>
                      </>
                    )}
                    <RunActions run={run} onDeleted={() => { setSelected(null); refreshRuns() }} />
                  </>
                )}
              </div>
              {notice && <div className="card warn small">{notice}</div>}
              {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? error ?? 'falló')}</div>}
              {logs.length > 0 && ACTIVE.has(run.status) && <div className="card small muted">{logs[logs.length - 1]}</div>}
              {run.kind === 'nn_search' && (live.trials || report?.trials) && (
                <div className="card"><h2>Búsqueda de hiperparámetros</h2>
                  <SearchView msg={live.trials ?? { trials: report!.trials, best: report!.best?.n ?? null, metric: report!.metric,
                    n_trials: Number(run.config.n_trials), epochs: Number(run.config.trial_epochs), importances: report!.importances }}
                    onApply={(t) => applyTrial(t, run)} />
                </div>
              )}
              {run.kind === 'nn' && series.length > 0 && (
                <div className="card"><LiveChart title="Pérdida (izq.) y exactitud / R² (der.) por paso" series={series} data={cols.current} version={version} /></div>
              )}
              {run.kind === 'nn' && rows.length > 0 && (
                <div className="card">
                  <h3>Arquitectura <span className="muted small">— clic en una capa para ver sus activaciones y estadísticas. Rojo: neuronas muertas · amarillo: saturadas</span></h3>
                  <ArchView rows={rows} input={inputShape} stats={live.layers} selected={inspect} onSelect={pickLayer} />
                </div>
              )}
              {run.kind === 'nn' && <div className="row">
                <div className="card grow"><h3>Capa {layerPath ?? ''}</h3><LayerDetail stats={live.layers} path={layerPath} /></div>
                <div className="card grow"><h3>Flujo del gradiente</h3><GradientFlow stats={live.layers} /></div>
              </div>}
              {(live.inspect || inspect !== null) && (
                <div className="card"><h3>Qué ve la capa</h3>
                  {ACTIVE.has(run.status) ? <InspectView msg={live.inspect} probe={live.probe} />
                    : <p className="muted small">La inspección de activaciones funciona mientras la red entrena.</p>}
                </div>
              )}
              {run.kind === 'nn' && isImageRun && (
                <div className="row">
                  {live.filters && <div className="card grow"><h3>Filtros de la primera convolución</h3><FiltersView msg={live.filters} /></div>}
                  {live.probe && <div className="card grow"><h3>Predicciones en vivo (validación)</h3><SamplesView probe={live.probe} samples={live.samples} /></div>}
                </div>
              )}
              {live.points && <div className="card"><h3>Predicciones en el plano</h3><ClassicView {...NO_CLASSIC} points={live.points} boundary={live.boundary} /></div>}
              {report && run.kind === 'nn' && (
                <div className="card"><h2>Evaluación (mejores pesos)</h2>
                  <EvalReport report={report as any} />
                </div>
              )}
              {report?.mistakes && <Mistakes m={report.mistakes} classes={live.probe?.classes ?? null} />}
            </>
          )}
        </section>
      </main>
    </div>
  )
}

const NO_CLASSIC = { points: null, boundary: null, clusters: null, overlay: null, embedding: null }

function seriesFor(keys: string[]): Series[] {
  return keys.filter((k) => k !== 'step' && !HIDDEN.has(k)).map((k, i) => ({
    key: k, label: k.replace(/_/g, ' '), color: LOSS_COLORS[k] ?? [col('c4'), col('c6'), col('c5')][i % 3],
    scale: /(acc|r2|f1)$/.test(k) ? 'y2' : undefined,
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
