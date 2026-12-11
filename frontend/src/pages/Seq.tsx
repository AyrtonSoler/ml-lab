import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api, LiveSocket, type Availability, type DatasetDetail, type DatasetRow, type JsonSchemaProp, type Run, type SeqInfer,
  type ServerMsg, type User,
} from '../api'
import { useOpenRun } from '../nav'
import { CompareView } from '../components/CompareView'
import { EvalReport } from '../components/EvalReport'
import { fmtParams } from '../components/LayerEditor'
import { LiveChart, type Series } from '../components/LiveChart'
import { RunActions } from '../components/RunActions'
import { SchemaForm, schemaDefaults } from '../components/SchemaForm'
import {
  AttentionView, EmbeddingView, ForecastView, GeneratePanel, HiddenView,
  type AttentionMsg, type EmbeddingMsg, type ForecastMsg, type GenerateMsg, type HiddenMsg,
} from '../components/SeqViews'
import { describeError } from './Nets'
import { col } from '../theme'

const CHANNELS = ['hidden', 'attention', 'forecast', 'generate', 'embedding']
const ACTIVE = new Set(['queued', 'running', 'paused', 'waiting-gpu'])
const COLORS: Record<string, string> = {
  train_loss: 'c8', val_loss: 'c2', train_bpc: 'c8', val_bpc: 'c2', val_acc: 'c3', val_rmse: 'c3',
}
const HIDDEN = new Set(['epoch', 'elapsed', 'lr', 'grad_norm'])
type Mode = 'text' | 'forecast' | 'rows'
const MODE_OF: Record<string, Mode> = { text: 'text', tabular: 'forecast', image: 'rows' }

interface Preset { key: string; name: string; mode: Mode; window?: number; model: Record<string, unknown>; train: Record<string, unknown> }
const PRESETS: Preset[] = [
  { key: 'lstm-text', name: 'LSTM de caracteres', mode: 'text', window: 96,
    model: { arch: 'lstm', hidden: 256, layers: 2, embed: 64, dropout: 0.1 }, train: { lr: 0.003, batch_size: 64, epochs: 10, steps_per_epoch: 300 } },
  { key: 'gru-text', name: 'GRU chica', mode: 'text', window: 64,
    model: { arch: 'gru', hidden: 128, layers: 1, embed: 32, dropout: 0 }, train: { lr: 0.005, batch_size: 64, epochs: 6, steps_per_epoch: 200 } },
  { key: 'gpt', name: 'Mini-GPT', mode: 'text', window: 128,
    model: { arch: 'transformer', hidden: 192, layers: 4, heads: 6, dropout: 0.1 }, train: { lr: 0.001, batch_size: 64, epochs: 10, steps_per_epoch: 400, optimizer: 'adamw', weight_decay: 0.1 } },
  { key: 'rnn-series', name: 'RNN simple', mode: 'forecast', window: 32,
    model: { arch: 'rnn', hidden: 32, layers: 1, dropout: 0 }, train: { lr: 0.005, batch_size: 64, epochs: 15 } },
  { key: 'gru-series', name: 'GRU', mode: 'forecast', window: 64,
    model: { arch: 'gru', hidden: 64, layers: 1, dropout: 0 }, train: { lr: 0.005, batch_size: 64, epochs: 15 } },
  { key: 'tf-series', name: 'Transformer', mode: 'forecast', window: 64,
    model: { arch: 'transformer', hidden: 64, layers: 2, heads: 4, dropout: 0 }, train: { lr: 0.001, batch_size: 64, epochs: 15 } },
  { key: 'gru-rows', name: 'GRU fila a fila', mode: 'rows',
    model: { arch: 'gru', hidden: 128, layers: 1, dropout: 0.1 }, train: { lr: 0.003, batch_size: 128, epochs: 8 } },
  { key: 'tf-rows', name: 'Transformer de filas', mode: 'rows',
    model: { arch: 'transformer', hidden: 96, layers: 3, heads: 4, dropout: 0.1 }, train: { lr: 0.001, batch_size: 128, epochs: 8 } },
]
const MODE_HELP: Record<Mode, string> = {
  text: 'Modelo de lenguaje por caracteres: aprende a predecir el siguiente carácter y después escribe solo.',
  forecast: 'Pronóstico: con los últimos N valores de la serie predice el siguiente.',
  rows: 'Lee cada imagen fila por fila, como una secuencia, y al final dice qué clase es.',
}

type Cols = { step: number[]; [k: string]: (number | null)[] }
interface Live { hidden: HiddenMsg | null; attention: AttentionMsg | null; forecast: ForecastMsg | null; generate: GenerateMsg | null; embedding: EmbeddingMsg | null }
const NO_LIVE: Live = { hidden: null, attention: null, forecast: null, generate: null, embedding: null }

export function Seq({ user }: { user: User }) {
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [dsId, setDsId] = useState('')
  const [ds, setDs] = useState<DatasetDetail | null>(null)
  const [column, setColumn] = useState<string | null>(null)
  const [window, setWindow] = useState(96)
  const [schema, setSchema] = useState<{ model: Record<string, JsonSchemaProp>; train: Record<string, JsonSchemaProp> } | null>(null)
  const [model, setModel] = useState<Record<string, unknown>>({})
  const [train, setTrain] = useState<Record<string, unknown>>({})
  const [maxRows, setMaxRows] = useState<number | null>(null)
  const [gpuPriority, setGpuPriority] = useState(false)
  const [initFrom, setInitFrom] = useState<string | null>(null)
  const [infer, setInfer] = useState<SeqInfer | null>(null)
  const [inferErr, setInferErr] = useState<string | null>(null)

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
  const [liveLr, setLiveLr] = useState<number | null>(null)
  const cols = useRef<Cols>({ step: [] })
  const [series, setSeries] = useState<Series[]>([])
  const [version, setVersion] = useState(0)

  const socket = useMemo(() => new LiveSocket(), [])
  const selectedRef = useRef<string | null>(null)
  selectedRef.current = selected
  const mode: Mode | null = ds ? MODE_OF[ds.kind] : null

  const refreshRuns = useCallback(() => api.runs().then((r) => setRuns(r.filter((x) => x.kind === 'seq'))).catch(() => {}), [])
  const loadDatasets = useCallback(() => {
    api.datasets().then((l) => {
      // text, any table with a numeric column, or small images (each row is a step)
      setDatasets(l.datasets)
      setDsId((cur) => cur || l.datasets.find((d) => d.kind === 'text')?.id || l.datasets[0]?.id || '')
    }).catch(() => {})
  }, [])

  useEffect(() => {
    api.seqSchema().then((s) => {
      setSchema({ model: s.model.properties, train: s.train.properties })
      setModel({ ...schemaDefaults(s.model.properties), ...PRESETS[0].model })
      setTrain({ ...schemaDefaults(s.train.properties), ...PRESETS[0].train })
    }).catch(() => {})
    api.availability().then(setAvail).catch(() => {})
    refreshRuns()
    loadDatasets()
    socket.connect()
    return () => socket.close()
  }, [socket, refreshRuns, loadDatasets])

  useEffect(() => {
    if (!dsId) { setDs(null); return }
    api.dataset(dsId).then((d) => {
      setDs((prev) => {
        // a different kind of data: start from its first template
        if (!prev || MODE_OF[prev.kind] !== MODE_OF[d.kind]) applyPreset(PRESETS.find((p) => p.mode === MODE_OF[d.kind])!)
        return d
      })
      const numeric = d.profile.columns?.filter((c) => c.kind === 'numeric').map((c) => c.name) ?? []
      setColumn(d.meta.series?.value ?? (numeric.includes(d.meta.target ?? '') ? d.meta.target! : numeric[0] ?? null))
    }).catch(() => setDs(null))
  }, [dsId]) // eslint-disable-line react-hooks/exhaustive-deps

  function applyPreset(p: Preset) {
    setModel((m) => ({ ...m, ...p.model }))
    setTrain((t) => ({ ...t, ...p.train }))
    if (p.window) setWindow(p.window)
  }

  const cfg = useMemo(() => ({
    dataset: dsId, window, model, train, ...(mode === 'forecast' && column ? { column } : {}),
  }), [dsId, window, model, train, mode, column])

  useEffect(() => {
    if (!dsId || !ds || !schema) { setInfer(null); return }
    const t = setTimeout(() => {
      api.seqInfer(cfg).then((r) => { setInfer(r); setInferErr(null) }).catch((e) => { setInfer(null); setInferErr(describeError(e)) })
    }, 250)
    return () => clearTimeout(t)
  }, [cfg, ds, dsId, schema])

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

  useOpenRun(['seq'], (id) => { void select(id) })

  async function select(runId: string) {
    if (selected) socket.unsubscribe(selected)
    cols.current = { step: [] }
    setSeries([]); setVersion((v) => v + 1); setLive(NO_LIVE); setReport(null); setLogs([]); setError(null); setNotice(null)
    setLiveLr(null); setTab('run')
    setSelected(runId)
    selectedRef.current = runId
    socket.subscribe(runId, CHANNELS)
    const r = runs.find((x) => x.id === runId) ?? await api.run(runId).catch(() => null)
    if (r && selectedRef.current === runId) {
      loadHistory(runId)
      if (!ACTIVE.has(r.status)) fetchReport(runId)
    }
  }

  async function start() {
    setError(null)
    try {
      const { run, gpu_lease } = await api.startJob('seq', {
        ...cfg, gpu_priority: gpuPriority, ...(maxRows ? { max_rows: maxRows } : {}), ...(initFrom ? { init_from: initFrom } : {}),
      })
      if (gpu_lease) setNotice('Se pidió a Ollama que libere la GPU para este entrenamiento.')
      await refreshRuns()
      await select(run)
    } catch (e) {
      setError(describeError(e))
    }
  }

  function loadRunConfig(r: Run) {
    setDsId(String(r.config.dataset))
    setWindow(Number(r.config.window))
    setModel({ ...model, ...(r.config.model as Record<string, unknown>) })
    setTrain({ ...train, ...(r.config.train as Record<string, unknown>) })
    if (r.config.column) setColumn(String(r.config.column))
  }

  const run = runs.find((r) => r.id === selected) ?? null
  const blocked = avail ? !avail.you_can_train : false
  const runMode: Mode | null = (run?.summary?.mode as Mode | undefined) ?? (report?.mode as Mode | undefined)
    ?? (live.forecast ? 'forecast' : live.generate || live.embedding ? 'text' : live.hidden?.image || live.attention?.image ? 'rows' : null)
  const arch = String(model.arch ?? 'lstm')
  const modelProps = schema ? Object.fromEntries(Object.entries(schema.model).filter(([k]) =>
    !(k === 'heads' && arch !== 'transformer') && !(k === 'embed' && (arch === 'transformer' || mode !== 'text')))) : null
  const trainProps = schema ? Object.fromEntries(Object.entries(schema.train).filter(([k]) => k !== 'steps_per_epoch' || mode === 'text')) : null
  const numericCols = ds?.profile.columns?.filter((c) => c.kind === 'numeric').map((c) => c.name) ?? []
  const currentLr = [...(cols.current.lr ?? [])].reverse().find((v) => v !== null) ?? null
  const compareRuns = runs.filter((r) => compare.has(r.id))
  const runArch = String((run?.config.model as Record<string, unknown> | undefined)?.arch ?? '')

  return (
    <div className="lab">
      {blocked && <div className="banner warn">⚠ {avail?.message ?? 'El laboratorio no está disponible en este momento'}</div>}
      <main>
        <aside className="nets-aside">
          <section className="card">
            <h2>Modelo de secuencias</h2>
            <label>Datos
              <select value={dsId} onChange={(e) => setDsId(e.target.value)} onFocus={loadDatasets}>
                {datasets.length === 0 && <option value="">Carga uno en la pestaña Datasets</option>}
                {(['text', 'tabular', 'image'] as const).map((k) => (
                  <optgroup key={k} label={{ text: 'Texto (modelo de lenguaje)', tabular: 'Tablas (series de tiempo)', image: 'Imágenes (fila por fila)' }[k]}>
                    {datasets.filter((d) => d.kind === k).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  </optgroup>
                ))}
              </select>
            </label>
            {mode && <p className="muted small">{MODE_HELP[mode]}</p>}
            {mode === 'forecast' && (
              <label>Columna a pronosticar
                <select value={column ?? ''} onChange={(e) => setColumn(e.target.value || null)}>
                  {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </label>
            )}
            {mode && mode !== 'rows' && (
              <label>{mode === 'text' ? 'Contexto (caracteres que ve a la vez)' : 'Ventana (pasos que ve a la vez)'}
                <input type="number" min={4} max={512} value={window} onChange={(e) => setWindow(Number(e.target.value))} />
              </label>
            )}
            <div className="presets">
              <span className="muted small">Plantillas:</span>
              {PRESETS.filter((p) => p.mode === mode).map((p) => (
                <button key={p.key} className="chip" onClick={() => applyPreset(p)}>{p.name}</button>
              ))}
            </div>
            {modelProps && <SchemaForm props={modelProps} values={model} onChange={setModel} />}
            {infer && (
              <p className="muted small">
                {fmtParams(infer.params)} parámetros · {infer.mode === 'text' ? `${infer.n_in} caracteres distintos`
                  : infer.mode === 'rows' ? `${infer.block} pasos de ${infer.n_in} valores · ${infer.n_out} clases` : `columna «${infer.column}»`} ·
                VRAM estimada ~{infer.vram_mib} MiB{infer.free_vram_mib !== null ? ` (libres ${infer.free_vram_mib} de ${infer.total_vram_mib})` : ''}
              </p>
            )}
            {infer && infer.free_vram_mib !== null && infer.vram_mib > infer.free_vram_mib - 256 && (
              <p className="warn small">{infer.lease_available
                ? 'No hay VRAM libre suficiente: al entrenar se pedirá a Ollama que libere la GPU.'
                : 'No hay VRAM libre suficiente ahora mismo.'}</p>
            )}
            {inferErr && <p className="error small">{inferErr}</p>}
          </section>

          <section className="card">
            <h2>Entrenamiento</h2>
            {trainProps && <SchemaForm props={trainProps} values={train} onChange={setTrain} />}
            <details className="more">
              <summary>Más opciones</summary>
              <label>{mode === 'text' ? 'Máx. caracteres ÷ 100 (vacío = todo)' : 'Máx. filas (vacío = todas)'}
                <input type="number" min={100} max={200000} step={100} value={maxRows ?? ''}
                  onChange={(e) => setMaxRows(e.target.value ? Number(e.target.value) : null)} />
              </label>
              <label>Continuar desde los pesos de
                <select value={initFrom ?? ''} onChange={(e) => setInitFrom(e.target.value || null)}>
                  <option value="">— desde cero —</option>
                  {runs.filter((r) => r.status === 'done' || r.status === 'stopped').map((r) => (
                    <option key={r.id} value={r.id}>{r.id.slice(0, 6)} · {describeRun(r)} · {headline(r)}</option>
                  ))}
                </select>
              </label>
              {user.role === 'admin' && infer?.lease_available && (
                <label className="check"><input type="checkbox" checked={gpuPriority} onChange={(e) => setGpuPriority(e.target.checked)} />
                  Liberar la GPU de Ollama aunque haya VRAM libre</label>
              )}
            </details>
            {error && <p className="error">{error}</p>}
            <button onClick={start} disabled={blocked || !dsId || !infer} title={blocked ? avail?.message ?? '' : ''}>▶ Entrenar</button>
          </section>

          <section className="card runs">
            <h2>Runs</h2>
            {runs.length === 0 && <p className="muted small">Aún no hay modelos de secuencias.</p>}
            <ul>
              {runs.map((r) => (
                <li key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => select(r.id)}>
                  <input type="checkbox" title="Comparar" checked={compare.has(r.id)} onClick={(e) => e.stopPropagation()}
                    onChange={(e) => setCompare((s) => { const n = new Set(s); if (e.target.checked) n.add(r.id); else n.delete(r.id); return n })} />
                  <span className={`dot ${r.status}`} />
                  <code>{r.id.slice(0, 6)}</code>
                  <span>{describeRun(r)}</span>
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
              <CompareView runs={compareRuns} label={(r) => `${r.id.slice(0, 6)} ${describeRun(r)}`} />
            </div>
          )}
          {tab === 'run' && !run && (
            <div className="empty muted">
              Elige datos y una plantilla, o un run para verlo. Hay datasets integrados para empezar: «Sumas» y «Código Python» (texto),
              «Ondas» y «Clima» (series) y los dígitos (fila por fila).
            </div>
          )}
          {tab === 'run' && run && (
            <>
              <div className="card toolbar">
                <strong>{runArch.toUpperCase()} {run.id.slice(0, 6)}</strong>
                <span className={`pill ${run.status}`}>{run.status}</span>
                <span className="muted small">{datasets.find((d) => d.id === run.config.dataset)?.name ?? String(run.config.dataset)} · {run.device}</span>
                <div className="spacer" />
                {ACTIVE.has(run.status) && (
                  <>
                    <label className="inline small" title="Cambia el learning rate sin reiniciar">lr
                      <input type="number" step="any" min={0} style={{ width: 90 }} value={liveLr ?? currentLr ?? ''}
                        onChange={(e) => setLiveLr(Number(e.target.value))}
                        onKeyDown={(e) => { if (e.key === 'Enter' && liveLr) api.control(run.id, 'set', { lr: liveLr }).catch((x) => setError(describeError(x))) }} />
                    </label>
                    {run.status === 'paused'
                      ? <button className="small" onClick={() => api.control(run.id, 'resume').catch((e) => setError(describeError(e)))}>▶ Reanudar</button>
                      : <button className="small" onClick={() => api.control(run.id, 'pause').catch((e) => setError(describeError(e)))}>⏸ Pausar</button>}
                    <button className="small danger" onClick={() => api.control(run.id, 'stop').catch((e) => setError(describeError(e)))}>■ Detener</button>
                  </>
                )}
                {!ACTIVE.has(run.status) && (
                  <>
                    <button className="small ghost" onClick={() => loadRunConfig(run)} title="Copia la configuración al editor">Editar copia</button>
                    {(run.status === 'done' || run.status === 'stopped') && (
                      <>
                        <button className="small ghost" onClick={() => { loadRunConfig(run); setInitFrom(run.id) }}>Seguir entrenando</button>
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
              {series.length > 0 && (
                <div className="card"><LiveChart title={runMode === 'text' ? 'Bits por carácter (menos es mejor)' : runMode === 'rows' ? 'Pérdida (izq.) y exactitud (der.)' : 'Error cuadrático (normalizado) y RMSE'}
                  series={series.filter((s) => runMode !== 'text' || !s.key.endsWith('_loss'))} data={cols.current} version={version} /></div>
              )}
              {runMode === 'text' && (live.generate || ACTIVE.has(run.status)) && (
                <div className="card"><h3>Lo que escribe ahora {live.generate && <span className="muted small">(paso {live.generate.step})</span>}</h3>
                  {live.generate ? <pre className="textview short"><span className="muted">{live.generate.prompt}</span>{live.generate.text}</pre>
                    : <p className="muted small">Esperando…</p>}
                </div>
              )}
              {runMode === 'text' && (run.status === 'done' || run.status === 'stopped') && (
                <div className="card"><h2>Probar el modelo</h2>
                  <GeneratePanel runId={run.id} defaultPrompt={live.generate?.prompt ?? ''} />
                </div>
              )}
              {runMode === 'forecast' && <div className="card"><h3>Pronóstico sobre validación</h3><ForecastView msg={live.forecast} /></div>}
              {runArch === 'transformer' ? (
                <div className="card"><h3>Atención</h3><AttentionView msg={live.attention} /></div>
              ) : runArch && (
                <div className="card"><h3>Memoria de la red mientras lee</h3><HiddenView msg={live.hidden} /></div>
              )}
              {runMode === 'text' && live.embedding && (
                <div className="card"><h3>Mapa de caracteres <span className="muted small">— el embedding en 2D: los caracteres que cumplen roles parecidos quedan cerca</span></h3>
                  <EmbeddingView msg={live.embedding} /></div>
              )}
              {report && <SeqReport report={report} />}
            </>
          )}
        </section>
      </main>
    </div>
  )
}

function SeqReport({ report }: { report: Record<string, any> }) {
  if (report.type === 'rows') return <div className="card"><h2>Evaluación (mejores pesos)</h2><EvalReport report={report as any} /></div>
  if (report.type === 'text') {
    const s = report.splits
    return (
      <div className="card"><h2>Evaluación</h2>
        <table className="metrics">
          <thead><tr><th /><th>bits / carácter</th><th>perplejidad</th></tr></thead>
          <tbody>
            <tr><td>sin contexto (solo frecuencias)</td><td>{report.unigram_bits}</td><td>{Math.pow(2, report.unigram_bits).toFixed(2)}</td></tr>
            {(['train', 'val'] as const).map((k) => <tr key={k}><td>{k === 'train' ? 'entrenamiento' : 'validación'}</td><td><b>{s[k].bpc}</b></td><td>{s[k].perplexity}</td></tr>)}
          </tbody>
        </table>
        <p className="muted small">La perplejidad es “entre cuántos caracteres duda en promedio”. Si validación queda muy por encima de entrenamiento, el modelo memorizó.
          Vocabulario: {report.vocab} caracteres · {fmtParams(report.params)} parámetros · {report.seconds} s.</p>
        <h3>Muestra al terminar</h3>
        <pre className="textview short"><span className="muted">{report.sample?.prompt}</span>{report.sample?.text}</pre>
      </div>
    )
  }
  const rows = Object.entries(report.splits ?? {}) as [string, Record<string, number>][]
  return (
    <div className="card"><h2>Evaluación de «{report.column}»</h2>
      <table className="metrics">
        <thead><tr><th /><th>RMSE</th><th>MAE</th><th>R²</th><th title="Predecir que mañana es igual a hoy">RMSE ingenuo</th><th>puntos</th></tr></thead>
        <tbody>{rows.map(([k, v]) => (
          <tr key={k}><td>{k === 'val' ? 'validación' : 'prueba'}</td><td><b>{v.rmse}</b></td><td>{v.mae}</td><td>{v.r2}</td>
            <td className={v.rmse < v.naive_rmse ? 'good' : 'bad'}>{v.naive_rmse}</td><td>{v.n}</td></tr>
        ))}</tbody>
      </table>
      <p className="muted small">El “ingenuo” repite el último valor. Un modelo útil debe tener menos error que él; con series muy suaves es difícil de superar.</p>
    </div>
  )
}

function seriesFor(keys: string[]): Series[] {
  return keys.filter((k) => k !== 'step' && !HIDDEN.has(k)).map((k, i) => ({
    key: k, label: k.replace(/_/g, ' '), color: COLORS[k] ?? [col('c4'), col('c6'), col('c5')][i % 3],
    scale: /(acc|rmse)$/.test(k) ? 'y2' : undefined,
  }))
}

function describeRun(r: Run): string {
  const m = r.config.model as Record<string, unknown> | undefined
  return m ? `${String(m.arch)} ${String(m.hidden)}×${String(m.layers)}` : 'secuencia'
}

function headline(r: Run): string {
  const s = r.summary as Record<string, number> | null
  if (!s || !['done', 'stopped'].includes(r.status)) return r.status
  if (s.val_bpc !== undefined) return `${s.val_bpc.toFixed(2)} bpc`
  if (s.accuracy !== undefined) return `acc ${(100 * s.accuracy).toFixed(1)}%`
  if (s.r2 !== undefined) return `R² ${s.r2.toFixed(3)}`
  return r.status
}
