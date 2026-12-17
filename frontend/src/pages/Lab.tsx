import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError, LiveSocket, type Availability, type DatasetRow, type Devices, type Run, type ServerMsg, type User } from '../api'
import { useOpenRun } from '../nav'
import { BoundaryView, type Boundary, type Dataset } from '../components/BoundaryView'
import { LiveChart, type Series } from '../components/LiveChart'
import { NetworkView, WeightHistograms, type Activations, type Weights } from '../components/NetworkView'
import { asButton } from '../a11y'

const CHANNELS = ['dataset', 'boundary', 'weights', 'activations']
const ACTIVE = new Set(['queued', 'running', 'paused'])

const LOSS_SERIES: Series[] = [{ key: 'loss', label: 'loss', color: 'c8' }]
const ACC_SERIES: Series[] = [{ key: 'acc', label: 'accuracy', color: 'c3' }]

interface Form {
  points: number; classes: number; noise: number; hidden: string; activation: string
  optimizer: string; lr: number; batch_size: number; steps: number; device: string
}

const DEFAULT_FORM: Form = {
  points: 600, classes: 3, noise: 0.15, hidden: '16, 16', activation: 'tanh',
  optimizer: 'adam', lr: 0.01, batch_size: 64, steps: 3000, device: '',
}

type Cols = { step: number[]; [k: string]: number[] }
const emptyCols = (): Cols => ({ step: [], loss: [], acc: [] })

export function Lab({ user, devices, dataset, onDatasetChange }: {
  user: User; devices: Devices | null; dataset: string | null; onDatasetChange: (id: string | null) => void
}) {
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [avail, setAvail] = useState<Availability | null>(null)
  const [runs, setRuns] = useState<Run[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [form, setForm] = useState<Form>(DEFAULT_FORM)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [liveLr, setLiveLr] = useState<number | null>(null)

  const [liveData, setLiveData] = useState<Dataset | null>(null)
  const [boundary, setBoundary] = useState<Boundary | null>(null)
  const [weights, setWeights] = useState<Weights | null>(null)
  const [activations, setActivations] = useState<Activations | null>(null)
  const cols = useRef<Cols>(emptyCols())
  const [version, setVersion] = useState(0)
  const [lastPoint, setLastPoint] = useState<Record<string, number> | null>(null)
  const [side, setSide] = useState<'setup' | 'runs'>('setup')
  const [runView, setRunView] = useState<'progress' | 'inside' | null>(null)
  const [noSaved, setNoSaved] = useState(false)

  const socket = useMemo(() => new LiveSocket(), [])
  const selectedRef = useRef<string | null>(null)
  selectedRef.current = selected

  const refreshRuns = useCallback(() => api.runs().then((r) => setRuns(r.filter((x) => x.kind === 'toy_mlp'))).catch(() => {}), [])
  const refreshAvail = useCallback(() => api.availability().then(setAvail).catch(() => {}), [])

  useEffect(() => {
    refreshRuns()
    refreshAvail()
    socket.connect()
    return () => socket.close()
  }, [socket, refreshRuns, refreshAvail])

  useEffect(() => { if (devices) setForm((f) => ({ ...f, device: f.device || devices.default })) }, [devices])

  // Tabular datasets the user can train the 2D playground on (the server checks compatibility).
  useEffect(() => {
    api.datasets().then((l) => setDatasets(l.datasets.filter((d) => d.kind === 'tabular'))).catch(() => {})
  }, [dataset])

  useEffect(() => socket.on((m: ServerMsg) => {
    if (m.type === 'availability') { refreshAvail(); return }
    if (m.type === 'status') { refreshRuns(); if (m.run === selectedRef.current && m.status === 'done') loadSaved(m.run) }
    if (m.type === 'notice') { setNotice(m.message); refreshRuns() }
    if (!('run' in m) || m.run !== selectedRef.current) return
    if (m.type === 'metrics') {
      const c = cols.current
      for (const p of m.points) {
        c.step.push(p.step); c.loss.push(p.loss); c.acc.push(p.acc)
      }
      setLastPoint(m.points[m.points.length - 1])
      setVersion((v) => v + 1)
    } else if (m.type === 'channel') {
      if (m.channel === 'dataset') setLiveData(m.data)
      else if (m.channel === 'boundary') setBoundary(m.data)
      else if (m.channel === 'weights') setWeights(m.data)
      else if (m.channel === 'activations') setActivations(m.data)
    }
  }), [socket, refreshRuns, refreshAvail])

  useOpenRun(['toy_mlp'], (id) => { void select(id) })

  /** Curves and the last frame of each view, for a run that already finished. */
  function loadSaved(runId: string) {
    api.metrics(runId).then((m) => {
      if (selectedRef.current !== runId || !m.columns.step) return
      cols.current = { step: m.columns.step as number[], loss: (m.columns.loss ?? []) as number[], acc: (m.columns.acc ?? []) as number[] }
      setVersion((v) => v + 1)
    }).catch(() => {})
    api.report(runId).then((r) => {
      const v = r.visuals as Record<string, any> | null
      if (selectedRef.current !== runId) return
      if (!v) { setNoSaved(true); return }
      if (v.dataset) setLiveData(v.dataset)
      if (v.boundary) setBoundary(v.boundary)
      if (v.weights) setWeights(v.weights)
      if (v.activations) setActivations(v.activations)
    }).catch(() => {})
  }

  function select(runId: string) {
    if (selected) socket.unsubscribe(selected)
    cols.current = emptyCols()
    setVersion((v) => v + 1)
    setLiveData(null); setBoundary(null); setWeights(null); setActivations(null); setLastPoint(null); setLiveLr(null); setRunView(null); setNoSaved(false)
    setSelected(runId)
    selectedRef.current = runId
    socket.subscribe(runId, CHANNELS)
    const r = runs.find((x) => x.id === runId)
    if (r && !ACTIVE.has(r.status)) loadSaved(runId)
  }

  async function start() {
    setError(null)
    const hidden = form.hidden.split(/[,\s]+/).filter(Boolean).map(Number)
    try {
      const { run } = await api.startJob('toy_mlp', {
        points: form.points, classes: form.classes, noise: form.noise, hidden, activation: form.activation,
        optimizer: form.optimizer, lr: form.lr, batch_size: form.batch_size, steps: form.steps,
        ...(dataset ? { dataset } : {}),
      }, form.device || undefined)
      await refreshRuns()
      select(run)
    } catch (e) {
      setError(describeError(e))
    }
  }

  async function control(cmd: 'pause' | 'resume' | 'stop') {
    if (!selected) return
    try { await api.control(selected, cmd) } catch (e) { setError(describeError(e)) }
  }

  async function sendLr(lr: number) {
    setLiveLr(lr)
    if (selected) api.control(selected, 'set', { lr }).catch((e) => setError(describeError(e)))
  }

  const run = runs.find((r) => r.id === selected) ?? null
  const blocked = avail ? !avail.you_can_train : false
  const set = <K extends keyof Form>(k: K) => (e: { target: { value: string } }) =>
    setForm((f) => ({ ...f, [k]: typeof DEFAULT_FORM[k] === 'number' ? Number(e.target.value) : e.target.value }))

  const view = runView ?? 'progress'
  const summary = run?.summary as Record<string, number> | null | undefined
  const dsName = (id: unknown) => (id ? datasets.find((d) => d.id === id)?.name ?? 'a dataset' : 'Spirals')

  return (
    <div className="lab">
      {blocked && <div className="banner warn">{avail?.message ?? 'The lab is not available right now'}</div>}
      {user.role === 'admin' && avail?.host && (avail.host.owner_active || avail.host.state && avail.host.state !== 'running') && (
        <div className="banner info">
          Host: {avail.host.state ?? '—'}{avail.host.owner_active ? `, in use (${avail.host.owner_reason})` : ''}
          {!avail.guest_allowed && '. Guests cannot train right now.'}
        </div>
      )}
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
                <label>Points to separate
                  <select value={dataset ?? ''} onChange={(e) => onDatasetChange(e.target.value || null)}>
                    <option value="">Generated spirals</option>
                    {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.rows})</option>)}
                  </select>
                </label>
                {!dataset && (
                  <div className="grid2">
                    <label>Points<input type="number" min={50} max={5000} value={form.points} onChange={set('points')} /></label>
                    <label>Spiral arms<input type="number" min={2} max={5} value={form.classes} onChange={set('classes')} /></label>
                    <label>Noise<input type="number" step={0.05} min={0} max={1} value={form.noise} onChange={set('noise')} /></label>
                  </div>
                )}
              </section>
              <section>
                <h3>Network</h3>
                <div className="grid2">
                  <label>Hidden layers<input value={form.hidden} onChange={set('hidden')} placeholder="16, 16" /></label>
                  <label>Activation
                    <select value={form.activation} onChange={set('activation')}>
                      {['tanh', 'relu', 'leaky_relu', 'gelu', 'sigmoid'].map((a) => <option key={a}>{a}</option>)}
                    </select>
                  </label>
                  <label>Learning rate<input type="number" step={0.001} min={0.00001} max={1} value={form.lr} onChange={set('lr')} /></label>
                  <label>Steps<input type="number" min={1} max={50000} value={form.steps} onChange={set('steps')} /></label>
                </div>
                <p className="muted small">Hidden layers lists the neurons in each layer: "16, 16" is two layers of 16.</p>
                <details className="more">
                  <summary>More settings</summary>
                  <div className="grid2">
                    <label>Optimizer
                      <select value={form.optimizer} onChange={set('optimizer')}>
                        <option>adam</option><option>sgd</option>
                      </select>
                    </label>
                    <label>Batch size<input type="number" min={1} max={5000} value={form.batch_size} onChange={set('batch_size')} /></label>
                    <label>Device
                      <select value={form.device} onChange={set('device')}>
                        {devices?.available.map((d) => <option key={d}>{d}</option>)}
                      </select>
                    </label>
                  </div>
                </details>
              </section>
            </div>
          )}

          {side === 'runs' && (
            <div className="side-body runs">
              {runs.length === 0 && <p className="muted small">No runs yet.</p>}
              <ul>
                {runs.map((r) => {
                  const s = r.summary as Record<string, number> | null
                  return (
                    <li key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => select(r.id)} {...asButton} aria-current={(r.id === selected) || undefined}>
                      <span className={`dot ${r.status}`} aria-hidden />
                      <span className="grow">{dsName(r.config.dataset)} · {((r.config.hidden as number[] | undefined) ?? []).join(', ')} neurons</span>
                      {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                      <span className="muted small right">{s?.acc !== undefined && r.status === 'done' ? `acc ${(100 * s.acc).toFixed(1)}%` : r.status}</span>
                    </li>
                  )
                })}
              </ul>
            </div>
          )}

          <div className="side-foot">
            {error && <p className="error small">{error}</p>}
            <button className="primary wide" onClick={start} disabled={blocked} title={blocked ? avail?.message ?? '' : ''}>Train</button>
          </div>
        </aside>

        <section className="bench-main">
          {notice && <div className="notice-line dismissable" role="status">{notice}<button className="small ghost" aria-label="Dismiss" onClick={() => setNotice(null)}>×</button></div>}
          {!run && (
            <div className="empty-state">
              <h2>Watch a network learn to separate points</h2>
              <p>Press Train to fit a small network to the spirals, or pick one of your own 2D datasets. A spiral takes
                about ten seconds. You will see the regions it carves out of the plane and every neuron as it changes.</p>
            </div>
          )}
          {run && (
            <>
              <div className="run-head">
                <div>
                  <h2>2D network <code>{run.id.slice(0, 6)}</code><span className={`pill ${run.status}`}>{run.status}</span></h2>
                  <p className="muted small">
                    {dsName(run.config.dataset)} · {run.device}
                    {lastPoint ? ` · step ${lastPoint.step}, loss ${lastPoint.loss?.toFixed(3)}, accuracy ${(100 * lastPoint.acc).toFixed(1)}%`
                      : summary?.acc !== undefined ? ` · accuracy on all points ${(100 * summary.acc).toFixed(1)}%, ${summary.steps} steps` : ''}
                  </p>
                </div>
                <div className="spacer" />
                {ACTIVE.has(run.status) && (
                  <>
                    <label className="lr small" title="Drag to change the learning rate while it trains">Learning rate
                      <input type="range" min={-5} max={0} step={0.05}
                        value={Math.log10(liveLr ?? lastPoint?.lr ?? Number(run.config.lr ?? 0.01))}
                        onChange={(e) => sendLr(Number((10 ** Number(e.target.value)).toPrecision(3)))} />
                      <code>{(liveLr ?? lastPoint?.lr ?? Number(run.config.lr)).toExponential(1)}</code>
                    </label>
                    {run.status === 'paused'
                      ? <button className="small" onClick={() => control('resume')}>Resume</button>
                      : <button className="small ghost" onClick={() => control('pause')}>Pause</button>}
                    <button className="small danger" onClick={() => control('stop')}>Stop</button>
                  </>
                )}
              </div>

              {noSaved && <p className="notice-line">This run is older than the copy the lab now keeps of each view, so some of
                them are empty. Train it again to see everything.</p>}
              <div className="view-tabs" role="tablist">
                {([['progress', 'Progress'], ['inside', 'Inside the network']] as const).map(([k, label]) => (
                  <button key={k} role="tab" aria-selected={view === k} className={view === k ? 'on' : ''} onClick={() => setRunView(k)}>{label}</button>
                ))}
              </div>

              {view === 'progress' && (
                <>
                  <div className="charts2">
                    <div className="card"><LiveChart title="Loss" series={LOSS_SERIES} data={cols.current} version={version} legend={false} /></div>
                    <div className="card"><LiveChart title="Accuracy" series={ACC_SERIES} data={cols.current} version={version} legend={false} /></div>
                  </div>
                  <div className="card"><h3 className="card-title">The plane</h3>
                    <p className="card-sub">Each color is the class the network predicts there. Lighter means less sure.</p>
                    <div className="center-block"><BoundaryView dataset={liveData} boundary={boundary} /></div></div>
                </>
              )}
              {view === 'inside' && (
                <>
                  <div className="card"><h3 className="card-title">The network</h3><div className="center-block"><NetworkView weights={weights} activations={activations} /></div></div>
                  <div className="card"><h3 className="card-title">Weights per layer</h3>
                    <p className="card-sub">How many weights take each value, from the lowest to the highest. A gradient near zero means that layer has stopped changing.</p>
                    <WeightHistograms weights={weights} /></div>
                </>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  )
}

function describeError(e: unknown): string {
  if (e instanceof ApiError) {
    if (Array.isArray(e.detail)) return e.detail.map((d: { loc?: string[]; msg?: string }) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join('; ')
    return e.message
  }
  return String(e)
}
