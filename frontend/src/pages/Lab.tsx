import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError, LiveSocket, type Availability, type DatasetRow, type Devices, type Run, type ServerMsg, type User } from '../api'
import { useOpenRun } from '../nav'
import { BoundaryView, type Boundary, type Dataset } from '../components/BoundaryView'
import { LiveChart, type Series } from '../components/LiveChart'
import { NetworkView, WeightHistograms, type Activations, type Weights } from '../components/NetworkView'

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

  const socket = useMemo(() => new LiveSocket(), [])
  const selectedRef = useRef<string | null>(null)
  selectedRef.current = selected

  const refreshRuns = useCallback(() => api.runs().then(setRuns).catch(() => {}), [])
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
    if (m.type === 'status') { refreshRuns() }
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

  function select(runId: string) {
    if (selected) socket.unsubscribe(selected)
    cols.current = emptyCols()
    setVersion((v) => v + 1)
    setLiveData(null); setBoundary(null); setWeights(null); setActivations(null); setLastPoint(null); setLiveLr(null)
    setSelected(runId)
    socket.subscribe(runId, CHANNELS)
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

  return (
    <div className="lab">

      {blocked && <div className="banner warn">⚠ {avail?.message ?? 'The lab is not available right now'}</div>}
      {user.role === 'admin' && avail?.host && (avail.host.owner_active || avail.host.state && avail.host.state !== 'running') && (
        <div className="banner info">
          Host: {avail.host.state ?? '—'}{avail.host.owner_active ? ` · in use (${avail.host.owner_reason})` : ''}
          {!avail.guest_allowed && ' · guests cannot train right now'}
        </div>
      )}
      {notice && <div className="banner warn" onClick={() => setNotice(null)}>⚠ {notice} <small>(click to close)</small></div>}

      <main>
        <aside>
          <section className="card">
            <h2>2D network</h2>
            <label>Data
              <select value={dataset ?? ''} onChange={(e) => onDatasetChange(e.target.value || null)}>
                <option value="">Generated spirals</option>
                {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.rows})</option>)}
              </select>
            </label>
            <div className="grid2">
              {!dataset && <>
                <label>Points<input type="number" min={50} max={5000} value={form.points} onChange={set('points')} /></label>
                <label>Classes<input type="number" min={2} max={5} value={form.classes} onChange={set('classes')} /></label>
                <label>Noise<input type="number" step={0.05} min={0} max={1} value={form.noise} onChange={set('noise')} /></label>
              </>}
              <label>Hidden layers<input value={form.hidden} onChange={set('hidden')} placeholder="16, 16" /></label>
              <label>Activation
                <select value={form.activation} onChange={set('activation')}>
                  {['tanh', 'relu', 'leaky_relu', 'gelu', 'sigmoid'].map((a) => <option key={a}>{a}</option>)}
                </select>
              </label>
              <label>Optimizer
                <select value={form.optimizer} onChange={set('optimizer')}>
                  <option>adam</option><option>sgd</option>
                </select>
              </label>
              <label>Learning rate<input type="number" step={0.001} min={0.00001} max={1} value={form.lr} onChange={set('lr')} /></label>
              <label>Batch<input type="number" min={1} max={5000} value={form.batch_size} onChange={set('batch_size')} /></label>
              <label>Steps<input type="number" min={1} max={50000} value={form.steps} onChange={set('steps')} /></label>
              <label>Device
                <select value={form.device} onChange={set('device')}>
                  {devices?.available.map((d) => <option key={d}>{d}</option>)}
                </select>
              </label>
            </div>
            {error && <p className="error">{error}</p>}
            <button onClick={start} disabled={blocked} title={blocked ? avail?.message ?? '' : ''}>Train</button>
          </section>

          <section className="card runs">
            <h2>Runs</h2>
            {runs.length === 0 && <p className="muted small">No runs yet.</p>}
            <ul>
              {runs.map((r) => (
                <li key={r.id} className={r.id === selected ? 'active' : ''} onClick={() => select(r.id)}>
                  <span className={`dot ${r.status}`} />
                  <code>{r.id.slice(0, 6)}</code>
                  <span>{r.kind}</span>
                  <span className="muted small">{r.device}</span>
                  {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                  <span className="muted small right">{r.status}</span>
                </li>
              ))}
            </ul>
          </section>
        </aside>

        <section className="live">
          {!run && <div className="empty muted">Press Train, or pick a run on the left. A spiral takes about ten seconds.</div>}
          {run && (
            <>
              <div className="card toolbar">
                <strong>Run {run.id.slice(0, 6)}</strong>
                <span className={`pill ${run.status}`}>{run.status}</span>
                {lastPoint && (
                  <span className="muted small">
                    step {lastPoint.step} · loss {lastPoint.loss?.toFixed(4)} · accuracy {(100 * lastPoint.acc).toFixed(1)}%
                  </span>
                )}
                <div className="spacer" />
                {ACTIVE.has(run.status) && (
                  <>
                    <label className="lr">Live LR
                      <input type="range" min={-5} max={0} step={0.05}
                        value={Math.log10(liveLr ?? lastPoint?.lr ?? Number(run.config.lr ?? 0.01))}
                        onChange={(e) => sendLr(Number((10 ** Number(e.target.value)).toPrecision(3)))} />
                      <code>{(liveLr ?? lastPoint?.lr ?? Number(run.config.lr)).toExponential(1)}</code>
                    </label>
                    {run.status === 'paused'
                      ? <button className="small" onClick={() => control('resume')}>Resume</button>
                      : <button className="small" onClick={() => control('pause')}>Pause</button>}
                    <button className="small danger" onClick={() => control('stop')}>Stop</button>
                  </>
                )}
              </div>
              {run.summary && (
                <div className="card small muted">
                  Summary: {Object.entries(run.summary).map(([k, v]) => `${k}=${typeof v === 'number' ? +v.toFixed(4) : v}`).join(' · ')}
                </div>
              )}
              <div className="row charts2">
                <div className="card grow"><LiveChart title="Loss" series={LOSS_SERIES} data={cols.current} version={version} legend={false} /></div>
                <div className="card grow"><LiveChart title="Accuracy" series={ACC_SERIES} data={cols.current} version={version} legend={false} /></div>
              </div>
              <div className="row">
                <div className="card"><BoundaryView dataset={liveData} boundary={boundary} /></div>
                <div className="card grow"><NetworkView weights={weights} activations={activations} /></div>
              </div>
              <div className="card"><h3>Weights per layer</h3><WeightHistograms weights={weights} /></div>
            </>
          )}
        </section>
      </main>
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
