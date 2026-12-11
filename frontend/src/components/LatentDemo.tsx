import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type DatasetRow, type JsonSchemaProp, type User } from '../api'
import { useOpenRun } from '../nav'
import { describeError } from '../pages/Nets'
import { ACTIVE, useRuns } from '../useRun'
import { LiveChart, type Series } from './LiveChart'
import { Pixels } from './NetViews'
import { classColor } from './palette'
import { RunActions } from './RunActions'
import { SchemaForm, schemaDefaults } from './SchemaForm'
import { col, useTheme } from '../theme'

interface LatentMsg { step: number; x: number[]; y: number[]; label: number[]; classes: string[] | null; bounds: number[][] }
interface ReconMsg { step: number; shape: number[]; orig: string[]; rec: string[] }
interface ManifoldMsg { step: number; grid: number; shape: number[]; tiles: string[]; x: number[]; y: number[] }

const HIDE = new Set(['dataset', 'hidden', 'seed', 'gpu_priority', 'max_rows'])
function seriesFor(keys: string[]): Series[] {
  const names: Record<string, [string, string]> = {
    recon: ['reconstrucción', col('c8')], val_recon: ['reconstrucción (val.)', col('c2')], kl: ['KL', col('c7')], val_kl: ['KL (val.)', col('c7')],
  }
  return keys.filter((k) => k in names).map((k) => ({ key: k, label: names[k][0], color: names[k][1], scale: k.includes('kl') ? 'y2' : undefined }))
}

/** Autoencoder / VAE: watch images organize themselves in a 2D map, then walk the map and decode any point. */
export function LatentDemo({ user }: { user: User }) {
  const channels = useMemo(() => ['latent', 'recon', 'manifold'], [])
  const R = useRuns(['vae'], channels, seriesFor)
  useOpenRun(['vae'], (id) => { void R.select(id) })
  const [datasets, setDatasets] = useState<DatasetRow[]>([])
  const [schema, setSchema] = useState<Record<string, JsonSchemaProp> | null>(null)
  const [cfg, setCfg] = useState<Record<string, unknown>>({})
  const [hiddenText, setHiddenText] = useState('512, 256')

  useEffect(() => {
    api.catalog().then((c) => { const p = c.vae.schema.properties; setSchema(p); setCfg((v) => ({ ...schemaDefaults(p), ...v })) }).catch(() => {})
    api.datasets().then((l) => {
      const imgs = l.datasets.filter((d) => d.kind === 'image')
      setDatasets(imgs)
      setCfg((v) => ({ ...v, dataset: v.dataset || imgs.find((d) => d.id.includes('mnist'))?.id || imgs[0]?.id }))
    }).catch(() => {})
  }, [])

  async function start() {
    const hidden = hiddenText.split(/[\s,;]+/).map(Number).filter((n) => Number.isInteger(n) && n > 0)
    try { await R.start('vae', { ...cfg, hidden }) } catch (e) { R.setError(describeError(e)) }
  }

  const props = schema ? Object.fromEntries(Object.entries(schema).filter(([k]) => !HIDE.has(k) && !(k === 'beta' && cfg.variant === 'ae'))) : null
  const run = R.run
  const latent: LatentMsg | null = R.live.latent ?? null
  const recon: ReconMsg | null = R.live.recon ?? null
  const manifold: ManifoldMsg | null = R.live.manifold ?? null
  const done = run && (run.status === 'done' || run.status === 'stopped')
  return (
    <main>
      <aside className="nets-aside">
        <section className="card">
          <h2>Autoencoder</h2>
          <p className="muted small">Comprime cada imagen a unos pocos números (el espacio latente) y la reconstruye desde ahí.
            El VAE además ordena ese espacio para que cualquier punto produzca una imagen razonable.</p>
          <label>Imágenes
            <select value={String(cfg.dataset ?? '')} onChange={(e) => setCfg({ ...cfg, dataset: e.target.value })}>
              {datasets.length === 0 && <option value="">Carga un dataset de imágenes en Datasets</option>}
              {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
          </label>
          <label>Capas ocultas<input value={hiddenText} onChange={(e) => setHiddenText(e.target.value)} /></label>
          {props && <SchemaForm props={props} values={cfg} onChange={setCfg} />}
          {R.error && <p className="error">{R.error}</p>}
          <button onClick={start} disabled={R.blocked || !cfg.dataset}>▶ Entrenar</button>
        </section>
        <section className="card runs">
          <h2>Runs</h2>
          <ul>
            {R.runs.map((r) => (
              <li key={r.id} className={r.id === R.selected ? 'active' : ''} onClick={() => R.select(r.id)}>
                <span className={`dot ${r.status}`} /><code>{r.id.slice(0, 6)}</code>
                <span>{String(r.config.variant).toUpperCase()} · {String(r.config.latent)}D</span>
                {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                <span className="muted small right">{datasets.find((d) => d.id === r.config.dataset)?.name ?? ''}</span>
              </li>
            ))}
          </ul>
        </section>
      </aside>
      <section className="live">
        {!run && <div className="empty muted">Entrena un autoencoder (con MNIST o Fashion-MNIST se ve mejor) y explora su espacio latente.</div>}
        {run && (
          <>
            <div className="card toolbar">
              <strong>{String(run.config.variant).toUpperCase()} {run.id.slice(0, 6)}</strong>
              <span className={`pill ${run.status}`}>{run.status}</span>
              <span className="muted small">{run.device}</span>
              <div className="spacer" />
              {ACTIVE.has(run.status) && <button className="small danger" onClick={() => api.control(run.id, 'stop')}>■ Detener</button>}
              <RunActions run={run} onDeleted={() => { R.select(null); R.refreshRuns() }} />
            </div>
            {R.notice && <div className="card warn small">{R.notice}</div>}
            {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? R.error ?? 'falló')}</div>}
            {R.series.length > 0 && <div className="card"><LiveChart title="Error de reconstrucción (izq.) y divergencia KL (der.)" series={R.series} data={R.cols.current} version={R.version} /></div>}
            <div className="row">
              <div className="card">
                <h3>Mapa latente <span className="muted small">— cada punto es una imagen de validación{Number(run.config.latent) > 2 ? ' (2 primeras dimensiones)' : ''}</span></h3>
                {latent ? <LatentMap msg={latent} runId={done ? run.id : null} manifold={manifold} /> : <p className="muted small">Esperando…</p>}
              </div>
              <div className="card grow">
                <h3>Imágenes que genera cada zona del mapa</h3>
                {manifold ? <ManifoldGrid msg={manifold} /> : <p className="muted small">Esperando…</p>}
              </div>
            </div>
            {recon && (
              <div className="card"><h3>Original (arriba) y reconstrucción (abajo)</h3>
                <div className="recon">
                  {recon.orig.map((o, i) => (
                    <div key={i}><Pixels b64={o} h={recon.shape[0]} w={recon.shape[1]} c={recon.shape[2]} size={64} />
                      <Pixels b64={recon.rec[i]} h={recon.shape[0]} w={recon.shape[1]} c={recon.shape[2]} size={64} /></div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </section>
    </main>
  )
}

function LatentMap({ msg, runId, manifold }: { msg: LatentMsg; runId: string | null; manifold: ManifoldMsg | null }) {
  const T = useTheme()
  const ref = useRef<HTMLCanvasElement>(null)
  const S = 360
  const [hover, setHover] = useState<{ z: number[]; img: string | null; shape: number[] } | null>(null)
  const busy = useRef(false)
  // view range: the data plus a margin, so you can also explore outside it
  const [x0, x1, y0, y1] = useMemo(() => {
    const ax = [Math.min(...msg.x), Math.max(...msg.x)], ay = [Math.min(...msg.y), Math.max(...msg.y)]
    const mx = (ax[1] - ax[0]) * 0.1 || 1, my = (ay[1] - ay[0]) * 0.1 || 1
    return [ax[0] - mx, ax[1] + mx, ay[0] - my, ay[1] + my]
  }, [msg])
  const sx = (v: number) => ((v - x0) / (x1 - x0)) * S, sy = (v: number) => S - ((v - y0) / (y1 - y0)) * S
  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    ctx.fillStyle = col('canvas'); ctx.fillRect(0, 0, S, S)
    for (let i = 0; i < msg.x.length; i++) {
      const [r, g, b] = classColor(msg.label[i])
      ctx.fillStyle = `rgba(${r},${g},${b},0.75)`
      ctx.fillRect(sx(msg.x[i]) - 1.5, sy(msg.y[i]) - 1.5, 3, 3)
    }
    if (hover) {
      ctx.strokeStyle = col('text'); ctx.lineWidth = 2
      ctx.beginPath(); ctx.arc(sx(hover.z[0]), sy(hover.z[1]), 7, 0, Math.PI * 2); ctx.stroke()
    }
  }, [T, msg, hover]) // eslint-disable-line react-hooks/exhaustive-deps

  async function move(e: React.MouseEvent) {
    const r = e.currentTarget.getBoundingClientRect()
    const z = [x0 + ((e.clientX - r.left) / r.width) * (x1 - x0), y0 + (1 - (e.clientY - r.top) / r.height) * (y1 - y0)]
    if (runId) {
      if (busy.current) return
      busy.current = true
      try {
        const d = await api.decode(runId, [z])
        setHover({ z, img: d.images[0], shape: d.shape })
      } catch { /* ignore */ } finally { busy.current = false }
    } else if (manifold) {  // still training: nearest tile of the last manifold frame
      const g = manifold.grid
      const ix = Math.round(((z[0] - manifold.x[0]) / (manifold.x[1] - manifold.x[0])) * (g - 1))
      const iy = Math.round(((manifold.y[1] - z[1]) / (manifold.y[1] - manifold.y[0])) * (g - 1))
      const ok = ix >= 0 && ix < g && iy >= 0 && iy < g
      setHover({ z, img: ok ? manifold.tiles[iy * g + ix] : null, shape: manifold.shape })
    }
  }
  return (
    <div className="latent">
      <canvas ref={ref} width={S} height={S} onMouseMove={move} onMouseLeave={() => setHover(null)} style={{ cursor: 'crosshair' }} />
      <div>
        {hover?.img ? <Pixels b64={hover.img} h={hover.shape[0]} w={hover.shape[1]} c={hover.shape[2]} size={140} />
          : <div className="placeholder muted small">Pasa el mouse por el mapa para ver qué imagen sale de cada punto</div>}
        {hover && <p className="muted small">z = ({hover.z[0].toFixed(2)}, {hover.z[1].toFixed(2)})</p>}
        <div className="legend small">
          {(msg.classes ?? []).slice(0, 10).map((c, k) => { const [r, g, b] = classColor(k); return <span key={k}><i style={{ background: `rgb(${r},${g},${b})` }} />{c}</span> })}
        </div>
      </div>
    </div>
  )
}

function ManifoldGrid({ msg }: { msg: ManifoldMsg }) {
  const size = Math.max(18, Math.min(36, Math.floor(400 / msg.grid)))
  return (
    <div className="manifold" style={{ gridTemplateColumns: `repeat(${msg.grid}, ${size}px)` }}>
      {msg.tiles.map((t, i) => <Pixels key={i} b64={t} h={msg.shape[0]} w={msg.shape[1]} c={msg.shape[2]} size={size} />)}
    </div>
  )
}
