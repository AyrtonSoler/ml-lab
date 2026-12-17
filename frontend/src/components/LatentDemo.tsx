import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type DatasetRow, type JsonSchemaProp, type User } from '../api'
import { useOpenRun } from '../nav'
import { describeError } from '../pages/Nets'
import { ACTIVE, useRuns } from '../useRun'
import { ChartPair, type Series } from './LiveChart'
import { Pixels } from './NetViews'
import { classColor } from './palette'
import { RunActions } from './RunActions'
import { SchemaForm, schemaDefaults } from './SchemaForm'
import { col, useTheme } from '../theme'
import { useWidth } from './SeqViews'
import { asButton } from '../a11y'

interface LatentMsg { step: number; x: number[]; y: number[]; label: number[]; classes: string[] | null; bounds: number[][] }
interface ReconMsg { step: number; shape: number[]; orig: string[]; rec: string[] }
interface ManifoldMsg { step: number; grid: number; shape: number[]; tiles: string[]; x: number[]; y: number[] }

const HIDE = new Set(['dataset', 'hidden', 'seed', 'gpu_priority', 'max_rows', 'variant'])
const BASIC = ['latent', 'epochs']
function seriesFor(keys: string[]): Series[] {
  const names: Record<string, [string, string]> = {
    recon: ['training', 'c8'], val_recon: ['validation', 'c2'], kl: ['training', 'c7'], val_kl: ['validation', 'c2'],
  }
  return keys.filter((k) => k in names).map((k) => ({ key: k, label: names[k][0], color: names[k][1], scale: k.includes('kl') ? 'y2' : undefined }))
}
const VARIANTS: Record<string, { name: string; help: string }> = {
  vae: { name: 'Variational (VAE)', help: 'Also keeps the map tidy, so any point on it, even between the images, decodes to something plausible.' },
  ae: { name: 'Plain autoencoder', help: 'Only learns to rebuild the images. The map can have gaps that decode to noise.' },
}

/** Autoencoder / VAE: watch images organize themselves in a 2D map, then walk the map and decode any point. */
export function LatentDemo({ user }: { user: User }) {
  const channels = useMemo(() => ['latent', 'recon', 'manifold'], [])
  const R = useRuns(['vae'], channels, seriesFor)
  useOpenRun(['vae'], (id) => { void open(id) })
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

  const [side, setSide] = useState<'setup' | 'runs'>('setup')
  const [view, setView] = useState<'map' | 'progress'>('map')
  function open(id: string | null) { setView('map'); return R.select(id) }

  async function start() {
    const hidden = hiddenText.split(/[\s,;]+/).map(Number).filter((n) => Number.isInteger(n) && n > 0)
    try { await R.start('vae', { ...cfg, hidden }); setView('map') } catch (e) { R.setError(describeError(e)) }
  }

  const props = schema ? Object.fromEntries(Object.entries(schema).filter(([k]) => !HIDE.has(k) && !(k === 'beta' && cfg.variant === 'ae'))) : null
  const run = R.run
  const latent: LatentMsg | null = R.live.latent ?? null
  const recon: ReconMsg | null = R.live.recon ?? null
  const manifold: ManifoldMsg | null = R.live.manifold ?? null
  const done = run && (run.status === 'done' || run.status === 'stopped')
  const variant = String(cfg.variant ?? 'vae')
  const dsName = (id: unknown) => datasets.find((d) => d.id === id)?.name ?? String(id ?? '')
  const kind = (r: { config: Record<string, unknown> }) => (r.config.variant === 'ae' ? 'Autoencoder' : 'VAE')
  return (
    <div className="bench">
      <aside className="bench-side">
        <div className="side-tabs" role="tablist">
          <button role="tab" aria-selected={side === 'setup'} className={side === 'setup' ? 'on' : ''} onClick={() => setSide('setup')}>Setup</button>
          <button role="tab" aria-selected={side === 'runs'} className={side === 'runs' ? 'on' : ''} onClick={() => setSide('runs')}>
            Runs <span className="count">{R.runs.length}</span></button>
        </div>
        {side === 'setup' && (
          <div className="side-body">
            <section>
              <h3>Images</h3>
              <label>Dataset
                <select value={String(cfg.dataset ?? '')} onChange={(e) => setCfg({ ...cfg, dataset: e.target.value })}>
                  {datasets.length === 0 && <option value="">None yet</option>}
                  {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              </label>
              {datasets.length === 0 && <p className="muted small">Add an image dataset under Data first.</p>}
            </section>
            <section>
              <h3>Model</h3>
              <div className="seg">
                {Object.entries(VARIANTS).map(([k, v]) => (
                  <button key={k} className={variant === k ? 'on' : ''} onClick={() => setCfg({ ...cfg, variant: k })}>{v.name}</button>
                ))}
              </div>
              <p className="muted small">{VARIANTS[variant]?.help}</p>
              {props && <SchemaForm props={props} values={cfg} onChange={setCfg} only={BASIC} />}
              <p className="muted small">With 2 dimensions the map is the space itself. With more, you see its first two.</p>
              {props && (
                <details className="more">
                  <summary>More settings</summary>
                  <label>Hidden layers<input value={hiddenText} onChange={(e) => setHiddenText(e.target.value)} /></label>
                  <SchemaForm props={props} values={cfg} onChange={setCfg} omit={BASIC} />
                </details>
              )}
            </section>
          </div>
        )}
        {side === 'runs' && (
          <div className="side-body runs">
            {R.runs.length === 0 && <p className="muted small">No runs yet.</p>}
            <ul>
              {R.runs.map((r) => (
                <li key={r.id} className={r.id === R.selected ? 'active' : ''} onClick={() => open(r.id)} {...asButton} aria-current={(r.id === R.selected) || undefined}>
                  <span className={`dot ${r.status}`} aria-hidden />
                  <span className="grow">{dsName(r.config.dataset)} · {kind(r)}, {String(r.config.latent)} dimensions</span>
                  {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                  <span className="muted small right">{r.status}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        <div className="side-foot">
          {R.error && <p className="error small">{R.error}</p>}
          <button className="primary wide" onClick={start} disabled={R.blocked || !cfg.dataset}>Train</button>
        </div>
      </aside>

      <section className="bench-main">
        {R.notice && <div className="notice-line" role="status">{R.notice}</div>}
        {!run && (
          <div className="empty-state">
            <h2>Squeeze images onto a map</h2>
            <p>An autoencoder squeezes each image into a couple of numbers and rebuilds it from them. Those numbers place every
              image on a map, where similar images end up together. Train one, then move the mouse over the map to see what each
              point turns back into. Digit and clothing datasets give the clearest maps.</p>
            {R.runs.length > 0 && <p className="muted">Or open one of your {R.runs.length} earlier runs from the Runs tab.</p>}
          </div>
        )}
        {run && (
          <>
            <div className="run-head">
              <div>
                <h2>{kind(run)} <code>{run.id.slice(0, 6)}</code><span className={`pill ${run.status}`}>{run.status}</span></h2>
                <p className="muted small">{dsName(run.config.dataset)} · {String(run.config.latent)} dimensions · {run.device}</p>
              </div>
              <div className="spacer" />
              {ACTIVE.has(run.status) && <button className="small danger" onClick={() => api.control(run.id, 'stop')}>Stop</button>}
              <RunActions run={run} onDeleted={() => { void open(null); R.refreshRuns() }} />
            </div>
            {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? R.error ?? 'failed')}</div>}
            <div className="view-tabs" role="tablist">
              {([['map', 'The map'], ['progress', 'Progress']] as const).map(([k, label]) => (
                <button key={k} role="tab" aria-selected={view === k} className={view === k ? 'on' : ''} onClick={() => setView(k)}>{label}</button>
              ))}
            </div>

            {view === 'map' && (
              <div className="card">
                <div className="latent-pair">
                  <figure>
                    <h4>Where each image lands</h4>
                    <p className="card-sub">One dot per validation image, colored by its class{Number(run.config.latent) > 2 ? ', on the first 2 of its dimensions' : ''}.
                      Move the mouse over the map to see what that point decodes to.</p>
                    {latent ? <LatentMap msg={latent} runId={done ? run.id : null} manifold={manifold} /> : <p className="muted">Waiting for the first map…</p>}
                  </figure>
                  <figure>
                    <h4>What each part of the map turns into</h4>
                    <p className="card-sub">The same area as the map, cut into a grid, with the image each square decodes to. Watch one class
                      melt into the next as you move across.</p>
                    {manifold ? <ManifoldGrid msg={manifold} /> : <p className="muted">Waiting…</p>}
                  </figure>
                </div>
              </div>
            )}

            {view === 'progress' && (
              <>
                {R.series.length > 0
                  ? <ChartPair titles={['Reconstruction error (lower is better)', 'Tidiness of the map (KL)']}
                    series={R.series} data={R.cols.current} version={R.version} xLabel="step" />
                  : <div className="card muted">{ACTIVE.has(run.status) ? 'Waiting for the first epoch…' : 'No curves were recorded for this run.'}</div>}
                <p className="muted small chart-note">Reconstruction error is how far the rebuilt images are from the originals. KL measures how
                  far the map is from a tidy round cloud. A VAE trades a little of the first for the second.</p>
                {recon && (
                  <div className="card"><h3 className="card-title">Originals and their reconstructions</h3>
                    <p className="card-sub">Top row: validation images. Bottom row: what the model rebuilds from just {String(run.config.latent)} numbers.</p>
                    <div className="recon">
                      {recon.orig.map((o, i) => (
                        <div key={i}><Pixels b64={o} h={recon.shape[0]} w={recon.shape[1]} c={recon.shape[2]} size={76} />
                          <Pixels b64={recon.rec[i]} h={recon.shape[0]} w={recon.shape[1]} c={recon.shape[2]} size={76} /></div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </>
        )}
      </section>
    </div>
  )
}

function LatentMap({ msg, runId, manifold }: { msg: LatentMsg; runId: string | null; manifold: ManifoldMsg | null }) {
  const T = useTheme()
  const ref = useRef<HTMLCanvasElement>(null)
  const [wrap, width] = useWidth<HTMLDivElement>()
  const S = Math.max(240, Math.min(460, width))
  const [hover, setHover] = useState<{ z: number[]; img: string | null; shape: number[] } | null>(null)
  const busy = useRef(false)
  // view range: the area of the decoded grid when there is one, so both pictures line up square by square;
  // otherwise the data plus a margin, so you can also explore outside it
  const [x0, x1, y0, y1] = useMemo(() => {
    if (manifold) return [manifold.x[0], manifold.x[1], manifold.y[0], manifold.y[1]]
    const ax = [Math.min(...msg.x), Math.max(...msg.x)], ay = [Math.min(...msg.y), Math.max(...msg.y)]
    const mx = (ax[1] - ax[0]) * 0.1 || 1, my = (ay[1] - ay[0]) * 0.1 || 1
    return [ax[0] - mx, ax[1] + mx, ay[0] - my, ay[1] + my]
  }, [msg, manifold])
  const outside = msg.x.filter((x, i) => x < x0 || x > x1 || msg.y[i] < y0 || msg.y[i] > y1).length
  const sx = (v: number) => ((v - x0) / (x1 - x0)) * S, sy = (v: number) => S - ((v - y0) / (y1 - y0)) * S
  useEffect(() => {
    const cv = ref.current
    if (!cv) return
    const dpr = window.devicePixelRatio || 1
    cv.width = Math.round(S * dpr); cv.height = Math.round(S * dpr)
    const ctx = cv.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = col('canvas'); ctx.fillRect(0, 0, S, S)
    for (let i = 0; i < msg.x.length; i++) {
      const [r, g, b] = classColor(msg.label[i])
      ctx.fillStyle = `rgba(${r},${g},${b},0.85)`
      ctx.beginPath(); ctx.arc(sx(msg.x[i]), sy(msg.y[i]), 3, 0, Math.PI * 2); ctx.fill()
    }
    if (hover) {
      ctx.strokeStyle = col('text'); ctx.lineWidth = 2
      ctx.beginPath(); ctx.arc(sx(hover.z[0]), sy(hover.z[1]), 9, 0, Math.PI * 2); ctx.stroke()
    }
  }, [T, msg, hover, S]) // eslint-disable-line react-hooks/exhaustive-deps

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
    <div className="latent" ref={wrap}>
      <canvas ref={ref} style={{ width: S, height: S, cursor: 'crosshair' }} role="img"
        aria-label="The latent space: each dot is an image placed by the encoder, colored by class. Hover to decode a point" onMouseMove={move} onMouseLeave={() => setHover(null)} />
      <div className="legend">
        {(msg.classes ?? []).slice(0, 10).map((c, k) => { const [r, g, b] = classColor(k); return <span key={k}><i style={{ background: `rgb(${r},${g},${b})` }} />{c}</span> })}
      </div>
      {outside > 0 && <p className="muted small">{outside} of {msg.x.length} images land outside this area.</p>}
      <div className="latent-preview">
        {hover?.img ? <Pixels b64={hover.img} h={hover.shape[0]} w={hover.shape[1]} c={hover.shape[2]} size={96} />
          : <div className="placeholder" />}
        <p className="muted small">{hover ? 'The image the model builds from the point under the mouse. Try the empty areas too: it invents something there.'
          : 'Hover the map to decode a point.'}</p>
      </div>
    </div>
  )
}

function ManifoldGrid({ msg }: { msg: ManifoldMsg }) {
  const [wrap, width] = useWidth<HTMLDivElement>()
  const S = Math.max(240, Math.min(460, width))
  const size = Math.floor((S - (msg.grid - 1)) / msg.grid)
  return (
    <div ref={wrap}><div className="manifold" style={{ gridTemplateColumns: `repeat(${msg.grid}, ${size}px)` }}>
      {msg.tiles.map((t, i) => <Pixels key={i} b64={t} h={msg.shape[0]} w={msg.shape[1]} c={msg.shape[2]} size={size} />)}
    </div></div>
  )
}
