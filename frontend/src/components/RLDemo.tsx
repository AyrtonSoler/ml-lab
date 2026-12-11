import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type JsonSchemaProp, type User } from '../api'
import { useOpenRun } from '../nav'
import { describeError } from '../pages/Nets'
import { ACTIVE, useRuns } from '../useRun'
import { LiveChart, type Series } from './LiveChart'
import { RunActions } from './RunActions'
import { SchemaForm, schemaDefaults } from './SchemaForm'
import { col, colA, useTheme } from '../theme'

/* ---------------------------------------------------------------------------------------------- types */
interface Frame { s: any; a: number; out: number[]; acts: number[][]; obs: number[]; v?: number; r: number }
interface Episode {
  env: string; algo: string; meta: any; actions: string[]; features: string[]; out_kind: 'q' | 'prob' | 'logits'
  step: number; frames: Frame[]; total: number; length: number; truncated: boolean
}
interface Population { generation: number; fitness: number[]; elites: number; history: [number, number, number][] }

const ENVS = [
  { key: 'pendulo', name: 'Carro y péndulo', help: 'Empuja el carro a izquierda o derecha para que el palo no se caiga. +1 por cada instante en pie (máx. 500).' },
  { key: 'serpiente', name: 'Serpiente', help: 'Come la comida (+10) sin chocar con las paredes ni consigo misma (−10). Crece al comer.' },
  { key: 'atrapa', name: 'Atrapa', help: 'Mueve la canasta: fruta +1, piedra −1. Juego propio del laboratorio.' },
]
const ALGOS: Record<string, { name: string; help: string; tag: string }> = {
  dqn: { name: 'DQN', tag: '(DQN)', help: 'Aprende el valor Q de cada acción en cada estado y elige la de mayor valor. Explora al azar con probabilidad ε.' },
  ppo: { name: 'PPO', tag: '(PPO)', help: 'Aprende directamente las probabilidades de cada acción (política) y un crítico que estima cuánto vale cada estado.' },
  neuro: { name: 'Neuroevolución', tag: '(neuroevolución)', help: 'Sin gradientes: una población de redes juega, las mejores sobreviven y se copian con mutaciones.' },
}
// what tends to work for each game and algorithm (the forms stay editable)
const PRESETS: Record<string, Record<string, Record<string, unknown>>> = {
  pendulo: { dqn: { steps: 80000, hidden: [64, 64], lr: 0.001 }, ppo: { steps: 80000, lr: 0.0003 }, neuro: { generations: 20, hidden: [16], population: 50 } },
  serpiente: { dqn: { steps: 120000, hidden: [128], lr: 0.001 }, ppo: { steps: 200000, lr: 0.0005 }, neuro: { generations: 60, hidden: [32], population: 80, episodes: 3 } },
  atrapa: { dqn: { steps: 60000, hidden: [64, 64], lr: 0.001 }, ppo: { steps: 300000, lr: 0.0005 }, neuro: { generations: 60, hidden: [32], population: 60, episodes: 2 } },
}
const COMMON = ['steps', 'lr', 'gamma', 'activation', 'batch_size']
const HIDE = new Set(['env', 'algo', 'hidden', 'seed', 'threads', 'replay_every'])
const COLORS: Record<string, string> = { episode_return: 'c3', best: 'c3', mean: 'c4', worst: 'c8', loss: 'c8', value_loss: 'c2', epsilon: 'c7', entropy: 'c7' }

function seriesFor(keys: string[]): Series[] {
  const show = ['episode_return', 'best', 'mean', 'worst', 'epsilon', 'entropy']
  return keys.filter((k) => show.includes(k)).map((k) => ({
    key: k, label: { episode_return: 'recompensa por partida', best: 'mejor', mean: 'promedio', worst: 'peor', epsilon: 'ε (exploración)', entropy: 'entropía' }[k] ?? k,
    color: COLORS[k] ?? col('c6'), scale: k === 'epsilon' || k === 'entropy' ? 'y2' : undefined,
  }))
}

/* ---------------------------------------------------------------------------------------------- page */
export function RLDemo({ user }: { user: User }) {
  const channels = useMemo(() => ['episode', 'population'], [])
  const R = useRuns(['rl'], channels, seriesFor)
  useOpenRun(['rl'], (id) => { void R.select(id) })
  const [schema, setSchema] = useState<Record<string, JsonSchemaProp> | null>(null)
  const [cfg, setCfg] = useState<Record<string, unknown>>({})
  const [hiddenText, setHiddenText] = useState('64, 64')

  useEffect(() => {
    api.catalog().then((c) => {
      const p = c.rl.schema.properties
      setSchema(p)
      setCfg({ ...schemaDefaults(p), env: 'pendulo', algo: 'dqn', ...PRESETS.pendulo.dqn })
    }).catch(() => {})
  }, [])

  function pick(env: string, algo: string) {
    const p = PRESETS[env][algo]
    setCfg((c) => ({ ...c, env, algo, ...p }))
    if (p.hidden) setHiddenText((p.hidden as number[]).join(', '))
  }

  const algo = String(cfg.algo ?? 'dqn')
  const props = schema ? Object.fromEntries(Object.entries(schema).filter(([k, p]) => {
    if (HIDE.has(k)) return false
    const d = p.description ?? ''
    const own = Object.values(ALGOS).find((a) => d.endsWith(a.tag))
    if (own) return own === ALGOS[algo]
    return algo !== 'neuro' || !COMMON.includes(k) || k === 'activation'
  })) : null

  async function start() {
    const hidden = hiddenText.split(/[\s,;]+/).map(Number).filter((n) => Number.isInteger(n) && n > 0)
    try {
      await R.start('rl', { ...cfg, hidden })
    } catch (e) { R.setError(describeError(e)) }
  }

  const ep: Episode | null = R.live.episode ?? null
  const pop: Population | null = R.live.population ?? null
  const run = R.run
  return (
    <main>
      <aside className="nets-aside">
        <section className="card">
          <h2>Juego</h2>
          <div className="seg">
            {ENVS.map((e) => <button key={e.key} className={cfg.env === e.key ? 'on' : ''} onClick={() => pick(e.key, algo)}>{e.name}</button>)}
          </div>
          <p className="muted small">{ENVS.find((e) => e.key === cfg.env)?.help}</p>
          <h2>Algoritmo</h2>
          <div className="seg">
            {Object.entries(ALGOS).map(([k, a]) => <button key={k} className={algo === k ? 'on' : ''} onClick={() => pick(String(cfg.env), k)}>{a.name}</button>)}
          </div>
          <p className="muted small">{ALGOS[algo].help}</p>
          <label>Capas ocultas de la red (neuronas por capa)
            <input value={hiddenText} onChange={(e) => setHiddenText(e.target.value)} placeholder="64, 64" />
          </label>
          {props && <SchemaForm props={props} values={cfg} onChange={setCfg} />}
          <p className="muted small">Corre en el procesador con 2 hilos: no usa la GPU.</p>
          {R.error && <p className="error">{R.error}</p>}
          <button onClick={start} disabled={R.blocked} title={R.blocked ? R.avail?.message ?? '' : ''}>▶ Entrenar agente</button>
        </section>
        <section className="card runs">
          <h2>Agentes</h2>
          {R.runs.length === 0 && <p className="muted small">Aún no hay agentes.</p>}
          <ul>
            {R.runs.map((r) => (
              <li key={r.id} className={r.id === R.selected ? 'active' : ''} onClick={() => R.select(r.id)}>
                <span className={`dot ${r.status}`} />
                <code>{r.id.slice(0, 6)}</code>
                <span>{ENVS.find((e) => e.key === r.config.env)?.name} · {ALGOS[String(r.config.algo)]?.name}</span>
                {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                <span className="muted small right">{r.summary?.eval_return !== undefined ? `${Number(r.summary.eval_return).toFixed(1)} pts` : r.status}</span>
              </li>
            ))}
          </ul>
        </section>
      </aside>
      <section className="live">
        {R.blocked && <div className="banner warn inline">⚠ {R.avail?.message ?? 'El laboratorio no está disponible en este momento'}</div>}
        {!run && <div className="empty muted">Elige un juego y un algoritmo y entrena un agente: lo verás jugar mientras aprende.</div>}
        {run && (
          <>
            <div className="card toolbar">
              <strong>{ENVS.find((e) => e.key === run.config.env)?.name} · {ALGOS[String(run.config.algo)]?.name}</strong>
              <span className={`pill ${run.status}`}>{run.status}</span>
              <div className="spacer" />
              {ACTIVE.has(run.status) && <>
                {run.status === 'paused'
                  ? <button className="small" onClick={() => api.control(run.id, 'resume')}>▶ Reanudar</button>
                  : <button className="small" onClick={() => api.control(run.id, 'pause')}>⏸ Pausar</button>}
                <button className="small danger" onClick={() => api.control(run.id, 'stop')}>■ Detener</button>
              </>}
              <RunActions run={run} onDeleted={() => { R.select(null); R.refreshRuns() }} />
            </div>
            {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? R.error ?? 'falló')}</div>}
            {R.series.length > 0 && <div className="card"><LiveChart title={run.config.algo === 'neuro' ? 'Puntaje por generación' : 'Recompensa por partida (promedio de las últimas)'}
              series={R.series} data={R.cols.current} version={R.version} /></div>}
            {ep ? <Replay ep={ep} live={ACTIVE.has(run.status)} /> : <div className="card muted small">Esperando la primera partida…</div>}
            {pop && <div className="card"><h3>Población <span className="muted small">— generación {pop.generation}: puntaje de cada individuo, de mejor a peor; en verde la élite que pasa intacta</span></h3>
              <PopulationView pop={pop} /></div>}
            {R.report && (
              <div className="card"><h3>Evaluación</h3>
                <p className="small">10 partidas nuevas con la política final, sin explorar: <b>{R.report.eval_mean}</b> ± {R.report.eval_std} puntos
                  ({R.report.eval_returns.map((x: number) => x.toFixed(0)).join(', ')}) · {R.report.seconds} s de entrenamiento.</p>
              </div>
            )}
          </>
        )}
      </section>
    </main>
  )
}

/* ---------------------------------------------------------------------------------------------- replay */
function Replay({ ep, live }: { ep: Episode; live: boolean }) {
  const [i, setI] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [speed, setSpeed] = useState(1)
  useEffect(() => { setI(0); setPlaying(true) }, [ep])
  useEffect(() => {
    if (!playing) return
    const fps = ep.env === 'pendulo' ? 50 : 10
    const t = setInterval(() => setI((x) => {
      if (x + 1 >= ep.frames.length) { setPlaying(live); return live ? 0 : x }
      return x + 1
    }), 1000 / (fps * speed))
    return () => clearInterval(t)
  }, [playing, speed, ep, live])
  const f = ep.frames[Math.min(i, ep.frames.length - 1)]
  const score = ep.frames.slice(0, i + 1).reduce((s, x) => s + x.r, 0)
  const outLabel = { q: 'Valor Q de cada acción (lo que espera ganar)', prob: 'Probabilidad de cada acción', logits: 'Salida de la red por acción' }[ep.out_kind]
  return (
    <div className="card">
      <h3>La partida de ahora <span className="muted small">— política actual sin explorar · paso de entrenamiento {ep.step.toLocaleString()} · {ep.length} cuadros · {ep.total.toFixed(1)} puntos{ep.truncated ? ' (cortada)' : ''}</span></h3>
      <div className="row">
        <div>
          <GameCanvas env={ep.env} meta={ep.meta} s={f.s} />
          <div className="row-controls">
            <button className="small" onClick={() => setPlaying(!playing)}>{playing ? '⏸' : '▶'}</button>
            <input type="range" min={0} max={ep.frames.length - 1} value={i} onChange={(e) => { setI(Number(e.target.value)); setPlaying(false) }} style={{ width: 200 }} />
            <select className="auto" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
              {[0.25, 0.5, 1, 2, 4].map((s) => <option key={s} value={s}>×{s}</option>)}
            </select>
            <span className="muted small">cuadro {i + 1} · {score.toFixed(1)} pts</span>
          </div>
        </div>
        <div className="grow rl-brain">
          <h4>Lo que percibe</h4>
          <div className="obs">
            {ep.features.map((name, k) => (
              <div key={k}><span className="muted small">{name}</span><Bar v={f.obs[k] ?? 0} max={1} /></div>
            ))}
          </div>
          {f.acts.map((layer, li) => (
            <div key={li}>
              <h4>Capa oculta {li + 1} <span className="muted small">({layer.length} neuronas{layer.length >= 32 ? ', primeras 32' : ''})</span></h4>
              <Neurons values={layer} />
            </div>
          ))}
          <h4>{outLabel}{f.v !== undefined && <span className="muted small"> · {ep.out_kind === 'q' ? 'valor de este estado (el mayor Q)' : 'el crítico estima que este estado vale'}: {f.v.toFixed(2)}</span>}</h4>
          <div className="actions">
            {ep.actions.map((name, k) => (
              <div key={k} className={k === f.a ? 'on' : ''}>
                <span>{name}</span><Bar v={f.out[k]} max={ep.out_kind === 'prob' ? 1 : Math.max(1e-6, ...f.out.map(Math.abs))} />
                <span className="muted small">{ep.out_kind === 'prob' ? `${(100 * f.out[k]).toFixed(0)} %` : f.out[k].toFixed(2)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

function Bar({ v, max }: { v: number; max: number }) {
  const t = Math.max(-1, Math.min(1, v / (max || 1)))
  return <span className="sbar"><i style={{ left: t >= 0 ? '50%' : `${50 + 50 * t}%`, width: `${50 * Math.abs(t)}%`, background: t >= 0 ? col('c2') : col('c1') }} /></span>
}

function Neurons({ values }: { values: number[] }) {
  const max = Math.max(1e-6, ...values.map(Math.abs))
  return (
    <div className="neurons">
      {values.map((v, k) => {
        const t = v / max
        return <span key={k} title={v.toFixed(3)} style={{ background: t >= 0 ? colA(8, Math.abs(t)) : colA(1, Math.abs(t)) }} />
      })}
    </div>
  )
}

function GameCanvas({ env, meta, s }: { env: string; meta: any; s: any }) {
  const T = useTheme()
  const ref = useRef<HTMLCanvasElement>(null)
  const W = 360, H = 270
  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!
    ctx.fillStyle = col('canvas'); ctx.fillRect(0, 0, W, H)
    if (env === 'pendulo') {
      const sx = (x: number) => W / 2 + (x / meta.x_limit) * (W / 2 - 30)
      const y = H - 60
      ctx.strokeStyle = col('axis'); ctx.lineWidth = 2
      ctx.beginPath(); ctx.moveTo(sx(-meta.x_limit), y + 14); ctx.lineTo(sx(meta.x_limit), y + 14); ctx.stroke()
      ctx.fillStyle = col('c8')
      for (const lim of [-meta.x_limit, meta.x_limit]) ctx.fillRect(sx(lim) - 1, y - 10, 3, 28)
      const cx = sx(s.x)
      ctx.fillStyle = col('c1'); ctx.fillRect(cx - 26, y - 8, 52, 20)
      const len = 120
      const danger = Math.min(1, Math.abs(s.th) / meta.angle_limit)
      ctx.strokeStyle = `rgb(${250}, ${204 - 120 * danger}, ${21 + 50 * danger})`; ctx.lineWidth = 7; ctx.lineCap = 'round'
      ctx.beginPath(); ctx.moveTo(cx, y - 8); ctx.lineTo(cx + len * Math.sin(s.th), y - 8 - len * Math.cos(s.th)); ctx.stroke()
    } else if (env === 'serpiente') {
      const n = meta.n, c = Math.floor(Math.min(W, H) / n), ox = (W - c * n) / 2, oy = (H - c * n) / 2
      ctx.strokeStyle = col('border'); ctx.strokeRect(ox, oy, c * n, c * n)
      ctx.fillStyle = col('c5')
      ctx.beginPath(); ctx.arc(ox + s.food[0] * c + c / 2, oy + s.food[1] * c + c / 2, c / 2.6, 0, Math.PI * 2); ctx.fill()
      s.body.forEach((p: number[], k: number) => {
        ctx.fillStyle = k === 0 ? col('c3') : colA(3, 0.85 - 0.5 * (k / s.body.length))
        ctx.fillRect(ox + p[0] * c + 1, oy + p[1] * c + 1, c - 2, c - 2)
      })
      ctx.fillStyle = col('text'); ctx.font = '13px ui-monospace, monospace'; ctx.fillText(`comida: ${s.score}`, 8, 16)
    } else {
      const c = Math.floor(Math.min(W / meta.w, H / meta.h)), ox = (W - c * meta.w) / 2, oy = (H - c * meta.h) / 2
      ctx.strokeStyle = col('border'); ctx.strokeRect(ox, oy, c * meta.w, c * meta.h)
      for (const [x, y, k] of s.items) {
        ctx.fillStyle = k > 0 ? col('c3') : col('axis')
        if (k > 0) { ctx.beginPath(); ctx.arc(ox + x * c + c / 2, oy + y * c + c / 2, c / 2.8, 0, Math.PI * 2); ctx.fill() } else ctx.fillRect(ox + x * c + c * 0.2, oy + y * c + c * 0.2, c * 0.6, c * 0.6)
      }
      ctx.fillStyle = col('c4'); ctx.fillRect(ox + s.x * c + 2, oy + (meta.h - 1) * c + c * 0.35, c - 4, c * 0.5)
      ctx.fillStyle = col('text'); ctx.font = '13px ui-monospace, monospace'; ctx.fillText(`puntos: ${s.score}`, 8, 16)
    }
  }, [T, env, meta, s])
  return <canvas ref={ref} width={W} height={H} className="game" />
}

function PopulationView({ pop }: { pop: Population }) {
  const max = Math.max(1e-6, ...pop.fitness.map(Math.abs))
  return (
    <div className="population">
      {pop.fitness.map((f, k) => (
        <span key={k} title={`#${k + 1}: ${f}`} style={{ height: `${Math.max(2, (100 * Math.max(0, f)) / max)}%`, background: k < pop.elites ? col('c3') : col('axis') }} />
      ))}
    </div>
  )
}
