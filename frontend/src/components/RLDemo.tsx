import { useEffect, useMemo, useRef, useState } from 'react'
import { api, type JsonSchemaProp, type User } from '../api'
import { useOpenRun } from '../nav'
import { describeError } from '../pages/Nets'
import { ACTIVE, useRuns } from '../useRun'
import { ChartPair, type Series } from './LiveChart'
import { RunActions } from './RunActions'
import { SchemaForm, schemaDefaults } from './SchemaForm'
import { col, colA, useTheme } from '../theme'
import { asButton } from '../a11y'

/* ---------------------------------------------------------------------------------------------- types */
interface Frame { s: any; a: number; out: number[]; acts: number[][]; obs: number[]; v?: number; r: number }
interface Episode {
  env: string; algo: string; meta: any; actions: string[]; features: string[]; out_kind: 'q' | 'prob' | 'logits'
  step: number; frames: Frame[]; total: number; length: number; truncated: boolean
}
interface Population { generation: number; fitness: number[]; elites: number; history: [number, number, number][] }

const ENVS = [
  { key: 'pendulo', name: 'Cart and pole', help: 'Push the cart left or right to keep the pole up. +1 for every step it stays up, 500 at most.' },
  { key: 'serpiente', name: 'Snake', help: 'Eat the food (+10) without hitting a wall or itself (−10). It grows as it eats.' },
  { key: 'atrapa', name: 'Catch', help: 'Move the basket. Fruit is +1, a rock is −1. A small game made for this lab.' },
]
const ALGOS: Record<string, { name: string; help: string; tag: string }> = {
  dqn: { name: 'DQN', tag: '(DQN)', help: 'Learns a value Q for each action in each state and picks the highest. With probability ε it tries a random action instead.' },
  ppo: { name: 'PPO', tag: '(PPO)', help: 'Learns the probability of each action directly (the policy), plus a critic that estimates what each state is worth.' },
  neuro: { name: 'Neuroevolution', tag: '(neuroevolution)', help: 'No gradients. A population of networks plays, the best survive, and they are copied with small mutations.' },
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
    key: k, label: { episode_return: 'points per game', best: 'best', mean: 'average', worst: 'worst', epsilon: 'share of random moves', entropy: 'entropy' }[k] ?? k,
    color: COLORS[k] ?? col('c6'), scale: k === 'epsilon' || k === 'entropy' ? 'y2' : undefined,
  }))
}

// runs recorded before the English pass have Spanish names in their saved replays
const OLD_NAMES: Record<string, string> = {
  izquierda: 'left', derecha: 'right', quieto: 'stay', seguir: 'straight', 'girar izq.': 'turn left', 'girar der.': 'turn right',
  'peligro al frente': 'danger ahead', 'peligro a la izq.': 'danger left', 'peligro a la der.': 'danger right',
  'canasta x': 'basket position',
}
function plain(name: string): string {
  if (OLD_NAMES[name]) return OLD_NAMES[name]
  let m = /^va (.)$/.exec(name)
  if (m) return `moving ${m[1]}`
  m = /^comida (.)$/.exec(name)
  if (m) return `food ${m[1]}`
  m = /^(dx|altura|tipo) (\d)$/.exec(name)
  if (m) return `item ${m[2]} ${{ dx: 'sideways', altura: 'height', tipo: 'fruit or rock' }[m[1]]}`
  return name
}

// the first screen of the form; everything else waits under "More settings"
const BASIC: Record<string, string[]> = { dqn: ['steps', 'lr'], ppo: ['steps', 'lr'], neuro: ['generations', 'population'] }

/* ---------------------------------------------------------------------------------------------- page */
export function RLDemo({ user }: { user: User }) {
  const channels = useMemo(() => ['episode', 'population'], [])
  const R = useRuns(['rl'], channels, seriesFor)
  useOpenRun(['rl'], (id) => { void open(id) })
  const [schema, setSchema] = useState<Record<string, JsonSchemaProp> | null>(null)
  const [cfg, setCfg] = useState<Record<string, unknown>>({})
  const [hiddenText, setHiddenText] = useState('64, 64')
  const [side, setSide] = useState<'setup' | 'runs'>('setup')
  const [view, setView] = useState<'game' | 'progress' | 'results'>('game')

  useEffect(() => {
    api.catalog().then((c) => {
      const p = c.rl.schema.properties
      setSchema(p)
      setCfg({ ...schemaDefaults(p), env: 'pendulo', algo: 'dqn', ...PRESETS.pendulo.dqn })
    }).catch(() => {})
  }, [])

  function open(id: string | null) { setView('game'); return R.select(id) }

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
  }).map(([k, p]) => [k, { ...p, description: (p.description ?? '').replace(/ \((DQN|PPO|DQN \/ PPO|neuroevolution)\)$/, '') }])) : null

  async function start() {
    const hidden = hiddenText.split(/[\s,;]+/).map(Number).filter((n) => Number.isInteger(n) && n > 0)
    try {
      await R.start('rl', { ...cfg, hidden })
      setView('game')
    } catch (e) { R.setError(describeError(e)) }
  }

  const ep: Episode | null = R.live.episode ?? null
  const pop: Population | null = R.live.population ?? null
  const run = R.run
  const envName = (k: unknown) => ENVS.find((e) => e.key === k)?.name ?? String(k)
  const basic = BASIC[algo]
  return (
    <div className="bench">
      <aside className="bench-side">
        <div className="side-tabs" role="tablist">
          <button role="tab" aria-selected={side === 'setup'} className={side === 'setup' ? 'on' : ''} onClick={() => setSide('setup')}>Setup</button>
          <button role="tab" aria-selected={side === 'runs'} className={side === 'runs' ? 'on' : ''} onClick={() => setSide('runs')}>
            Agents <span className="count">{R.runs.length}</span></button>
        </div>

        {side === 'setup' && (
          <div className="side-body">
            <section>
              <h3>Game</h3>
              <div className="seg">
                {ENVS.map((e) => <button key={e.key} className={cfg.env === e.key ? 'on' : ''} onClick={() => pick(e.key, algo)}>{e.name}</button>)}
              </div>
              <p className="muted small">{ENVS.find((e) => e.key === cfg.env)?.help}</p>
            </section>
            <section>
              <h3>How it learns</h3>
              <div className="seg">
                {Object.entries(ALGOS).map(([k, a]) => <button key={k} className={algo === k ? 'on' : ''} onClick={() => pick(String(cfg.env), k)}>{a.name}</button>)}
              </div>
              <p className="muted small">{ALGOS[algo].help}</p>
            </section>
            <section>
              <h3>Training</h3>
              <label>Hidden layers
                <input value={hiddenText} onChange={(e) => setHiddenText(e.target.value)} placeholder="64, 64" />
              </label>
              {props && <SchemaForm props={props} values={cfg} onChange={setCfg} only={basic} />}
              {props && (
                <details className="more">
                  <summary>More settings</summary>
                  <SchemaForm props={props} values={cfg} onChange={setCfg} omit={basic} />
                </details>
              )}
            </section>
          </div>
        )}

        {side === 'runs' && (
          <div className="side-body runs">
            {R.runs.length === 0 && <p className="muted small">No agents yet.</p>}
            <ul>
              {R.runs.map((r) => (
                <li key={r.id} className={r.id === R.selected ? 'active' : ''} onClick={() => open(r.id)} {...asButton} aria-current={(r.id === R.selected) || undefined}>
                  <span className={`dot ${r.status}`} aria-hidden />
                  <span className="grow">{envName(r.config.env)} · {ALGOS[String(r.config.algo)]?.name}</span>
                  {user.role === 'admin' && r.owner && r.owner !== user.username && <span className="tag">{r.owner}</span>}
                  <span className="muted small right">{r.summary?.eval_return !== undefined ? `${Number(r.summary.eval_return).toFixed(0)} points` : r.status}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="side-foot">
          <p className="muted small">Trains on the CPU with 2 threads and leaves the GPU free.</p>
          {R.error && <p className="error small">{R.error}</p>}
          <button className="primary wide" onClick={start} disabled={R.blocked} title={R.blocked ? R.avail?.message ?? '' : ''}>Train agent</button>
        </div>
      </aside>

      <section className="bench-main">
        {R.blocked && <div className="notice-line" role="status">{R.avail?.message ?? 'The lab is not available right now'}</div>}
        {!run && (
          <div className="empty-state">
            <h2>Teach an agent to play</h2>
            <p>Pick a game and a way of learning, then press Train agent. Nobody tells it the rules: it only gets points for
              good moves and loses them for bad ones. You can watch it play while it learns.</p>
            {R.runs.length > 0 && <p className="muted">Or open one of your {R.runs.length} earlier agents from the Agents tab.</p>}
          </div>
        )}
        {run && (
          <>
            <div className="run-head">
              <div>
                <h2>{envName(run.config.env)}, {ALGOS[String(run.config.algo)]?.name} <code>{run.id.slice(0, 6)}</code>
                  <span className={`pill ${run.status}`}>{run.status}</span></h2>
                <p className="muted small">{((run.config.hidden as number[] | undefined) ?? []).join(', ')} neurons per hidden layer
                  {run.summary?.eval_return !== undefined ? ` · ${Number(run.summary.eval_return).toFixed(1)} points on average at the end` : ''}</p>
              </div>
              <div className="spacer" />
              {ACTIVE.has(run.status) && <>
                {run.status === 'paused'
                  ? <button className="small" onClick={() => api.control(run.id, 'resume')}>Resume</button>
                  : <button className="small ghost" onClick={() => api.control(run.id, 'pause')}>Pause</button>}
                <button className="small danger" onClick={() => api.control(run.id, 'stop')}>Stop</button>
              </>}
              <RunActions run={run} onDeleted={() => { void open(null); R.refreshRuns() }} />
            </div>
            {run.status === 'failed' && <div className="card error">{String(run.summary?.error ?? R.error ?? 'failed')}</div>}

            <div className="view-tabs" role="tablist">
              {([['game', 'Watch it play'], ['progress', 'Progress'], ['results', 'Results']] as const).map(([k, label]) => (
                <button key={k} role="tab" aria-selected={view === k} className={view === k ? 'on' : ''} onClick={() => setView(k)}>{label}</button>
              ))}
            </div>

            {view === 'game' && (ep ? <Replay ep={ep} live={ACTIVE.has(run.status)} />
              : <div className="card muted">{ACTIVE.has(run.status) ? 'The first game shows up a few seconds after training starts.' : 'This agent has no saved game.'}</div>)}

            {view === 'progress' && (
              <>
                {R.series.length > 0
                  ? <ChartPair titles={[run.config.algo === 'neuro' ? 'Score per generation' : 'Points per game (moving average)',
                    run.config.algo === 'ppo' ? 'How unsure its choices are (entropy)' : 'Share of random moves (ε)']}
                    series={R.series} data={R.cols.current} version={R.version} xLabel={run.config.algo === 'neuro' ? 'generation' : 'step'} />
                  : <div className="card muted">{ACTIVE.has(run.status) ? 'Waiting for the first games…' : 'No curves were recorded for this agent.'}</div>}
                {run.config.algo === 'dqn' && R.series.length > 0 && (
                  <p className="muted small chart-note">At first it moves at random to discover what gives points. The share of random moves
                    falls over time and it relies more and more on what it learned.</p>
                )}
                {pop && (
                  <div className="card"><h3 className="card-title">Population <span className="muted">generation {pop.generation}</span></h3>
                    <p className="card-sub">Each bar is one network and its score, best first. The green ones are the elites, copied
                      unchanged into the next generation. The rest are replaced by mutated copies of the best.</p>
                    <PopulationView pop={pop} /></div>
                )}
              </>
            )}

            {view === 'results' && (R.report ? (
              <div className="card">
                <h3 className="card-title">Evaluation</h3>
                <div className="eval">
                  <dl className="facts">
                    <div><dt>Average score</dt><dd>{Number(R.report.eval_mean).toFixed(1)} points</dd></div>
                    <div><dt>Typical spread</dt><dd>± {Number(R.report.eval_std).toFixed(1)}</dd></div>
                    <div><dt>Training time</dt><dd>{R.report.seconds} s</dd></div>
                  </dl>
                  <section className="eval-section">
                    <h4>Ten new games</h4>
                    <p className="eval-note">The finished agent plays 10 games it has never seen, with no random moves.</p>
                    <GameScores scores={R.report.eval_returns} />
                  </section>
                </div>
              </div>
            ) : <div className="card muted">{ACTIVE.has(run.status) ? 'Results appear when training finishes.' : 'This agent has no evaluation.'}</div>)}
          </>
        )}
      </section>
    </div>
  )
}

function GameScores({ scores }: { scores: number[] }) {
  const max = Math.max(1e-6, ...scores.map(Math.abs))
  return (
    <div className="game-scores">
      {scores.map((v, i) => (
        <figure key={i}>
          <span className="gs-val">{v.toFixed(0)}</span>
          <span className="gs-bar"><i style={{ height: `${Math.max(2, (100 * Math.max(0, v)) / max)}%` }} /></span>
          <figcaption>Game {i + 1}</figcaption>
        </figure>
      ))}
    </div>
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
  const outTitle = { q: 'What it expects from each move', prob: 'How likely it is to pick each move', logits: 'Its score for each move' }[ep.out_kind]
  const outSub = {
    q: 'The points it expects to collect from here on if it makes that move. It picks the highest.',
    prob: 'It picks a move with these odds.',
    logits: 'It picks the highest.',
  }[ep.out_kind]
  return (
    <div className="card replay">
      <h3 className="card-title">Latest game</h3>
      <p className="card-sub">The agent as it was at training step {ep.step.toLocaleString()} plays a fresh game with no random moves. It
        lasted {ep.length} frames and scored {ep.total.toFixed(0)} points{ep.truncated ? ' before the time limit cut it short' : ''}.</p>
      <div className="replay-grid">
        <div className="replay-game">
          <GameCanvas env={ep.env} meta={ep.meta} s={f.s} />
          <div className="replay-controls">
            <button className="small" onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button>
            <input type="range" aria-label="Frame" min={0} max={ep.frames.length - 1} value={i}
              onChange={(e) => { setI(Number(e.target.value)); setPlaying(false) }} />
            <label className="inline small">Speed
              <select className="auto" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                {[0.25, 0.5, 1, 2, 4].map((s) => <option key={s} value={s}>×{s}</option>)}
              </select>
            </label>
          </div>
          <p className="muted small">Frame {i + 1} of {ep.frames.length}, {score.toFixed(0)} points so far</p>
        </div>
        <div className="rl-brain">
          <section>
            <h4>What it senses</h4>
            <div className="obs">
              {ep.features.map((name, k) => (
                <div key={k}><span className="obs-name">{plain(name)}</span><Bar v={f.obs[k] ?? 0} max={1} /></div>
              ))}
            </div>
          </section>
          {f.acts.map((layer, li) => (
            <section key={li}>
              <h4>Hidden layer {li + 1} <span className="muted">{layer.length >= 32 ? `the first 32 of its neurons` : `${layer.length} neurons`}</span></h4>
              <Neurons values={layer} />
            </section>
          ))}
          <section>
            <h4>{outTitle}</h4>
            <p className="card-sub">{outSub}</p>
            <div className="actions">
              {ep.actions.map((name, k) => (
                <div key={k} className={k === f.a ? 'on' : ''}>
                  <span className="act-name">{plain(name)}</span>
                  <Bar v={f.out[k]} max={ep.out_kind === 'prob' ? 1 : Math.max(1e-6, ...f.out.map(Math.abs))} />
                  <span className="act-val">{ep.out_kind === 'prob' ? `${(100 * f.out[k]).toFixed(0)}%` : f.out[k].toFixed(2)}</span>
                  {k === f.a && <span className="act-pick">chosen</span>}
                </div>
              ))}
            </div>
          </section>
          <p className="muted small rl-key"><span className="sbar-key" style={{ background: col('c2') }} /> positive <span className="sbar-key gap" style={{ background: col('c1') }} /> negative.
            Each bar grows from the middle line.</p>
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
        return <span key={k} title={v.toFixed(3)} style={{ background: t >= 0 ? colA(2, Math.abs(t)) : colA(1, Math.abs(t)) }} />
      })}
    </div>
  )
}

function GameCanvas({ env, meta, s }: { env: string; meta: any; s: any }) {
  const T = useTheme()
  const ref = useRef<HTMLCanvasElement>(null)
  const W = 480, H = 360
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
      ctx.fillStyle = col('text'); ctx.font = '15px ui-monospace, monospace'; ctx.fillText(`food eaten: ${s.score}`, 10, 20)
    } else {
      const c = Math.floor(Math.min(W / meta.w, H / meta.h)), ox = (W - c * meta.w) / 2, oy = (H - c * meta.h) / 2
      ctx.strokeStyle = col('border'); ctx.strokeRect(ox, oy, c * meta.w, c * meta.h)
      for (const [x, y, k] of s.items) {
        ctx.fillStyle = k > 0 ? col('c3') : col('axis')
        if (k > 0) { ctx.beginPath(); ctx.arc(ox + x * c + c / 2, oy + y * c + c / 2, c / 2.8, 0, Math.PI * 2); ctx.fill() } else ctx.fillRect(ox + x * c + c * 0.2, oy + y * c + c * 0.2, c * 0.6, c * 0.6)
      }
      ctx.fillStyle = col('c4'); ctx.fillRect(ox + s.x * c + 2, oy + (meta.h - 1) * c + c * 0.35, c - 4, c * 0.5)
      ctx.fillStyle = col('text'); ctx.font = '15px ui-monospace, monospace'; ctx.fillText(`points: ${s.score}`, 10, 20)
    }
  }, [T, env, meta, s])
  return <canvas ref={ref} width={W} height={H} className="game" role="img" aria-label={`The game board, ${s.score} points so far`} />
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
