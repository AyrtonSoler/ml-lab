import { useEffect, useState } from 'react'
import { api, type Availability, type Run, type User } from '../api'
import { DescentArt, NetworkArt, PoleArt } from '../components/landing/Illustrations'
import { HeroNet } from '../components/landing/HeroNet'
import { go, openRun } from '../nav'

const KIND: Record<string, string> = {
  toy_mlp: '2D network', classic: 'Classic ML', nn: 'Neural network', nn_search: 'Hyperparameter search',
  seq: 'Sequence model', rl: 'Game agent', vae: 'Autoencoder',
}

/** The one number that says how a run went, when there is one. */
export function runScore(r: Run): string | null {
  const s = r.summary ?? {}
  const n = (k: string) => (typeof s[k] === 'number' ? (s[k] as number) : null)
  const acc = n('accuracy') ?? n('acc')
  if (acc !== null && acc <= 1) return `${(100 * acc).toFixed(1)}% accuracy`
  const r2 = n('r2') ?? n('test_r2')
  if (r2 !== null) return `R² ${r2.toFixed(2)}`
  const bpc = n('test_bpc') ?? n('val_bpc')
  if (bpc !== null) return `${bpc.toFixed(2)} bits/char`
  const ret = n('eval_return')
  if (ret !== null) return `score ${ret.toFixed(0)}`
  return null
}

export function runTitle(r: Run, algoNames: Record<string, string> = {}): string {
  const algo = (r.summary?.algo ?? r.config.algo) as string | undefined
  if (r.kind === 'classic' && algo) return algoNames[algo] ?? algo
  if (r.kind === 'rl') return `${KIND.rl} · ${String(r.config.env ?? '')}`
  return KIND[r.kind] ?? r.kind
}

function ago(t: number): string {
  const m = Math.round((Date.now() / 1000 - t) / 60)
  if (m < 1) return 'just now'
  if (m < 60) return `${m} min ago`
  const h = Math.round(m / 60)
  if (h < 24) return `${h} h ago`
  return new Date(t * 1000).toLocaleDateString()
}

export function Home({ user }: { user: User }) {
  const [runs, setRuns] = useState<Run[] | null>(null)
  const [avail, setAvail] = useState<Availability | null>(null)
  const [names, setNames] = useState<{ algos: Record<string, string>; data: Record<string, string> }>({ algos: {}, data: {} })

  useEffect(() => {
    Promise.all([api.classicAlgorithms().catch(() => []), api.datasets().catch(() => null)]).then(([algos, ds]) => setNames({
      algos: Object.fromEntries(algos.map((a) => [a.key, a.name])),
      data: Object.fromEntries([...(ds?.datasets ?? []).map((d) => [d.id, d.name]), ...(ds?.builtin ?? []).map((b) => [b.id, b.name])]),
    }))
    api.runs().then((r) => setRuns(r.filter((x) => x.owner_id === user.id).slice(0, 6))).catch(() => setRuns([]))
    api.availability().then(setAvail).catch(() => {})
  }, [user.id])

  return (
    <div className="home">
      <section className="hero">
        <div className="hero-text reveal">
          <h1>Watch models learn.</h1>
          <p>Train neural networks and classic models on this computer's GPU, and see what changes inside them at
            every step.</p>
          <div className="hero-actions">
            <a className="button primary" href="#/learn">Start with the basics</a>
            <a className="button ghost" href="#/play">Open the playground</a>
          </div>
        </div>
        <div className="reveal delay-1"><HeroNet /></div>
      </section>

      {avail && !avail.you_can_train && (
        <p className="notice">Training is paused for guests right now because the owner is using the computer.
          You can still read, look at your past runs and use the Learn section.</p>
      )}

      <section className="paths">
        <a className="path reveal" href="#/learn">
          <DescentArt />
          <h2>Learn</h2>
          <p>How models learn, explained with figures you can change. Starts with gradient descent.</p>
        </a>
        <a className="path reveal delay-1" href="#/play">
          <PoleArt />
          <h2>Playground</h2>
          <p>Ready-made demos: agents learning games, a digit classifier you can draw for, a map of what an
            autoencoder learned.</p>
        </a>
        <a className="path reveal delay-2" href="#/experiment">
          <NetworkArt />
          <h2>Experiment</h2>
          <p>Classic ML, neural networks and sequence models on your own data, with every setting exposed.</p>
        </a>
      </section>

      {runs && runs.length > 0 && (
        <section className="recent reveal">
          <h2>Your recent runs</h2>
          <ul>
            {runs.map((r) => (
              <li key={r.id}>
                <button className="link" onClick={() => openRun(r)}>
                  <span className={`dot ${r.status}`} aria-hidden />
                  <span className="title">{runTitle(r, names.algos)}</span>
                  <span className="muted">{names.data[String(r.config.dataset ?? '')] ?? ''}</span>
                  <span className="muted">{runScore(r) ?? r.status}</span>
                  <span className="muted small when">{ago(r.created_at)}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      {runs && runs.length === 0 && (
        <p className="muted first-run">Nothing trained yet. A <button className="link inline" onClick={() => go('play/2d')}>2D network</button> takes
          about ten seconds and shows the whole loop.</p>
      )}
    </div>
  )
}
