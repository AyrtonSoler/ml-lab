import { useEffect, useState, type ReactNode } from 'react'
import { api, type Devices, type User } from './api'
import { BackendPicker } from './components/BackendPicker'
import { BoundaryPlayground } from './components/BoundaryPlayground'
import { DrawDemo } from './components/DrawDemo'
import { LatentDemo } from './components/LatentDemo'
import { RLDemo } from './components/RLDemo'
import { go, useRoute, type Section } from './nav'
import { Admin } from './pages/Admin'
import { Classic } from './pages/Classic'
import { Datasets } from './pages/Datasets'
import { Home } from './pages/Home'
import { Lab } from './pages/Lab'
import { Learn } from './pages/Learn'
import { Login } from './pages/Login'
import { Nets } from './pages/Nets'
import { Seq } from './pages/Seq'
import { useTheme } from './theme'

interface SubPage { key: string; name: string; hint: string }

const SUBPAGES: Partial<Record<Section, SubPage[]>> = {
  play: [
    { key: '2d', name: '2D network', hint: 'A small network learns to separate points on a plane.' },
    { key: 'games', name: 'Games', hint: 'An agent learns a game by playing it.' },
    { key: 'draw', name: 'Draw', hint: 'Draw a digit and see what an image classifier looks at.' },
    { key: 'latent', name: 'Latent space', hint: 'An autoencoder places images on a plane you can explore.' },
    { key: 'boundaries', name: 'Boundaries', hint: 'Several classic models on the same points, side by side.' },
  ],
  experiment: [
    { key: 'classic', name: 'Classic ML', hint: 'Linear models, trees, ensembles, SVM, clustering and projections.' },
    { key: 'nets', name: 'Neural networks', hint: 'Dense and convolutional networks, built layer by layer.' },
    { key: 'seq', name: 'Sequences', hint: 'RNN, LSTM, GRU and transformers for text and time series.' },
  ],
}

const SECTIONS: { key: Section; name: string; admin?: boolean }[] = [
  { key: 'home', name: 'Home' },
  { key: 'learn', name: 'Learn' },
  { key: 'play', name: 'Playground' },
  { key: 'experiment', name: 'Experiment' },
  { key: 'data', name: 'Data' },
  { key: 'admin', name: 'Admin', admin: true },
]

export default function App() {
  const [user, setUser] = useState<User | null | undefined>(undefined)
  const [devices, setDevices] = useState<Devices | null>(null)
  const [trainDataset, setTrainDataset] = useState<string | null>(null)
  const route = useRoute()
  useTheme() // re-render everything when the OS switches between light and dark

  useEffect(() => {
    api.me().then(setUser).catch(() => setUser(null))
  }, [])

  useEffect(() => {
    if (user) api.devices().then(setDevices).catch(() => {})
  }, [user])

  // Pages mount on their first visit and then stay mounted, so a running job keeps streaming in the background.
  const here = `${route.section}/${route.page}`
  const [seen, setSeen] = useState<Set<string>>(new Set())
  useEffect(() => { setSeen((s) => (s.has(here) ? s : new Set(s).add(here))) }, [here])

  // The tab title names the page, so history, tabs and screen readers can tell pages apart.
  useEffect(() => {
    const section = SECTIONS.find((s) => s.key === route.section)?.name
    const page = SUBPAGES[route.section]?.find((p) => p.key === route.page)?.name
    document.title = [page, section, 'ML Lab'].filter(Boolean).join(' · ')
  }, [route.section, route.page])

  if (user === undefined) return <div className="empty muted">Loading…</div>
  if (!user) return <Login onLogin={setUser} />

  const keep = (path: string, node: ReactNode) =>
    (seen.has(path) || here === path) && <div key={path} hidden={here !== path}>{node}</div>
  const subs = SUBPAGES[route.section]
  const sub = subs?.find((p) => p.key === route.page)

  return (
    <div className="app">
      {/* Routes live in the URL fragment, so the skip link moves focus itself instead of following #main */}
      <a className="skip-link" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById('main')?.focus() }}>
        Skip to content
      </a>
      <header className="topbar">
        <a className="brand" href="#/home"><img src="/favicon.svg" alt="" width={20} /> ML Lab</a>
        <nav className="sections" aria-label="Sections">
          {SECTIONS.filter((s) => !s.admin || user.role === 'admin').map((s) => (
            <a key={s.key} href={`#/${s.key}`} className={route.section === s.key ? 'active' : ''}
              aria-current={route.section === s.key ? 'page' : undefined}>{s.name}</a>
          ))}
        </nav>
        <div className="spacer" />
        <DeviceBadge devices={devices} />
        <UserMenu user={user} onLogout={async () => { await api.logout(); setUser(null) }} />
      </header>

      {subs && (
        <div className="subbar">
          <nav aria-label={SECTIONS.find((s) => s.key === route.section)?.name}>
            {subs.map((p) => (
              <a key={p.key} href={`#/${route.section}/${p.key}`} className={route.page === p.key ? 'active' : ''}
                aria-current={route.page === p.key ? 'page' : undefined}>{p.name}</a>
            ))}
          </nav>
          {sub && <span className="muted small">{sub.hint}</span>}
        </div>
      )}

      <div id="main" role="main" tabIndex={-1} className="main-region">
      {keep('home/', <Home user={user} />)}
      {route.section === 'learn' && <Learn topic={route.page} />}
      {keep('play/2d', <Lab user={user} devices={devices} dataset={trainDataset} onDatasetChange={setTrainDataset} />)}
      {keep('play/games', <RLDemo user={user} />)}
      {keep('play/draw', <DrawDemo />)}
      {keep('play/latent', <LatentDemo user={user} />)}
      {keep('play/boundaries', <BoundaryPlayground />)}
      {keep('experiment/classic', <Classic user={user} />)}
      {keep('experiment/nets', <Nets user={user} />)}
      {keep('experiment/seq', <Seq user={user} />)}
      {keep('data/', <Datasets user={user} onTrain={(id) => { setTrainDataset(id); go('play/2d') }} />)}
      {route.section === 'admin' && user.role === 'admin' && <Admin />}
      </div>
    </div>
  )
}

function DeviceBadge({ devices }: { devices: Devices | null }) {
  if (!devices) return null
  const gpu = devices.gpus[0]
  const mem = gpu?.memory_used_mib !== undefined
    ? ` · ${(gpu.memory_used_mib / 1024).toFixed(1)} of ${(gpu.memory_total_mib / 1024).toFixed(0)} GB in use` : ''
  return (
    <span className="badge" title={`${gpu ? `${gpu.name}${mem} · ` : ''}${devices.platform} · torch ${devices.torch}`}>
      {devices.default.toUpperCase()}
    </span>
  )
}

function UserMenu({ user, onLogout }: { user: User; onLogout: () => void }) {
  return (
    <details className="usermenu">
      <summary>{user.username}</summary>
      <div className="menu card">
        <p className="muted small">{user.role === 'admin' ? 'Administrator' : 'Guest'}</p>
        <BackendPicker />
        <button className="ghost small" onClick={onLogout}>Sign out</button>
      </div>
    </details>
  )
}
