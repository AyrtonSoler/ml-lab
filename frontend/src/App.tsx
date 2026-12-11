import { useEffect, useState } from 'react'
import { api, type Devices, type User } from './api'
import { BackendPicker } from './components/BackendPicker'
import { Classic } from './pages/Classic'
import { Nets } from './pages/Nets'
import { Seq } from './pages/Seq'
import { Demos } from './pages/Demos'
import { Datasets } from './pages/Datasets'
import { Lab } from './pages/Lab'
import { Login } from './pages/Login'
import { Admin } from './pages/Admin'

type Page = 'train' | 'classic' | 'nets' | 'seq' | 'demos' | 'datasets' | 'admin'

export default function App() {
  const [user, setUser] = useState<User | null | undefined>(undefined)
  const [page, setPage] = useState<Page>('train')
  const [devices, setDevices] = useState<Devices | null>(null)
  const [trainDataset, setTrainDataset] = useState<string | null>(null)

  useEffect(() => {
    api.me().then(setUser).catch(() => setUser(null))
  }, [])

  useEffect(() => {
    if (user) api.devices().then(setDevices).catch(() => {})
  }, [user])

  if (user === undefined) return <div className="empty muted">Cargando…</div>
  if (!user) return <><Login onLogin={setUser} /><footer><BackendPicker /></footer></>

  return (
    <div className="app">
      <header>
        <h1><img src="/favicon.svg" alt="" width={22} /> ML Lab</h1>
        <nav className="tabs nav">
          <button className={page === 'train' ? 'tab active' : 'tab'} onClick={() => setPage('train')}>Red 2D</button>
          <button className={page === 'classic' ? 'tab active' : 'tab'} onClick={() => setPage('classic')}>Clásico</button>
          <button className={page === 'nets' ? 'tab active' : 'tab'} onClick={() => setPage('nets')}>Redes</button>
          <button className={page === 'seq' ? 'tab active' : 'tab'} onClick={() => setPage('seq')}>Secuencias</button>
          <button className={page === 'demos' ? 'tab active' : 'tab'} onClick={() => setPage('demos')}>Demos</button>
          <button className={page === 'datasets' ? 'tab active' : 'tab'} onClick={() => setPage('datasets')}>Datasets</button>
          {user.role === 'admin' && <button className={page === 'admin' ? 'tab active' : 'tab'} onClick={() => setPage('admin')}>Admin</button>}
        </nav>
        <DeviceBadge devices={devices} />
        <div className="spacer" />
        <span className="muted">{user.username}{user.role === 'admin' ? ' · admin' : ''}</span>
        <button className="ghost small" onClick={async () => { await api.logout(); setUser(null) }}>Salir</button>
      </header>
      {/* Both pages stay mounted so live training keeps streaming while browsing datasets. */}
      <div hidden={page !== 'train'}>
        <Lab user={user} devices={devices} dataset={trainDataset} onDatasetChange={setTrainDataset} />
      </div>
      <div hidden={page !== 'classic'}>
        <Classic user={user} />
      </div>
      <div hidden={page !== 'nets'}>
        <Nets user={user} />
      </div>
      <div hidden={page !== 'seq'}>
        <Seq user={user} />
      </div>
      <div hidden={page !== 'demos'}>
        <Demos user={user} />
      </div>
      <div hidden={page !== 'datasets'}>
        <Datasets user={user} onTrain={(id) => { setTrainDataset(id); setPage('train') }} />
      </div>
      {page === 'admin' && user.role === 'admin' && <Admin />}
      <footer><BackendPicker /></footer>
    </div>
  )
}

function DeviceBadge({ devices }: { devices: Devices | null }) {
  if (!devices) return null
  const gpu = devices.gpus[0]
  return (
    <span className="badge" title={`${devices.platform} · Python ${devices.python} · torch ${devices.torch}`}>
      {devices.default.toUpperCase()}
      {gpu ? ` · ${gpu.name}` : ''}
      {gpu?.memory_used_mib !== undefined ? ` · ${(gpu.memory_used_mib / 1024).toFixed(1)}/${(gpu.memory_total_mib / 1024).toFixed(0)} GB` : ''}
    </span>
  )
}
