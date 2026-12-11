import { useEffect, useState } from 'react'
import { api, type User } from './api'
import { BackendPicker } from './components/BackendPicker'
import { Lab } from './pages/Lab'
import { Login } from './pages/Login'

export default function App() {
  const [user, setUser] = useState<User | null | undefined>(undefined)

  useEffect(() => {
    api.me().then(setUser).catch(() => setUser(null))
  }, [])

  if (user === undefined) return <div className="empty muted">Cargando…</div>
  return (
    <>
      {user ? <Lab user={user} onLogout={() => setUser(null)} /> : <Login onLogin={setUser} />}
      <footer><BackendPicker /></footer>
    </>
  )
}
