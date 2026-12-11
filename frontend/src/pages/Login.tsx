import { useState, type FormEvent } from 'react'
import { api, ApiError, type User } from '../api'

export function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      onLogin(await api.login(username, password))
    } catch (err) {
      setError(err instanceof ApiError && err.status === 429
        ? 'Demasiados intentos fallidos. Espera unos minutos.'
        : 'Usuario o contraseña incorrectos.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login">
      <form onSubmit={submit} className="card">
        <h1><img src="/favicon.svg" alt="" width={28} /> ML Lab</h1>
        <label>Usuario
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoFocus required />
        </label>
        <label>Contraseña
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
            autoComplete="current-password" required />
        </label>
        {error && <p className="error">{error}</p>}
        <button disabled={busy}>{busy ? 'Entrando…' : 'Entrar'}</button>
        <p className="muted small">Acceso solo con invitación.</p>
      </form>
    </div>
  )
}
