import { useState, type FormEvent } from 'react'
import { api, ApiError, type User } from '../api'

/** The invitation code travels in the URL fragment (#invite=…): it never reaches server logs or Referer headers. */
function inviteFromHash(): string | null {
  const m = window.location.hash.match(/invite=([A-Za-z0-9_-]{16,64})/)
  return m ? m[1] : null
}

export function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [code, setCode] = useState<string | null>(inviteFromHash)
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [password2, setPassword2] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    if (code && password !== password2) { setError('Las contraseñas no coinciden.'); return }
    setBusy(true)
    try {
      const u = code ? await api.redeem(code, username, password) : await api.login(username, password)
      if (code) history.replaceState(null, '', window.location.pathname)
      onLogin(u)
    } catch (err) {
      if (err instanceof ApiError && err.status === 429) setError('Demasiados intentos fallidos. Espera unos minutos.')
      else if (code) setError(redeemError(err))
      else setError('Usuario o contraseña incorrectos.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login">
      <form onSubmit={submit} className="card">
        <h1><img src="/favicon.svg" alt="" width={28} /> ML Lab</h1>
        {code && <p className="muted small">Tienes una invitación. Elige tu usuario y una contraseña de al menos 10 caracteres.</p>}
        <label>Usuario
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoFocus required
            pattern={code ? '[A-Za-z0-9_.\\-]{3,32}' : undefined}
            title={code ? '3 a 32 caracteres: letras, números, _ . -' : undefined} />
        </label>
        <label>Contraseña
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
            autoComplete={code ? 'new-password' : 'current-password'} minLength={code ? 10 : undefined} required />
        </label>
        {code && (
          <label>Repite la contraseña
            <input type="password" value={password2} onChange={(e) => setPassword2(e.target.value)} autoComplete="new-password" required />
          </label>
        )}
        {error && <p className="error">{error}</p>}
        <button disabled={busy}>{busy ? (code ? 'Creando cuenta…' : 'Entrando…') : (code ? 'Crear cuenta' : 'Entrar')}</button>
        {code
          ? <button type="button" className="ghost small" onClick={() => { setCode(null); history.replaceState(null, '', window.location.pathname) }}>Ya tengo cuenta</button>
          : <p className="muted small">Acceso solo con invitación.</p>}
      </form>
    </div>
  )
}

function redeemError(err: unknown): string {
  const msg = err instanceof Error ? err.message : ''
  if (msg.includes('invitation')) return 'La invitación no es válida, ya se usó o expiró. Pide una nueva.'
  if (msg.includes('already exists')) return 'Ese usuario ya existe: elige otro.'
  if (msg.includes('username')) return 'El usuario debe tener 3 a 32 caracteres: letras, números, _ . -'
  if (msg.includes('password')) return 'La contraseña debe tener al menos 10 caracteres.'
  return 'No se pudo crear la cuenta.'
}
