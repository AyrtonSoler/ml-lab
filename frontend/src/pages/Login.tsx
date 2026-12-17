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
    if (code && password !== password2) { setError('The passwords do not match.'); return }
    setBusy(true)
    try {
      const u = code ? await api.redeem(code, username, password) : await api.login(username, password)
      if (code) history.replaceState(null, '', window.location.pathname)
      onLogin(u)
    } catch (err) {
      if (err instanceof ApiError && err.status === 429) setError('Too many failed attempts. Try again in a few minutes.')
      else if (code) setError(redeemError(err))
      else setError('Wrong username or password.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login" role="main">
      <form onSubmit={submit} className="card">
        <h1><img src="/favicon.svg" alt="" width={28} /> ML Lab</h1>
        {code && <p className="muted small">You have an invitation. Choose a username and a password of at least 10 characters.</p>}
        <label>Username
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoFocus required
            pattern={code ? '[A-Za-z0-9_.\\-]{3,32}' : undefined}
            title={code ? '3 to 32 characters: letters, digits, _ . -' : undefined} />
        </label>
        <label>Password
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)}
            autoComplete={code ? 'new-password' : 'current-password'} minLength={code ? 10 : undefined} required />
        </label>
        {code && (
          <label>Repeat the password
            <input type="password" value={password2} onChange={(e) => setPassword2(e.target.value)} autoComplete="new-password" required />
          </label>
        )}
        {error && <p className="error" role="alert">{error}</p>}
        <button disabled={busy}>{busy ? (code ? 'Creating account…' : 'Signing in…') : (code ? 'Create account' : 'Sign in')}</button>
        {code
          ? <button type="button" className="ghost small" onClick={() => { setCode(null); history.replaceState(null, '', window.location.pathname) }}>I already have an account</button>
          : <p className="muted small">Access is by invitation only.</p>}
      </form>
    </div>
  )
}

function redeemError(err: unknown): string {
  const msg = err instanceof Error ? err.message : ''
  if (msg.includes('invitation')) return 'This invitation is not valid. It may have been used or expired already. Ask for a new one.'
  if (msg.includes('already exists')) return 'That username is taken.'
  if (msg.includes('username')) return 'Usernames are 3 to 32 characters: letters, digits, _ . -'
  if (msg.includes('password')) return 'The password needs at least 10 characters.'
  return 'The account could not be created.'
}
