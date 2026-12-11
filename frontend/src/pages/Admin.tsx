import { useCallback, useEffect, useState } from 'react'
import { api, type AdminUser, type AuditEntry, type Availability, type Invite } from '../api'

const when = (t: number | null) => (t ? new Date(t * 1000).toLocaleString() : '—')
const ACTION: Record<string, string> = {
  'login.ok': 'signed in', 'login.failed': 'failed sign-in', 'login.blocked': 'blocked after failed sign-ins',
  'invite.redeemed': 'used an invitation', 'invite.failed': 'invalid invitation', 'admin.invite': 'created an invitation',
  'admin.invite_revoke': 'revoked an invitation', 'admin.user': 'changed a user', 'admin.unavailable': 'switched guest training',
  'job.start': 'started a job', 'job.time_limit': 'job stopped at the time limit', 'run.delete': 'deleted a run',
  'run.export': 'exported a model', 'dataset.upload': 'uploaded a dataset', 'dataset.builtin': 'added a built-in dataset',
  'dataset.delete': 'deleted a dataset',
}

/** Admin only: who can enter, what they did, and whether guests may train right now. */
export function Admin() {
  const [users, setUsers] = useState<AdminUser[]>([])
  const [invites, setInvites] = useState<Invite[]>([])
  const [audit, setAudit] = useState<AuditEntry[]>([])
  const [conf, setConf] = useState<Record<string, number | boolean>>({})
  const [avail, setAvail] = useState<Availability | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [hours, setHours] = useState(72)
  const [note, setNote] = useState('')
  const [link, setLink] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  const refresh = useCallback(() => {
    api.admin.users().then(setUsers).catch((e) => setError(e.message))
    api.admin.invites().then(setInvites).catch(() => {})
    api.admin.audit(150).then(setAudit).catch(() => {})
    api.availability().then(setAvail).catch(() => {})
  }, [])
  useEffect(() => { refresh(); api.admin.settings().then(setConf).catch(() => {}) }, [refresh])

  const act = (p: Promise<unknown>) => p.then(refresh).catch((e) => setError(e.message))

  async function invite() {
    setError(null)
    try {
      const r = await api.admin.invite(hours, note)
      setLink(`${window.location.origin}/#invite=${r.code}`)
      setCopied(false)
      setNote('')
      refresh()
    } catch (e) { setError((e as Error).message) }
  }

  const unavailable = !!avail?.host?.unavailable_flag
  return (
    <div className="admin">
      {error && <div className="banner error" onClick={() => setError(null)}>{error}</div>}

      <section className="card">
        <h2>Guest training</h2>
        <p className={avail?.guest_allowed ? 'ok' : 'warn'}>
          {avail?.guest_allowed ? 'Guests can train right now.' : `Guests cannot train right now: ${reasonText(avail?.reason)}.`}
        </p>
        <label className="switch">
          <input type="checkbox" checked={unavailable} onChange={(e) => act(api.admin.setUnavailable(e.target.checked))} />
          Block guest training, even when the PC is idle
        </label>
        <p className="muted small">
          It also blocks itself while you use the PC, a game is running, or you have a job running. Guest jobs
          that are already running pause, and resume on their own once it frees up.
        </p>
      </section>

      <section className="card">
        <h2>Invite someone</h2>
        <div className="row">
          <label>Note <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={80} placeholder="who it is for" /></label>
          <label>Expires in
            <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
              <option value={24}>1 day</option><option value={72}>3 days</option><option value={168}>1 week</option>
              <option value={336}>2 weeks</option>
            </select>
          </label>
          <button onClick={invite}>Create invitation</button>
        </div>
        {link && (
          <div className="invite-link">
            <p className="small">A single-use link. It is shown <strong>only this once</strong>, so send it through a private channel:</p>
            <code>{link}</code>
            <button className="small" onClick={() => navigator.clipboard.writeText(link).then(() => setCopied(true))}>
              {copied ? 'Copied' : 'Copy'}</button>
            <p className="muted small">Whoever opens it also needs network access to the lab (see docs/sharing.md).</p>
          </div>
        )}
        {invites.length > 0 && (
          <table className="table">
            <thead><tr><th>Note</th><th>Created</th><th>Expires</th><th>State</th><th /></tr></thead>
            <tbody>
              {invites.map((i) => (
                <tr key={i.id}>
                  <td>{i.note || <span className="muted">—</span>}</td>
                  <td>{when(i.created_at)}</td>
                  <td>{when(i.expires_at)}</td>
                  <td>{i.state === 'used' ? `used by ${i.used_by ?? '?'}` : STATE[i.state]}</td>
                  <td>{i.state === 'open' && <button className="small ghost" onClick={() => act(api.admin.revoke(i.id))}>Revoke</button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="card">
        <h2>Users</h2>
        <table className="table">
          <thead><tr><th>User</th><th>Role</th><th>Last sign-in</th><th>Sessions</th><th>Runs</th><th>Running</th><th>Data</th><th /></tr></thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id} className={u.disabled ? 'muted' : ''}>
                <td>{u.username}{u.disabled && ' (disabled)'}</td>
                <td>{u.role === 'admin' ? 'admin' : 'guest'}</td>
                <td>{when(u.last_login)}</td>
                <td>{u.sessions}</td>
                <td>{u.runs}</td>
                <td>{u.active_jobs}</td>
                <td>{u.storage_mb} MB</td>
                <td className="actions">
                  {u.role !== 'admin' && (u.disabled
                    ? <button className="small ghost" onClick={() => act(api.admin.patchUser(u.id, { disabled: false }))}>Enable</button>
                    : <button className="small ghost danger-text" title="Cierra sus sesiones y detiene sus trabajos"
                        onClick={() => act(api.admin.patchUser(u.id, { disabled: true }))}>Disable</button>)}
                  {u.sessions > 0 && u.role !== 'admin' && (
                    <button className="small ghost" onClick={() => act(api.admin.patchUser(u.id, { logout: true }))}>Sign out everywhere</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">
          Guest limits: {String(conf.max_jobs_per_user ?? '—')} job(s) at a time, up to {String(conf.guest_job_minutes ?? '—')} min
          each, {String(conf.guest_max_runs ?? '—')} saved runs, {String(conf.storage_mb_user ?? '—')} MB of datasets
          (uploads up to {String(conf.max_upload_mb_user ?? '—')} MB). Change them with the MLLAB_* variables in .env.
        </p>
      </section>

      <section className="card">
        <h2>Activity <button className="small ghost" onClick={refresh}>↻</button></h2>
        <table className="table audit">
          <thead><tr><th>When</th><th>Who</th><th>What</th><th>Details</th></tr></thead>
          <tbody>
            {audit.map((a, i) => (
              <tr key={i} className={a.action.includes('failed') || a.action.includes('blocked') ? 'warn' : ''}>
                <td>{when(a.ts)}</td>
                <td>{a.user ?? <span className="muted">—</span>}</td>
                <td>{ACTION[a.action] ?? a.action}</td>
                <td className="muted small">{a.detail ? detailText(a.detail) : ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  )
}

const STATE: Record<string, string> = { open: 'open', revoked: 'revoked', expired: 'expired', used: 'used' }

function reasonText(r: string | null | undefined): string {
  return ({ unavailable: 'the block switch is on', game: 'a game is running', presence: 'you are using the PC',
    'owner-lab': 'you have a job running' } as Record<string, string>)[r ?? ''] ?? r ?? ''
}

function detailText(d: Record<string, unknown>): string {
  return Object.entries(d).map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : String(v)}`).join(' · ')
}
