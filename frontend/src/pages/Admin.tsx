import { useCallback, useEffect, useState } from 'react'
import { api, type AdminUser, type AuditEntry, type Availability, type Invite } from '../api'

const when = (t: number | null) => (t ? new Date(t * 1000).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : 'never')
const clock = (t: number) => new Date(t * 1000).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
const day = (t: number) => new Date(t * 1000).toLocaleDateString(undefined, { weekday: 'long', month: 'long', day: 'numeric' })
function fromNow(t: number): string {
  const h = (t * 1000 - Date.now()) / 36e5
  if (h <= 0) return 'expired'
  return h < 24 ? `in ${Math.max(1, Math.round(h))} hours` : `in ${Math.round(h / 24)} days`
}
const ACTION: Record<string, string> = {
  'login.ok': 'signed in', 'login.failed': 'failed to sign in', 'login.blocked': 'was blocked after failed sign-ins',
  'invite.redeemed': 'joined with an invitation', 'invite.failed': 'tried an invalid invitation', 'admin.invite': 'created an invitation',
  'admin.invite_revoke': 'revoked an invitation', 'admin.user': 'changed a user', 'admin.unavailable': 'switched guest training',
  'job.start': 'started a run', 'job.time_limit': 'had a run stopped at the time limit', 'run.delete': 'deleted a run',
  'run.export': 'exported a model', 'dataset.upload': 'uploaded a dataset', 'dataset.builtin': 'added a built-in dataset',
  'dataset.delete': 'deleted a dataset', 'job.stop': 'stopped a run', 'job.pause': 'paused a run', 'job.resume': 'resumed a run',
}
const KIND: Record<string, string> = {
  classic: 'Classic ML', nn: 'neural network', seq: 'sequence model', toy_mlp: '2D network', rl: 'game agent', vae: 'autoencoder',
  bench: 'benchmark', demo: 'demo',
}
type Filter = 'all' | 'signin' | 'runs' | 'data' | 'problems'
const FILTERS: [Filter, string][] = [['all', 'Everything'], ['signin', 'Sign-ins'], ['runs', 'Runs'], ['data', 'Data'], ['problems', 'Problems']]
const isProblem = (a: string) => a.includes('failed') || a.includes('blocked') || a === 'job.time_limit'
function matches(f: Filter, a: string) {
  return f === 'all' || (f === 'signin' && (a.startsWith('login') || a.startsWith('invite.')))
    || (f === 'runs' && (a.startsWith('job.') || a.startsWith('run.'))) || (f === 'data' && a.startsWith('dataset.'))
    || (f === 'problems' && isProblem(a))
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
  const [view, setView] = useState<'people' | 'activity'>('people')
  const [filter, setFilter] = useState<Filter>('all')
  const [limit, setLimit] = useState(60)

  const refresh = useCallback(() => {
    api.admin.users().then(setUsers).catch((e) => setError(e.message))
    api.admin.invites().then(setInvites).catch(() => {})
    api.admin.audit(500).then(setAudit).catch(() => {})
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
  const shown = audit.filter((a) => matches(filter, a.action))
  const byDay: [string, AuditEntry[]][] = []
  for (const a of shown.slice(0, limit)) {
    const d = day(a.ts)
    if (byDay.length && byDay[byDay.length - 1][0] === d) byDay[byDay.length - 1][1].push(a)
    else byDay.push([d, [a]])
  }
  const guests = users.filter((u) => u.role !== 'admin')
  const open = invites.filter((i) => i.state === 'open')
  const past = invites.filter((i) => i.state !== 'open')
  return (
    <div className="bench">
      <aside className="bench-side">
        <div className="side-body">
          <section>
            <h3>Guest training</h3>
            <p className={`status-line ${avail?.guest_allowed ? 'ok-text' : 'warn-text'}`}>
              {avail ? (avail.guest_allowed ? 'Guests can train right now.' : `Guests cannot train right now, because ${reasonText(avail.reason)}.`) : '…'}</p>
            <label className="check">
              <input type="checkbox" checked={unavailable} onChange={(e) => act(api.admin.setUnavailable(e.target.checked))} />
              Block guest training, even when the PC is idle</label>
            <p className="muted small">It also blocks on its own while you use the PC, play a game or train something yourself.
              Guest runs that are already going pause, and carry on when the PC is free again.</p>
          </section>
          <section>
            <h3>Invite someone</h3>
            <label>Who it is for<input value={note} onChange={(e) => setNote(e.target.value)} maxLength={80} placeholder="a name, only you see it" /></label>
            <label>The link works for
              <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
                <option value={24}>1 day</option><option value={72}>3 days</option><option value={168}>1 week</option>
                <option value={336}>2 weeks</option>
              </select>
            </label>
            <button className="primary" onClick={invite}>Create a link</button>
            {link && (
              <div className="invite-link">
                <p className="small">It works once, and you will not see it again. Send it privately.</p>
                <code>{link}</code>
                <button onClick={() => navigator.clipboard.writeText(link).then(() => setCopied(true))}>{copied ? 'Copied' : 'Copy the link'}</button>
                <p className="muted small">They also need network access to the lab. docs/sharing.md explains how.</p>
              </div>
            )}
          </section>
        </div>
      </aside>

      <section className="bench-main">
        {error && <div className="notice-line dismissable" role="alert">{error}<button className="small ghost" aria-label="Dismiss" onClick={() => setError(null)}>×</button></div>}
        <div className="run-head"><div><h2>Admin</h2>
          <p className="muted small">Who can use the lab, and what has happened in it. Only you see this page.</p></div></div>
        <div className="view-tabs" role="tablist">
          {([['people', 'People'], ['activity', 'Activity']] as const).map(([k, l]) => (
            <button key={k} role="tab" aria-selected={view === k} className={view === k ? 'on' : ''} onClick={() => setView(k)}>{l}</button>
          ))}
        </div>

        {view === 'people' && (
          <div className="card">
            <h3 className="card-title">Accounts</h3>
            <table className="table admin-table">
              <thead><tr><th>Name</th><th>Last sign-in</th><th className="num">Runs</th><th className="num">Running now</th><th className="num">Their data</th><th /></tr></thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.id} className={u.disabled ? 'off' : ''}>
                    <td><strong>{u.username}</strong> <span className="muted">{u.role === 'admin' ? 'you, admin' : u.disabled ? 'guest, disabled' : 'guest'}</span></td>
                    <td>{when(u.last_login)}{u.sessions > 0 && <span className="muted">, signed in on {u.sessions} {u.sessions === 1 ? 'device' : 'devices'}</span>}</td>
                    <td className="num">{u.runs}</td>
                    <td className="num">{u.active_jobs}</td>
                    <td className="num">{u.storage_mb} MB</td>
                    <td className="actions">
                      {u.role !== 'admin' && u.sessions > 0 && !u.disabled && (
                        <button className="small" onClick={() => act(api.admin.patchUser(u.id, { logout: true }))}>Sign out</button>)}
                      {u.role !== 'admin' && (u.disabled
                        ? <button className="small" onClick={() => act(api.admin.patchUser(u.id, { disabled: false }))}>Enable</button>
                        : <button className="small danger" title="Signs them out and stops their runs"
                            onClick={() => act(api.admin.patchUser(u.id, { disabled: true }))}>Disable</button>)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {guests.length === 0 && <p className="muted small">No guests yet. Create a link on the left to invite someone.</p>}

            <h3 className="card-title section-gap">What a guest may use</h3>
            <dl className="facts">
              <div><dt>Runs at a time</dt><dd>{String(conf.max_jobs_per_user ?? '?')}</dd></div>
              <div><dt>Longest run</dt><dd>{String(conf.guest_job_minutes ?? '?')} minutes</dd></div>
              <div><dt>Saved runs</dt><dd>{String(conf.guest_max_runs ?? '?')}</dd></div>
              <div><dt>Space for data</dt><dd>{String(conf.storage_mb_user ?? '?')} MB</dd></div>
              <div><dt>Largest upload</dt><dd>{String(conf.max_upload_mb_user ?? '?')} MB</dd></div>
            </dl>
            <p className="card-sub">To change these, set the MLLAB_ variables in the server's .env file and restart it.</p>

            <h3 className="card-title section-gap">Invitation links</h3>
            {invites.length === 0 && <p className="muted small">None yet.</p>}
            {invites.length > 0 && (
              <table className="table admin-table">
                <thead><tr><th>For</th><th>Created</th><th>State</th><th /></tr></thead>
                <tbody>
                  {[...open, ...past].map((i) => (
                    <tr key={i.id} className={i.state === 'open' ? '' : 'off'}>
                      <td>{i.note || <span className="muted">no note</span>}</td>
                      <td>{when(i.created_at)}</td>
                      <td>{i.state === 'open' ? `waiting, expires ${fromNow(i.expires_at)}` : i.state === 'used' ? `used by ${i.used_by ?? 'someone'}` : i.state}</td>
                      <td className="actions">{i.state === 'open' && <button className="small" onClick={() => act(api.admin.revoke(i.id))}>Revoke</button>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}

        {view === 'activity' && (
          <div className="card">
            <div className="activity-bar">
              <div className="chips">
                {FILTERS.map(([k, l]) => <button key={k} className={`chip ${filter === k ? 'on' : ''}`} onClick={() => { setFilter(k); setLimit(60) }}>{l}</button>)}
              </div>
              <div className="spacer" />
              <button className="small" onClick={refresh}>Refresh</button>
            </div>
            {shown.length === 0 && <p className="muted">Nothing here yet.</p>}
            {byDay.map(([d, rows]) => (
              <section key={d} className="activity-day">
                <h4>{d}</h4>
                <ul>
                  {rows.map((a, i) => (
                    <li key={i} className={isProblem(a.action) ? 'problem' : ''}>
                      <span className="t">{clock(a.ts)}</span>
                      <span><strong>{a.user ?? 'Someone'}</strong> {ACTION[a.action] ?? a.action.replace('.', ' ')}
                        {a.detail && <span className="muted"> {detailText(a.action, a.detail)}</span>}</span>
                    </li>
                  ))}
                </ul>
              </section>
            ))}
            {shown.length > limit && <button onClick={() => setLimit(limit + 100)}>Show older</button>}
            {shown.length <= limit && audit.length >= 500 && <p className="muted small">Showing the last 500 events.</p>}
          </div>
        )}
      </section>
    </div>
  )
}

function reasonText(r: string | null | undefined): string {
  return ({ unavailable: 'the block switch is on', game: 'a game is running', presence: 'you are using the PC',
    'owner-lab': 'you have a run going' } as Record<string, string>)[r ?? ''] ?? r ?? 'of an unknown reason'
}

function detailText(action: string, d: Record<string, unknown>): string {
  const run = typeof d.run === 'string' ? d.run.slice(0, 6) : ''
  switch (action) {
    case 'job.start':
      return `${KIND[String(d.kind)] ?? d.kind} ${run} on ${String(d.device).toUpperCase()}${d.gpu_lease ? ', and paused the local LLM for the GPU' : ''}`
    case 'login.failed': case 'login.blocked': return `as “${String(d.username)}” from ${String(d.client)}`
    case 'login.ok': case 'invite.redeemed': case 'invite.failed': return `from ${String(d.client)}`
    case 'run.export': return `${run} as ${String(d.format).toUpperCase()}`
    case 'run.delete': return `${KIND[String(d.kind)] ?? d.kind} ${run}`
    case 'dataset.builtin': return String(d.key)
    case 'dataset.upload': return `${((Number(d.bytes) || 0) / 2 ** 20).toFixed(1)} MB`
    case 'admin.unavailable': return d.on ? 'off for guests' : 'back on for guests'
    case 'admin.invite': return `valid for ${Math.round(Number(d.hours) / 24)} days`
    case 'admin.user': return d.disabled === true ? 'disabled them' : d.disabled === false ? 'enabled them' : d.logout ? 'signed them out' : ''
    default: return run
  }
}
