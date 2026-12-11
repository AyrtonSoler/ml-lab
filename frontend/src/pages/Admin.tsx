import { useCallback, useEffect, useState } from 'react'
import { api, type AdminUser, type AuditEntry, type Availability, type Invite } from '../api'

const when = (t: number | null) => (t ? new Date(t * 1000).toLocaleString() : '—')
const ACTION: Record<string, string> = {
  'login.ok': 'entró', 'login.failed': 'intento fallido', 'login.blocked': 'bloqueado por intentos',
  'invite.redeemed': 'usó una invitación', 'invite.failed': 'invitación inválida', 'admin.invite': 'creó invitación',
  'admin.invite_revoke': 'revocó invitación', 'admin.user': 'cambió un usuario', 'admin.unavailable': 'interruptor "No disponible"',
  'job.start': 'lanzó un trabajo', 'job.time_limit': 'trabajo detenido por tiempo', 'run.delete': 'borró un run',
  'run.export': 'exportó un modelo', 'dataset.upload': 'subió un dataset', 'dataset.builtin': 'agregó un dataset',
  'dataset.delete': 'borró un dataset',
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
        <h2>Disponibilidad para invitados</h2>
        <p className={avail?.guest_allowed ? 'ok' : 'warn'}>
          {avail?.guest_allowed ? 'Los invitados pueden entrenar ahora.' : `Los invitados no pueden entrenar ahora (${reasonText(avail?.reason)}).`}
        </p>
        <label className="switch">
          <input type="checkbox" checked={unavailable} onChange={(e) => act(api.admin.setUnavailable(e.target.checked))} />
          No disponible (aunque no estés usando la PC)
        </label>
        <p className="muted small">
          También se bloquea sola mientras usas la PC, hay un juego abierto o tienes un trabajo en marcha. Los trabajos
          de invitados en curso se pausan y siguen solos al liberarse.
        </p>
      </section>

      <section className="card">
        <h2>Invitar</h2>
        <div className="row">
          <label>Nota <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={80} placeholder="para quién es" /></label>
          <label>Vence en
            <select value={hours} onChange={(e) => setHours(Number(e.target.value))}>
              <option value={24}>1 día</option><option value={72}>3 días</option><option value={168}>1 semana</option>
              <option value={336}>2 semanas</option>
            </select>
          </label>
          <button onClick={invite}>Crear invitación</button>
        </div>
        {link && (
          <div className="invite-link">
            <p className="small">Enlace de un solo uso. Se muestra <strong>solo esta vez</strong>; mándalo por un canal privado:</p>
            <code>{link}</code>
            <button className="small" onClick={() => navigator.clipboard.writeText(link).then(() => setCopied(true))}>
              {copied ? '✓ Copiado' : 'Copiar'}</button>
            <p className="muted small">Quien lo abra necesita además acceso de red al laboratorio (ver docs/compartir.md).</p>
          </div>
        )}
        {invites.length > 0 && (
          <table className="table">
            <thead><tr><th>Nota</th><th>Creada</th><th>Vence</th><th>Estado</th><th /></tr></thead>
            <tbody>
              {invites.map((i) => (
                <tr key={i.id}>
                  <td>{i.note || <span className="muted">—</span>}</td>
                  <td>{when(i.created_at)}</td>
                  <td>{when(i.expires_at)}</td>
                  <td>{i.state === 'used' ? `usada por ${i.used_by ?? '?'}` : STATE[i.state]}</td>
                  <td>{i.state === 'open' && <button className="small ghost" onClick={() => act(api.admin.revoke(i.id))}>Revocar</button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="card">
        <h2>Usuarios</h2>
        <table className="table">
          <thead><tr><th>Usuario</th><th>Rol</th><th>Último acceso</th><th>Sesiones</th><th>Runs</th><th>En curso</th><th>Datos</th><th /></tr></thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id} className={u.disabled ? 'muted' : ''}>
                <td>{u.username}{u.disabled && ' (desactivado)'}</td>
                <td>{u.role === 'admin' ? 'admin' : 'invitado'}</td>
                <td>{when(u.last_login)}</td>
                <td>{u.sessions}</td>
                <td>{u.runs}</td>
                <td>{u.active_jobs}</td>
                <td>{u.storage_mb} MB</td>
                <td className="actions">
                  {u.role !== 'admin' && (u.disabled
                    ? <button className="small ghost" onClick={() => act(api.admin.patchUser(u.id, { disabled: false }))}>Activar</button>
                    : <button className="small ghost danger-text" title="Cierra sus sesiones y detiene sus trabajos"
                        onClick={() => act(api.admin.patchUser(u.id, { disabled: true }))}>Desactivar</button>)}
                  {u.sessions > 0 && u.role !== 'admin' && (
                    <button className="small ghost" onClick={() => act(api.admin.patchUser(u.id, { logout: true }))}>Cerrar sesiones</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">
          Cuotas de invitados: {String(conf.max_jobs_per_user ?? '—')} trabajo(s) a la vez, hasta {String(conf.guest_job_minutes ?? '—')} min
          cada uno, {String(conf.guest_max_runs ?? '—')} runs guardados, {String(conf.storage_mb_user ?? '—')} MB de datasets
          (subidas de hasta {String(conf.max_upload_mb_user ?? '—')} MB). Se cambian con variables MLLAB_* en el .env.
        </p>
      </section>

      <section className="card">
        <h2>Actividad <button className="small ghost" onClick={refresh}>↻</button></h2>
        <table className="table audit">
          <thead><tr><th>Cuándo</th><th>Quién</th><th>Qué</th><th>Detalle</th></tr></thead>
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

const STATE: Record<string, string> = { open: 'abierta', revoked: 'revocada', expired: 'vencida', used: 'usada' }

function reasonText(r: string | null | undefined): string {
  return ({ unavailable: 'interruptor "No disponible"', game: 'juego abierto', presence: 'estás usando la PC',
    'owner-lab': 'tienes un trabajo en marcha' } as Record<string, string>)[r ?? ''] ?? r ?? ''
}

function detailText(d: Record<string, unknown>): string {
  return Object.entries(d).map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : String(v)}`).join(' · ')
}
