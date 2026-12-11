// REST + WebSocket client. Same-origin only: the session lives in an HttpOnly cookie and every
// state-changing request carries the per-session CSRF token.

export type Role = 'admin' | 'user'
export interface User { id: number; username: string; role: Role }

export interface Run {
  id: string
  owner_id: number
  owner?: string
  kind: string
  config: Record<string, unknown>
  status: string
  device: string | null
  created_at: number
  ended_at: number | null
  summary: Record<string, unknown> | null
}

export interface Availability {
  guest_allowed: boolean
  reason: string | null
  message: string | null
  you_can_train: boolean
  host?: { state: string | null; owner_active: boolean; owner_reason: string | null; unavailable_flag: boolean }
}

export interface Devices {
  platform: string
  python: string
  cpu_count: number
  torch: string | null
  cuda_runtime: string | null
  default: string
  available: string[]
  gpus: { name: string; memory_used_mib?: number; memory_total_mib: number; utilization_pct?: number;
    temperature_c?: number }[]
}

export class ApiError extends Error {
  status: number
  detail: unknown
  constructor(status: number, detail: unknown) {
    super(typeof detail === 'string' ? detail
      : (detail as { message?: string })?.message ?? `HTTP ${status}`)
    this.status = status
    this.detail = detail
  }
}

let csrf: string | null = null

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = {}
  if (body !== undefined) headers['content-type'] = 'application/json'
  if (method !== 'GET' && csrf) headers['x-csrf-token'] = csrf
  const r = await fetch(path, {
    method, headers, credentials: 'same-origin',
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const data = r.headers.get('content-type')?.includes('json') ? await r.json() : null
  if (!r.ok) throw new ApiError(r.status, data?.detail ?? data)
  return data as T
}

export const api = {
  async me(): Promise<User | null> {
    try {
      const r = await request<{ user: User; csrf: string }>('GET', '/api/auth/me')
      csrf = r.csrf
      return r.user
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) return null
      throw e
    }
  },
  async login(username: string, password: string): Promise<User> {
    const r = await request<{ user: User; csrf: string }>('POST', '/api/auth/login', { username, password })
    csrf = r.csrf
    return r.user
  },
  async logout() {
    await request('POST', '/api/auth/logout')
    csrf = null
  },
  devices: () => request<Devices>('GET', '/api/devices'),
  availability: () => request<Availability>('GET', '/api/availability'),
  runs: () => request<Run[]>('GET', '/api/runs'),
  startJob: (kind: string, config: Record<string, unknown>, device?: string) =>
    request<{ run: string; device: string }>('POST', '/api/jobs', { kind, config, device }),
  control: (run: string, cmd: 'pause' | 'resume' | 'stop' | 'set', params?: Record<string, number>) =>
    request('POST', `/api/runs/${run}/control`, { cmd, params: params ?? {} }),
}

// ------------------------------------------------------------------ WebSocket
export type ServerMsg =
  | { type: 'status'; run: string; status: string; summary?: Record<string, unknown>; error?: string; device?: string; params?: number }
  | { type: 'metrics'; run: string; points: Record<string, number>[] }
  | { type: 'channel'; run: string; channel: string; data: any }
  | { type: 'log'; run: string; text: string }
  | { type: 'notice'; run: string; level: string; reason: string; message: string }
  | { type: 'availability'; guest_allowed: boolean; message: string | null; gpu_allowed: boolean }

type Listener = (m: ServerMsg) => void

export class LiveSocket {
  private ws: WebSocket | null = null
  private listeners = new Set<Listener>()
  private subs = new Map<string, string[]>()
  private closed = false
  private retry = 500

  connect() {
    this.closed = false
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${location.host}/api/ws`)
    this.ws = ws
    ws.onopen = () => {
      this.retry = 500
      for (const [run, channels] of this.subs) ws.send(JSON.stringify({ op: 'subscribe', run, channels }))
    }
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data) as ServerMsg
      for (const l of this.listeners) l(msg)
    }
    ws.onclose = (ev) => {
      if (this.closed || ev.code === 4401 || ev.code === 4403) return
      setTimeout(() => this.connect(), this.retry)
      this.retry = Math.min(this.retry * 2, 10_000)
    }
  }

  close() {
    this.closed = true
    this.ws?.close()
  }

  on(l: Listener) {
    this.listeners.add(l)
    return () => { this.listeners.delete(l) }
  }

  subscribe(run: string, channels: string[]) {
    this.subs.set(run, channels)
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ op: 'subscribe', run, channels }))
  }

  unsubscribe(run: string) {
    this.subs.delete(run)
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ op: 'unsubscribe', run }))
  }
}
