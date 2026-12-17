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

export interface AdminUser {
  id: number; username: string; role: Role; disabled: boolean; created_at: number; runs: number
  last_login: number | null; sessions: number; active_jobs: number; storage_mb: number
}
export interface Invite {
  id: number; note: string; created_at: number; expires_at: number; used_at: number | null; used_by: string | null
  state: 'open' | 'used' | 'revoked' | 'expired'
}
export interface AuditEntry { ts: number; action: string; user: string | null; detail: Record<string, unknown> | null }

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

export interface DatasetRow {
  id: string
  owner_id: number | null
  owner?: string | null
  name: string
  kind: 'tabular' | 'image' | 'text'
  source: string
  rows: number
  cols: number
  size_bytes: number
  meta: { target?: string | null; classes?: string[]; shape?: number[]; predefined_split?: boolean; description?: string
    series?: { value: string; time: string }; chars?: number; vocab?: number }
  created_at: number
}

export interface BuiltinInfo {
  key: string; id: string; name: string; kind: string; task: string; description: string
  download_mb: number; status: string
}

export interface ColumnProfile {
  name: string; kind: string; dtype: string; missing: number; unique: number
  mean?: number; std?: number; min?: number; q25?: number; median?: number; q75?: number; max?: number
  hist?: { counts: number[]; edges: number[] }
  top?: { value: string; count: number }[]; others?: number
}

export interface Profile {
  kind: 'tabular' | 'image' | 'text'
  chars?: number; lines?: number; words?: number; vocab?: number; unigram_bits?: number; sample?: string
  chars_top?: { ch: string; count: number }[]
  rows: number
  columns?: ColumnProfile[]
  correlation?: { columns: string[]; matrix: (number | null)[][] } | null
  target?: { name: string; task: string; classes?: { value: string; count: number }[] } | null
  shape?: number[]
  classes?: { value: string; count: number }[]
  pixel_mean?: number[]
  pixel_std?: number[]
  split?: { train: number; test: number }
}

export type DatasetDetail = DatasetRow & { profile: Profile }

export interface Recipe {
  target?: string | null; features?: string[] | null; task?: string
  val: number; test: number; stratify: boolean; seed: number; use_predefined_split: boolean
  missing: string; scaling: string; encoding: string
}

export interface JsonSchemaProp {
  type?: string; title?: string; description?: string; default?: unknown
  minimum?: number; maximum?: number; exclusiveMinimum?: number; exclusiveMaximum?: number
  enum?: string[]; const?: unknown; anyOf?: JsonSchemaProp[]
  advanced?: boolean // shown under "More settings"
}

export interface ClassicAlgo {
  key: string; name: string; family: 'regression' | 'classification' | 'supervised' | 'clustering' | 'dimred'
  tasks: string[]; description: string; default_delay_ms: number; gpu: boolean
  schema: { properties: Record<string, JsonSchemaProp> }
}

export type Activation = 'none' | 'relu' | 'leaky_relu' | 'gelu' | 'silu' | 'tanh' | 'sigmoid' | 'elu' | 'softplus'
export type NetLayer =
  | { type: 'dense'; units: number; activation: Activation; bias?: boolean }
  | { type: 'conv'; filters: number; kernel: number; stride: number; padding: 'same' | 'valid'; activation: Activation }
  | { type: 'pool'; mode: 'max' | 'avg'; size: number }
  | { type: 'globalpool'; mode: 'avg' | 'max' }
  | { type: 'batchnorm' }
  | { type: 'dropout'; p: number }
  | { type: 'flatten' }
  | { type: 'activation'; activation: Activation }
  | { type: 'residual'; layers: NetLayer[]; activation: Activation }
export interface NetGraph { layers: NetLayer[] }

export interface InferRow { path: string; type: string; shape: number[]; params: number; projection?: boolean; flatten?: boolean; children?: InferRow[] }
export type InferResult =
  | { ok: true; layers: InferRow[]; params: number; input: number[]; output: number[]; task: string; vram_mib: number
      free_vram_mib: number | null; total_vram_mib: number | null; lease_available: boolean }
  | { ok: false; error: string; path: string; input: number[]; task: string }

export interface SeqInfer {
  mode: 'text' | 'forecast' | 'rows'; block: number; n_in: number; n_out: number; params: number; vram_mib: number
  free_vram_mib: number | null; total_vram_mib: number | null; lease_available: boolean; column?: string
}
export interface GenStep { ch: string; p: number; top: [string, number][] }
export interface Generation { prompt: string; text: string; steps?: GenStep[] }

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

/** A file of a run exported as Python code; text is null for binary files (weights). */
export type CodeFile = { path: string; size: number; text: string | null }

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
  async redeem(code: string, username: string, password: string): Promise<User> {
    const r = await request<{ user: User; csrf: string }>('POST', '/api/auth/redeem', { code, username, password })
    csrf = r.csrf
    return r.user
  },
  admin: {
    users: () => request<AdminUser[]>('GET', '/api/admin/users'),
    patchUser: (id: number, body: { disabled?: boolean; logout?: boolean }) => request('PATCH', `/api/admin/users/${id}`, body),
    invites: () => request<Invite[]>('GET', '/api/admin/invites'),
    invite: (hours: number, note: string) => request<{ id: number; code: string; hours: number }>('POST', '/api/admin/invites', { hours, note }),
    revoke: (id: number) => request('DELETE', `/api/admin/invites/${id}`),
    audit: (limit = 200, before?: number) => request<AuditEntry[]>('GET', `/api/admin/audit?limit=${limit}${before ? `&before=${before}` : ''}`),
    settings: () => request<Record<string, number | boolean>>('GET', '/api/admin/settings'),
    setUnavailable: (unavailable: boolean) => request<Availability>('POST', '/api/admin/availability', { unavailable }),
  },
  async logout() {
    await request('POST', '/api/auth/logout')
    csrf = null
  },
  devices: () => request<Devices>('GET', '/api/devices'),
  availability: () => request<Availability>('GET', '/api/availability'),
  runs: () => request<Run[]>('GET', '/api/runs'),
  run: (id: string) => request<Run>('GET', `/api/runs/${id}`),
  startJob: (kind: string, config: Record<string, unknown>, device?: string) =>
    request<{ run: string; device: string; gpu_lease?: boolean }>('POST', '/api/jobs', { kind, config, device }),
  datasets: () => request<{ datasets: DatasetRow[]; builtin: BuiltinInfo[]; usage_bytes: number; quota_bytes: number | null }>('GET', '/api/datasets'),
  dataset: (id: string) => request<DatasetDetail>('GET', `/api/datasets/${id}`),
  datasetRows: (id: string, offset: number, limit: number, sort?: string, desc?: boolean) =>
    request<{ total: number; offset: number; columns: string[]; rows: unknown[][] }>('GET',
      `/api/datasets/${id}/rows?${new URLSearchParams({ offset: String(offset), limit: String(limit), ...(sort ? { sort, desc: String(!!desc) } : {}) })}`),
  scatter: (id: string, x: string, y: string, color?: string) =>
    request<{ x: (number | null)[]; y: (number | null)[]; total: number;
      color?: { kind: 'categorical'; categories: string[]; values: number[] } | { kind: 'continuous'; values: (number | null)[] } }>(
      'GET', `/api/datasets/${id}/scatter?${new URLSearchParams({ x, y, ...(color ? { color } : {}) })}`),
  images: (id: string, offset: number, limit: number, label?: number) =>
    request<{ total: number; offset: number; shape: number[]; items: { index: number; label: number; pixels: string }[] }>(
      'GET', `/api/datasets/${id}/images?${new URLSearchParams({ offset: String(offset), limit: String(limit), ...(label !== undefined ? { label: String(label) } : {}) })}`),
  loadBuiltin: (key: string) => request<{ status: string }>('POST', `/api/datasets/builtin/${key}`),
  synthetic: (name: string, spec: Record<string, unknown>) => request<DatasetRow>('POST', '/api/datasets/synthetic', { name, spec }),
  drawn: (name: string, points: { x: number; y: number; label: number }[]) =>
    request<DatasetRow>('POST', '/api/datasets/drawn', { name, spec: { points } }),
  setTarget: (id: string, target: string | null) => request<DatasetDetail>('POST', `/api/datasets/${id}/target`, { target }),
  prepare: (id: string, recipe: Recipe) => request<Record<string, any>>('POST', `/api/datasets/${id}/prepare`, recipe),
  deleteDataset: (id: string) => request('DELETE', `/api/datasets/${id}`),
  text: (id: string, offset = 0, limit = 4000) =>
    request<{ total: number; offset: number; text: string }>('GET', `/api/datasets/${id}/text?offset=${offset}&limit=${limit}`),
  seqSchema: () => request<{ model: { properties: Record<string, JsonSchemaProp> }; train: { properties: Record<string, JsonSchemaProp> } }>('GET', '/api/seq/schema'),
  seqInfer: (cfg: Record<string, unknown>) => request<SeqInfer>('POST', '/api/seq/infer', cfg),
  explain: (run: string, pixels: string, target: number | null) =>
    request<any>('POST', `/api/runs/${run}/explain`, { pixels, ...(target !== null ? { target } : {}) }),
  decode: (run: string, points: number[][]) =>
    request<{ shape: number[]; images: string[] }>('POST', `/api/runs/${run}/decode`, { points }),
  catalog: () => request<Record<string, { schema: { properties: Record<string, JsonSchemaProp> }; gpu: boolean }>>('GET', '/api/jobs/catalog'),
  generate: (run: string, body: { prompt: string; length: number; temperature: number; top_k: number }) =>
    request<Generation>('POST', `/api/runs/${run}/generate`, body),
  upload(file: File, onProgress: (frac: number) => void, asText = false): Promise<DatasetRow> {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `/api/datasets/upload?${new URLSearchParams({ filename: file.name, ...(asText ? { as_text: 'true' } : {}) })}`)
      xhr.setRequestHeader('content-type', 'application/octet-stream')
      if (csrf) xhr.setRequestHeader('x-csrf-token', csrf)
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
      xhr.onload = () => {
        let data: any = null
        try { data = JSON.parse(xhr.responseText) } catch { /* not json */ }
        if (xhr.status >= 200 && xhr.status < 300) resolve(data)
        else reject(new ApiError(xhr.status, data?.detail ?? `HTTP ${xhr.status}`))
      }
      xhr.onerror = () => reject(new ApiError(0, 'network error'))
      xhr.send(file)
    })
  },
  classicAlgorithms: () => request<ClassicAlgo[]>('GET', '/api/classic/algorithms'),
  report: (run: string) => request<{ eval: Record<string, any> | null; visuals: Record<string, any> | null; model?: Record<string, any> | null }>(
    'GET', `/api/runs/${run}/report`),
  nnSchema: () => request<{ train: { properties: Record<string, JsonSchemaProp> } }>('GET', '/api/nn/schema'),
  nnInfer: (body: { graph: NetGraph; dataset: string; recipe?: Record<string, unknown>; batch_size?: number; optimizer?: string }) =>
    request<InferResult>('POST', '/api/nn/infer', body),
  metrics: (run: string) => request<{ columns: Record<string, (number | null)[]> }>('GET', `/api/runs/${run}/metrics`),
  exportUrl: (run: string, format: 'onnx' | 'pt2') => `/api/runs/${run}/export?format=${format}`,
  reportUrl: (run: string) => `/api/runs/${run}/report.html`,
  code: (run: string) => request<{ folder: string; files: CodeFile[] }>('GET', `/api/runs/${run}/code`),
  codeZipUrl: (run: string) => `/api/runs/${run}/code.zip`,
  exportFormats: () => request<{ onnx: boolean; pt2: boolean }>('GET', '/api/export/formats'),
  deleteRun: (run: string) => request('DELETE', `/api/runs/${run}`),
  checkpointUrl: (run: string, which: 'best' | 'last' | 'model' = 'best') => `/api/runs/${run}/checkpoint?which=${which}`,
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
