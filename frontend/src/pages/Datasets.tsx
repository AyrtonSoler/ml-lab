import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { api, ApiError, type BuiltinInfo, type DatasetDetail, type DatasetRow, type User } from '../api'
import { ColumnCards } from '../components/ColumnCards'
import { DataTable } from '../components/DataTable'
import { Editor2D } from '../components/Editor2D'
import { ImageGrid } from '../components/ImageGrid'
import { PreparePanel } from '../components/PreparePanel'
import { TextView } from '../components/TextView'
import { CorrHeatmap, Scatter } from '../components/Scatter'

type View = 'summary' | 'table' | 'relations' | 'images' | 'prepare' | 'text'

const ICON: Record<string, string> = { image: '▦', tabular: '☰', text: '¶' }
const KIND_NAME: Record<string, string> = { image: 'imágenes', tabular: 'tabla', text: 'texto' }

export function playgroundReady(ds: DatasetDetail): boolean {
  const p = ds.profile
  if (ds.kind !== 'tabular' || !p.target || p.target.task !== 'classification') return false
  const numeric = p.columns?.filter((c) => c.kind === 'numeric' && c.name !== p.target!.name).length ?? 0
  return numeric >= 2 && (p.target.classes?.length ?? 99) <= 5
}

export function Datasets({ user, onTrain }: { user: User; onTrain: (datasetId: string) => void }) {
  const [list, setList] = useState<{ datasets: DatasetRow[]; builtin: BuiltinInfo[]; usage_bytes: number; quota_bytes: number | null } | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [detail, setDetail] = useState<DatasetDetail | null>(null)
  const [view, setView] = useState<View>('summary')
  const [creating, setCreating] = useState(false)
  const [upload, setUpload] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [asText, setAsText] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const refresh = useCallback(() => api.datasets().then(setList).catch(() => {}), [])
  useEffect(() => { refresh() }, [refresh])

  // Poll while a built-in is downloading.
  useEffect(() => {
    if (!list?.builtin.some((b) => b.status === 'downloading')) return
    const t = setInterval(refresh, 2000)
    return () => clearInterval(t)
  }, [list, refresh])

  useEffect(() => {
    if (!selected) { setDetail(null); return }
    setDetail(null)
    api.dataset(selected).then((d) => {
      setDetail(d)
      setView((v) => (d.kind === 'text' ? (v === 'text' ? v : 'summary')
        : d.kind === 'image' && (v === 'table' || v === 'relations' || v === 'text') ? 'images'
        : d.kind === 'tabular' && (v === 'images' || v === 'text') ? 'table' : v))
    }).catch((e) => setError(e.message))
  }, [selected])

  function open(id: string) { setCreating(false); setSelected(id); setError(null) }

  async function sendFile(f: File) {
    setError(null); setUpload(0)
    try {
      const ds = await api.upload(f, setUpload, asText)
      await refresh(); open(ds.id)
    } catch (e) { setError(e instanceof ApiError ? e.message : String(e)) } finally { setUpload(null) }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault(); setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) sendFile(f)
  }

  async function loadBuiltin(b: BuiltinInfo) {
    if (b.status === 'ready') { open(b.id); return }
    setError(null)
    try { await api.loadBuiltin(b.key); await refresh() } catch (e) { setError((e as Error).message) }
  }

  async function remove(ds: DatasetRow) {
    if (!window.confirm(`¿Borrar el dataset "${ds.name}"? Esta acción no se puede deshacer.`)) return
    await api.deleteDataset(ds.id)
    setSelected(null); refresh()
  }

  async function setTarget(col: string | null) {
    if (!detail) return
    try { setDetail(await api.setTarget(detail.id, col)); refresh() } catch (e) { setError((e as Error).message) }
  }

  const own = list?.datasets.filter((d) => d.owner_id !== null) ?? []
  const canEdit = detail && (user.role === 'admin' || detail.owner_id === user.id)
  const numeric = detail?.profile.columns?.filter((c) => c.kind === 'numeric').map((c) => c.name) ?? []
  const allCols = detail?.profile.columns?.map((c) => c.name) ?? []

  return (
    <main>
      <aside>
        <section className={`card dropzone ${dragOver ? 'over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }} onDragLeave={() => setDragOver(false)} onDrop={onDrop}>
          <h2>Cargar datos</h2>
          <p className="muted small">Arrastra un archivo aquí: CSV, TSV, Parquet, NPZ o un ZIP de imágenes con una carpeta por clase.
            Para modelos de lenguaje, sube un texto en UTF-8 marcando «es texto».</p>
          <input ref={fileInput} type="file" hidden accept={asText ? '.txt,.md,.py,.json,.csv,.tsv' : '.csv,.tsv,.txt,.parquet,.npz,.zip'}
            onChange={(e) => { const f = e.target.files?.[0]; if (f) sendFile(f); e.target.value = '' }} />
          <div className="row-controls">
            <button onClick={() => fileInput.current?.click()} disabled={upload !== null}>
              {upload !== null ? `Subiendo ${Math.round(upload * 100)}%…` : 'Elegir archivo'}
            </button>
            <button className="ghost" onClick={() => { setCreating(true); setSelected(null) }}>✎ Crear 2D</button>
          </div>
          <label className="check small"><input type="checkbox" checked={asText} onChange={(e) => setAsText(e.target.checked)} />
            es texto (para modelos de lenguaje)</label>
          {list?.quota_bytes && (
            <small className="muted">Espacio usado: {mb(list.usage_bytes)} de {mb(list.quota_bytes)}</small>
          )}
        </section>

        <section className="card dslist">
          <h2>Integrados</h2>
          <ul>
            {list?.builtin.map((b) => (
              <li key={b.key} className={selected === b.id ? 'active' : ''} onClick={() => loadBuiltin(b)} title={b.description}>
                <span className={`kind ${b.kind}`}>{ICON[b.kind] ?? '☰'}</span>
                <span className="grow">{b.name}</span>
                {b.status === 'ready' && <span className="dot done" />}
                {b.status === 'available' && (
                  <span className="muted small">{b.download_mb ? (user.role === 'admin' ? `↓ ${b.download_mb} MB` : 'solo admin') : 'cargar'}</span>
                )}
                {b.status === 'downloading' && <span className="muted small">descargando…</span>}
                {b.status.startsWith('error') && <span className="error small" title={b.status}>error</span>}
              </li>
            ))}
          </ul>
          <h2>Mis datasets</h2>
          {own.length === 0 && <p className="muted small">Aún no subes ni creas datasets.</p>}
          <ul>
            {own.map((d) => (
              <li key={d.id} className={selected === d.id ? 'active' : ''} onClick={() => open(d.id)}>
                <span className={`kind ${d.kind}`}>{ICON[d.kind] ?? '☰'}</span>
                <span className="grow">{d.name}</span>
                {user.role === 'admin' && d.owner && d.owner !== user.username && <span className="tag">{d.owner}</span>}
                <span className="muted small">{d.rows.toLocaleString()}</span>
              </li>
            ))}
          </ul>
        </section>
      </aside>

      <section className="live">
        {error && <div className="banner warn inline">⚠ {error}</div>}
        {creating && (
          <div className="card">
            <h2>Nuevo dataset 2D</h2>
            <Editor2D onCreated={async (ds) => { await refresh(); open(ds.id) }} />
          </div>
        )}
        {!creating && !selected && <div className="empty muted">Elige un dataset, sube uno o crea uno en 2D.</div>}
        {!creating && selected && !detail && <div className="empty muted">Cargando…</div>}
        {!creating && detail && (
          <>
            <div className="card toolbar">
              <strong>{detail.name}</strong>
              <span className="tag">{KIND_NAME[detail.kind]}</span>
              <span className="muted small">
                {detail.kind === 'text' ? `${(detail.meta.chars ?? 0).toLocaleString()} caracteres · ${detail.meta.vocab} distintos` : `${detail.rows.toLocaleString()} ${detail.kind === 'image' ? 'imágenes' : 'filas'}`}
                {detail.kind === 'tabular' && ` · ${detail.cols} columnas`} · {mb(detail.size_bytes)} · {detail.source}
              </span>
              <div className="spacer" />
              {playgroundReady(detail) && <button className="small" title="Usa las 2 primeras columnas numéricas como x1, x2 y el objetivo como clase" onClick={() => onTrain(detail.id)}>▶ Entrenar MLP con estos datos</button>}
              {canEdit && (detail.owner_id !== null || user.role === 'admin') && (
                <button className="small danger" onClick={() => remove(detail)}>Borrar</button>
              )}
            </div>
            {detail.meta.description && <p className="muted small">{detail.meta.description}</p>}
            <div className="tabs">
              {(detail.kind === 'tabular'
                ? [['summary', 'Resumen'], ['table', 'Tabla'], ['relations', 'Relaciones'], ['prepare', 'Preparar']]
                : detail.kind === 'text' ? [['summary', 'Resumen'], ['text', 'Texto']]
                : [['summary', 'Resumen'], ['images', 'Imágenes'], ['prepare', 'Preparar']]
              ).map(([k, l]) => <button key={k} className={view === k ? 'tab active' : 'tab'} onClick={() => setView(k as View)}>{l}</button>)}
            </div>

            {view === 'summary' && detail.kind === 'tabular' && (
              <div className="card">
                <p className="small muted">
                  Objetivo: <b>{detail.profile.target?.name ?? 'ninguno'}</b>
                  {detail.profile.target && ` (${detail.profile.target.task === 'classification' ? 'clasificación' : 'regresión'})`}
                  {canEdit && detail.profile.target && <> · <a onClick={() => setTarget(null)}>quitar</a></>}
                </p>
                <ColumnCards columns={detail.profile.columns ?? []} rows={detail.rows} target={detail.profile.target?.name}
                  onTarget={canEdit ? (c) => setTarget(c) : undefined} />
              </div>
            )}
            {view === 'summary' && detail.kind === 'image' && (
              <div className="card">
                <p className="small">
                  {detail.profile.shape?.join(' × ')} · {detail.profile.classes?.length} clases
                  {detail.profile.split && ` · split oficial: ${detail.profile.split.train.toLocaleString()} entrenamiento / ${detail.profile.split.test.toLocaleString()} prueba`}
                  {' · '}media de píxel {detail.profile.pixel_mean?.join(', ')}
                </p>
                <ColumnCards rows={detail.rows} columns={[{ name: 'clase', kind: 'categorical', dtype: 'int', missing: 0,
                  unique: detail.profile.classes?.length ?? 0, top: detail.profile.classes }]} />
              </div>
            )}
            {detail.kind === 'text' && (view === 'summary' || view === 'text') && (
              <div className="card"><TextView ds={detail} full={view === 'text'} /></div>
            )}
            {view === 'table' && detail.kind === 'tabular' && (
              <div className="card"><DataTable id={detail.id} total={detail.rows} columns={allCols} /></div>
            )}
            {view === 'relations' && detail.kind === 'tabular' && (
              <div className="row">
                <div className="card">
                  {numeric.length >= 1
                    ? <Scatter id={detail.id} numeric={numeric} all={allCols} defaultColor={detail.profile.target?.name} />
                    : <p className="muted">No hay columnas numéricas para graficar.</p>}
                </div>
                {detail.profile.correlation && (
                  <div className="card grow"><CorrHeatmap {...detail.profile.correlation} /></div>
                )}
              </div>
            )}
            {view === 'images' && detail.kind === 'image' && (
              <div className="card"><ImageGrid id={detail.id} classes={detail.profile.classes ?? []} /></div>
            )}
            {view === 'prepare' && detail.kind !== 'text' && <PreparePanel key={detail.id} ds={detail} />}
          </>
        )}
      </section>
    </main>
  )
}

const mb = (b: number) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : `${(b / 2 ** 20).toFixed(1)} MB`)
