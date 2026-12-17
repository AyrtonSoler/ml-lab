import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { api, ApiError, type BuiltinInfo, type DatasetDetail, type DatasetRow, type User } from '../api'
import { ClassCounts, ColumnList } from '../components/ColumnCards'
import { DataTable } from '../components/DataTable'
import { Editor2D } from '../components/Editor2D'
import { ImageGrid } from '../components/ImageGrid'
import { PreparePanel } from '../components/PreparePanel'
import { TextView } from '../components/TextView'
import { CorrHeatmap, Scatter } from '../components/Scatter'
import { asButton } from '../a11y'

type View = 'summary' | 'table' | 'relations' | 'images' | 'prepare' | 'text'

const KIND_NAME: Record<string, string> = { image: 'images', tabular: 'table', text: 'text' }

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
    if (!window.confirm(`Delete the dataset "${ds.name}"? This cannot be undone.`)) return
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
  const builtinOf = (id: string) => list?.builtin.find((b) => b.id === id)
  const description = detail ? (builtinOf(detail.id)?.description ?? detail.meta.description) : undefined
  const groups: [string, BuiltinInfo[]][] = [
    ['Tables', list?.builtin.filter((b) => b.kind === 'tabular' && b.task !== 'series') ?? []],
    ['Time series', list?.builtin.filter((b) => b.task === 'series') ?? []],
    ['Images', list?.builtin.filter((b) => b.kind === 'image') ?? []],
    ['Text', list?.builtin.filter((b) => b.kind === 'text') ?? []],
  ]
  const views: [View, string][] = detail?.kind === 'tabular'
    ? [['summary', 'Columns'], ['table', 'Rows'], ['relations', 'Relations'], ['prepare', 'Prepare']]
    : detail?.kind === 'text' ? [['summary', 'Summary'], ['text', 'Read it']]
    : [['summary', 'Summary'], ['images', 'Images'], ['prepare', 'Prepare']]

  return (
    <div className="bench">
      <aside className={`bench-side ${dragOver ? 'drop-over' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true) }} onDragLeave={() => setDragOver(false)} onDrop={onDrop}>
        <div className="side-body">
          <section>
            <h3>Add your own</h3>
            <p className="muted small">Drop a file anywhere on this panel, or choose one. Tables as CSV, TSV, Parquet or NPZ.
              Images as a ZIP with one folder per class.</p>
            <input ref={fileInput} type="file" hidden accept={asText ? '.txt,.md,.py,.json,.csv,.tsv' : '.csv,.tsv,.txt,.parquet,.npz,.zip'}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) sendFile(f); e.target.value = '' }} />
            <div className="side-buttons">
              <button onClick={() => fileInput.current?.click()} disabled={upload !== null}>
                {upload !== null ? `Uploading ${Math.round(upload * 100)}%…` : 'Upload a file'}
              </button>
              <button onClick={() => { setCreating(true); setSelected(null) }}>Draw 2D points</button>
            </div>
            <label className="check"><input type="checkbox" checked={asText} onChange={(e) => setAsText(e.target.checked)} />
              The file is plain text, for a language model</label>
            {list?.quota_bytes && <p className="muted small">You are using {mb(list.usage_bytes)} of your {mb(list.quota_bytes)}.</p>}
          </section>
          <section className="dslist">
            <h3>Yours</h3>
            {own.length === 0 && <p className="muted small">Nothing uploaded or drawn yet.</p>}
            <ul>
              {own.map((d) => (
                <li key={d.id} className={selected === d.id ? 'active' : ''} onClick={() => open(d.id)} {...asButton} aria-current={(selected === d.id) || undefined}>
                  <span className="grow">{d.name}</span>
                  {user.role === 'admin' && d.owner && d.owner !== user.username && <span className="tag">{d.owner}</span>}
                  <span className="muted small">{d.rows.toLocaleString()} {d.kind === 'image' ? 'images' : d.kind === 'text' ? 'lines' : 'rows'}</span>
                </li>
              ))}
            </ul>
          </section>
          {groups.filter(([, bs]) => bs.length).map(([title, bs]) => (
            <section key={title} className="dslist">
              <h3>{title}</h3>
              <ul>
                {bs.map((b) => (
                  <li key={b.key} className={selected === b.id ? 'active' : ''} onClick={() => loadBuiltin(b)} {...asButton} aria-current={(selected === b.id) || undefined} title={b.description}>
                    <span className="grow">{b.name}</span>
                    {b.status === 'available' && (
                      <span className="muted small">{b.download_mb ? (user.role === 'admin' ? `${b.download_mb} MB to download` : 'admin only') : 'click to add'}</span>
                    )}
                    {b.status === 'downloading' && <span className="muted small">downloading…</span>}
                    {b.status.startsWith('error') && <span className="error small" title={b.status}>failed</span>}
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </aside>

      <section className="bench-main">
        {error && <div className="notice-line" role="alert">{error}</div>}
        {creating && (
          <>
            <div className="run-head"><div><h2>New 2D points</h2>
              <p className="muted small">Draw points by hand or generate a classic shape. Two features and a class, the
                easiest data to watch a model learn.</p></div></div>
            <div className="card"><Editor2D onCreated={async (ds) => { await refresh(); open(ds.id) }} /></div>
          </>
        )}
        {!creating && !selected && (
          <div className="empty-state">
            <h2>Look at the data before training</h2>
            <p>Pick a dataset on the left to see its columns, rows and how they relate. The built-in ones are ready to use.
              You can also upload your own file or draw a few points on a plane.</p>
          </div>
        )}
        {!creating && selected && !detail && <p className="muted">Loading…</p>}
        {!creating && detail && (
          <>
            <div className="run-head">
              <div>
                <h2>{builtinOf(detail.id)?.name ?? detail.name} <span className="pill">{KIND_NAME[detail.kind]}</span></h2>
                {description && <p className="muted small">{description}</p>}
              </div>
              <div className="spacer" />
              {playgroundReady(detail) && <button className="small" title="Uses the first 2 numeric columns and the target as the class"
                onClick={() => onTrain(detail.id)}>Train a 2D network on it</button>}
              {canEdit && (detail.owner_id !== null || user.role === 'admin') && (
                <button className="small danger" onClick={() => remove(detail)}>Delete</button>
              )}
            </div>
            <div className="view-tabs" role="tablist">
              {views.map(([k, l]) => (
                <button key={k} role="tab" aria-selected={view === k} className={view === k ? 'on' : ''} onClick={() => setView(k)}>{l}</button>
              ))}
            </div>

            {view === 'summary' && detail.kind === 'tabular' && (
              <div className="card">
                <dl className="facts">
                  <div><dt>Rows</dt><dd>{detail.rows.toLocaleString()}</dd></div>
                  <div><dt>Columns</dt><dd>{detail.cols}</dd></div>
                  <div><dt>Size</dt><dd>{mb(detail.size_bytes)}</dd></div>
                  <div><dt>Target</dt><dd>{detail.profile.target
                    ? <>{detail.profile.target.name} <span className="muted">({detail.profile.target.task})</span></> : 'none'}</dd></div>
                </dl>
                <p className="card-sub">The target is the column a model learns to predict. {canEdit
                  ? detail.profile.target ? <>Pick another one below, or <a onClick={() => setTarget(null)}>remove it</a> to use the table without one.</>
                    : 'Pick one below.' : ''}</p>
                <ColumnList columns={detail.profile.columns ?? []} rows={detail.rows} target={detail.profile.target?.name}
                  onTarget={canEdit ? (c) => setTarget(c) : undefined} />
              </div>
            )}
            {view === 'summary' && detail.kind === 'image' && (
              <div className="card">
                <dl className="facts">
                  <div><dt>Images</dt><dd>{detail.rows.toLocaleString()}</dd></div>
                  <div><dt>Size</dt><dd>{detail.profile.shape?.[1]}×{detail.profile.shape?.[0]} pixels</dd></div>
                  <div><dt>Colors</dt><dd>{detail.profile.shape?.[2] === 3 ? 'color' : 'grayscale'}</dd></div>
                  <div><dt>Classes</dt><dd>{detail.profile.classes?.length}</dd></div>
                  {detail.profile.split && <div><dt>Official split</dt>
                    <dd>{detail.profile.split.train.toLocaleString()} for training, {detail.profile.split.test.toLocaleString()} for testing</dd></div>}
                </dl>
                <h3 className="card-title">Images per class</h3>
                <p className="card-sub">A class with far fewer images than the rest is harder to learn.</p>
                <ClassCounts top={detail.profile.classes ?? []} />
              </div>
            )}
            {detail.kind === 'text' && (view === 'summary' || view === 'text') && (
              <div className="card"><TextView ds={detail} full={view === 'text'} /></div>
            )}
            {view === 'table' && detail.kind === 'tabular' && (
              <div className="card"><DataTable id={detail.id} total={detail.rows} columns={allCols} /></div>
            )}
            {view === 'relations' && detail.kind === 'tabular' && (
              <div className="card">
                <div className="relations">
                  <figure>
                    <h4>Two columns against each other</h4>
                    <p className="card-sub">One dot per row, colored by the column you pick. If the colors form clear areas, these two columns already say a lot about it.</p>
                    {numeric.length >= 1
                      ? <Scatter key={detail.id} id={detail.id} numeric={numeric} all={allCols} defaultColor={detail.profile.target?.name}
                        prefer={detail.profile.columns?.filter((c) => c.kind === 'numeric' && c.unique >= 10 && c.name !== detail.profile.target?.name).map((c) => c.name)} />
                      : <p className="muted">There are no numeric columns to plot.</p>}
                  </figure>
                  {detail.profile.correlation && (
                    <figure>
                      <h4>How columns move together</h4>
                      <p className="card-sub">Blue: when one goes up, the other goes up too. Orange: the other goes down. Darker is stronger. Hover a square for its value.</p>
                      <CorrHeatmap {...detail.profile.correlation} />
                    </figure>
                  )}
                </div>
              </div>
            )}
            {view === 'images' && detail.kind === 'image' && (
              <div className="card"><ImageGrid id={detail.id} classes={detail.profile.classes ?? []} /></div>
            )}
            {view === 'prepare' && detail.kind !== 'text' && <PreparePanel key={detail.id} ds={detail} />}
          </>
        )}
      </section>
    </div>
  )
}

const mb = (b: number) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : b >= 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`)
