import { useState } from 'react'
import { api, ApiError, type DatasetDetail, type Recipe } from '../api'
import { fmt } from './DataTable'
import { classPalette, rgb } from './palette'

const DEFAULT: Recipe = {
  val: 0.15, test: 0.15, stratify: true, seed: 0, use_predefined_split: true,
  missing: 'median', scaling: 'standard', encoding: 'onehot',
}

const HELP: Record<string, string> = {
  standard: 'Subtracts the mean and divides by the standard deviation (mean 0, σ 1).',
  minmax: 'Maps each column to the range [0, 1].',
  robust: 'Uses the median and interquartile range, so outliers matter less.',
  none: 'Leaves the values as they are.',
}

export function PreparePanel({ ds }: { ds: DatasetDetail }) {
  const tabular = ds.kind === 'tabular'
  const [r, setR] = useState<Recipe>({ ...DEFAULT, target: ds.meta.target ?? null })
  const [res, setRes] = useState<Record<string, any> | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const set = (k: keyof Recipe, v: unknown) => setR((x) => ({ ...x, [k]: v }))

  async function run() {
    setBusy(true); setError(null)
    try { setRes(await api.prepare(ds.id, r)) } catch (e) {
      setError(e instanceof ApiError && Array.isArray(e.detail) ? e.detail.map((d: any) => d.msg).join('; ') : String((e as Error).message))
    } finally { setBusy(false) }
  }

  const train = Math.round((1 - r.val - r.test) * 100)
  const cols = ds.profile.columns?.map((c) => c.name) ?? []
  return (
    <div className="prepare">
      <div className="card inner">
        <div className="grid3">
          {tabular && (
            <label>Target
              <select value={r.target ?? ''} onChange={(e) => set('target', e.target.value || null)}>
                <option value="">(no target: unsupervised)</option>
                {cols.map((c) => <option key={c}>{c}</option>)}
              </select>
            </label>
          )}
          <label>Validation: {Math.round(r.val * 100)}%
            <input type="range" min={0} max={0.4} step={0.05} value={r.val} onChange={(e) => set('val', Number(e.target.value))} /></label>
          <label>Test: {Math.round(r.test * 100)}%
            <input type="range" min={0} max={0.5} step={0.05} value={r.test} onChange={(e) => set('test', Number(e.target.value))} /></label>
          {tabular && <>
            <label>Missing values
              <select value={r.missing} onChange={(e) => set('missing', e.target.value)}>
                <option value="median">fill with the median</option><option value="mean">fill with the mean</option>
                <option value="most_frequent">fill with the most common value</option><option value="zero">fill with 0</option>
                <option value="drop">drop those rows</option>
              </select></label>
            <label>Scaling
              <select value={r.scaling} onChange={(e) => set('scaling', e.target.value)} title={HELP[r.scaling]}>
                <option value="standard">standardize (z-score)</option><option value="minmax">min-max [0,1]</option>
                <option value="robust">robust (median/IQR)</option><option value="none">none</option>
              </select></label>
            <label>Categories
              <select value={r.encoding} onChange={(e) => set('encoding', e.target.value)}>
                <option value="onehot">one-hot</option><option value="ordinal">ordinal</option>
              </select></label>
          </>}
          <label className="check"><input type="checkbox" checked={r.stratify} onChange={(e) => set('stratify', e.target.checked)} /> keep class proportions in each split</label>
          {ds.meta.predefined_split && (
            <label className="check"><input type="checkbox" checked={r.use_predefined_split} onChange={(e) => set('use_predefined_split', e.target.checked)} /> use the official train/test split</label>
          )}
          <label>Seed<input type="number" min={0} value={r.seed} onChange={(e) => set('seed', Number(e.target.value))} /></label>
        </div>
        <div className="split-bar">
          <span style={{ width: `${train}%` }} className="s-train">entrenamiento {train}%</span>
          {r.val > 0 && <span style={{ width: `${r.val * 100}%` }} className="s-val">val {Math.round(r.val * 100)}%</span>}
          {r.test > 0 && <span style={{ width: `${r.test * 100}%` }} className="s-test">test {Math.round(r.test * 100)}%</span>}
        </div>
        {tabular && <small className="muted">{HELP[r.scaling]}</small>}
        {error && <p className="error">{error}</p>}
        <button className="self-start" onClick={run} disabled={busy}>{busy ? 'Preparando…' : 'Aplicar receta'}</button>
      </div>

      {res && (
        <div className="card inner">
          <p className="ok-text small">
            Scaling and fill values were computed on the <b>training</b> split only, then applied to validation and
            test. The model never sees statistics from the data it is scored on, so nothing leaks.
          </p>
          <div className="splits">
            {(['train', 'val', 'test'] as const).filter((k) => res.splits[k]).map((k) => [k, res.splits[k]] as [string, any]).map(([k, v]) => (
              <div key={k} className="split-card">
                <strong>{k === 'train' ? 'Training' : k === 'val' ? 'Validation' : 'Test'}</strong>
                <span>{v.rows.toLocaleString()} rows</span>
                {v.class_counts && <ClassBar counts={v.class_counts} names={res.classes ?? []} />}
                {v.target_mean !== undefined && <small className="muted">target: mean {fmt(v.target_mean)} · σ {fmt(v.target_std)}</small>}
              </div>
            ))}
          </div>
          {tabular && (
            <>
              <p className="small muted">
                Task: <b>{res.task === 'classification' ? 'classification' : res.task === 'regression' ? 'regression' : 'no target'}</b>
                {' · '}{res.numeric.length} numeric, {res.categorical.length} categorical ({res.encoding})
                {' → '}<b>{res.features_out}</b> input features
                {res.rows_dropped > 0 && ` · ${res.rows_dropped} rows dropped`}
                {res.left_out?.length > 0 && ` · left out ${res.left_out.join(', ')} (a different value in most rows)`}
              </p>
              {res.preview.rows.length > 0 && (
                <div className="preview">
                  <small className="muted">First training rows after the transform:</small>
                  <table><thead><tr>{res.preview.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
                    <tbody>{res.preview.rows.map((row: number[], i: number) => <tr key={i}>{row.map((v, j) => <td key={j}>{fmt(v)}</td>)}</tr>)}</tbody>
                  </table>
                </div>
              )}
            </>
          )}
          {!tabular && (
            <p className="small muted">
              Normalization from the training split: pixel mean {res.pixel_mean.join(', ')} · σ {res.pixel_std.join(', ')}
              {res.predefined_split ? ' · official split' : ''}
            </p>
          )}
        </div>
      )}
    </div>
  )
}

function ClassBar({ counts, names }: { counts: number[]; names: string[] }) {
  const total = counts.reduce((a, b) => a + b, 0) || 1
  return (
    <div className="classbar" title={counts.map((c, i) => `${names[i] ?? i}: ${c}`).join('\n')}>
      {counts.map((c, i) => <span key={i} style={{ width: `${(100 * c) / total}%`, background: rgb(classPalette()[i % classPalette().length]) }} />)}
    </div>
  )
}
