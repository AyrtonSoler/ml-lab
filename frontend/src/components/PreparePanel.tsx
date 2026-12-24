import { useState } from 'react'
import { api, ApiError, type DatasetDetail, type Recipe } from '../api'
import { fmt } from './DataTable'
import { classPalette, rgb } from './palette'

const DEFAULT: Recipe = {
  val: 0.15, test: 0.15, stratify: true, seed: 0, use_predefined_split: true,
  missing: 'median', scaling: 'standard', encoding: 'onehot',
}

export const SCALING_HELP: Record<string, string> = {
  standard: 'Subtracts the mean and divides by the standard deviation (mean 0, σ 1).',
  minmax: 'Maps each column to the range [0, 1].',
  robust: 'Uses the median and interquartile range, so outliers matter less.',
  none: 'Leaves the values as they are.',
}

export function ScalingOptions() {
  return <>
    <option value="standard">standardize (mean 0, spread 1)</option><option value="minmax">squeeze into 0 to 1</option>
    <option value="robust">robust to outliers</option><option value="none">leave as they are</option>
  </>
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
    <div className="card prepare">
      <h3 className="card-title">Try a preparation</h3>
      <p className="card-sub">How the rows are split for training and checking, and how the values are cleaned up before a
        model sees them. This only shows the result: nothing is saved, and each training page has the same settings.</p>
      <div>
        <div className="grid3">
          {tabular && (
            <label>Target
              <select value={r.target ?? ''} onChange={(e) => set('target', e.target.value || null)}>
                <option value="">no target (clustering and maps)</option>
                {cols.map((c) => <option key={c}>{c}</option>)}
              </select>
            </label>
          )}
          <label>Rows for validation: {Math.round(r.val * 100)}%
            <input type="range" min={0} max={0.4} step={0.05} value={r.val} onChange={(e) => set('val', Number(e.target.value))} /></label>
          <label>Rows for the final test: {Math.round(r.test * 100)}%
            <input type="range" min={0} max={0.5} step={0.05} value={r.test} onChange={(e) => set('test', Number(e.target.value))} /></label>
          {tabular && <>
            <label>Empty cells
              <select value={r.missing} onChange={(e) => set('missing', e.target.value)}>
                <option value="median">fill with the median</option><option value="mean">fill with the mean</option>
                <option value="most_frequent">fill with the most common value</option><option value="zero">fill with 0</option>
                <option value="drop">drop those rows</option>
              </select></label>
            <label>Scaling
              <select value={r.scaling} onChange={(e) => set('scaling', e.target.value)} title={SCALING_HELP[r.scaling]}>
                <ScalingOptions />
              </select></label>
            <label>Category columns
              <select value={r.encoding} onChange={(e) => set('encoding', e.target.value)}>
                <option value="onehot">one column per value (one-hot)</option><option value="ordinal">one number per value</option>
              </select></label>
          </>}
          <label className="check"><input type="checkbox" checked={r.stratify} onChange={(e) => set('stratify', e.target.checked)} /> keep the same share of each class in every split</label>
          {ds.meta.predefined_split && (
            <label className="check"><input type="checkbox" checked={r.use_predefined_split} onChange={(e) => set('use_predefined_split', e.target.checked)} /> use the official train/test split</label>
          )}
          <label>Seed<input type="number" min={0} value={r.seed} onChange={(e) => set('seed', Number(e.target.value))} /></label>
        </div>
        <div className="split-bar">
          <span style={{ width: `${train}%` }} className="s-train">training {train}%</span>
          {r.val > 0 && <span style={{ width: `${r.val * 100}%` }} className="s-val">validation {Math.round(r.val * 100)}%</span>}
          {r.test > 0 && <span style={{ width: `${r.test * 100}%` }} className="s-test">test {Math.round(r.test * 100)}%</span>}
        </div>
        {tabular && <p className="muted small">Scaling: {SCALING_HELP[r.scaling]}</p>}
        {error && <p className="error">{error}</p>}
        <button className="primary self-start" onClick={run} disabled={busy}>{busy ? 'Preparing…' : 'Show the result'}</button>
      </div>

      {res && (
        <div className="prepare-result">
          <p className="small">
            Scaling and fill values were computed on the <b>training</b> split only, then applied to validation and
            test. The model never sees statistics from the data it is scored on, so nothing leaks.
          </p>
          <div className="splits">
            {(['train', 'val', 'test'] as const).filter((k) => res.splits[k]).map((k) => [k, res.splits[k]] as [string, any]).map(([k, v]) => (
              <div key={k} className="split-card">
                <strong>{k === 'train' ? 'Training' : k === 'val' ? 'Validation' : 'Test'}</strong>
                <span className="muted">{v.rows.toLocaleString()} rows</span>
                {v.class_counts && <ClassBar counts={v.class_counts} names={res.classes ?? []} />}
                {v.target_mean !== undefined && <span className="muted small">Target mean {fmt(v.target_mean)}, spread {fmt(v.target_std)}</span>}
              </div>
            ))}
          </div>
          {res.classes?.length > 0 && (
            <div className="legend">
              {res.classes.slice(0, 12).map((c: string, i: number) => <span key={c}><i style={{ background: rgb(classPalette()[i % classPalette().length]) }} />{c}</span>)}
              <span className="muted">The bars show the share of each class in every split.</span>
            </div>
          )}
          {tabular && (
            <>
              <dl className="facts">
                <div><dt>Task</dt><dd>{res.task === 'classification' ? 'classification' : res.task === 'regression' ? 'regression' : 'no target'}</dd></div>
                <div><dt>Columns in</dt><dd>{res.numeric.length} numbers, {res.categorical.length} categories</dd></div>
                <div><dt>Inputs to the model</dt><dd>{res.features_out}</dd></div>
                {res.rows_dropped > 0 && <div><dt>Rows dropped</dt><dd>{res.rows_dropped}</dd></div>}
              </dl>
              {res.left_out?.length > 0 && <p className="muted small">Left out {res.left_out.join(', ')}, because almost every row has a different value.</p>}
              {res.preview.rows.length > 0 && (
                <div className="preview">
                  <h4>The first training rows after these steps</h4>
                  <table><thead><tr>{res.preview.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
                    <tbody>{res.preview.rows.map((row: number[], i: number) => <tr key={i}>{row.map((v, j) => <td key={j}>{fmt(v)}</td>)}</tr>)}</tbody>
                  </table>
                </div>
              )}
            </>
          )}
          {!tabular && (
            <p className="small muted">
              Pixels are normalized with the training images only: mean {res.pixel_mean.join(', ')}, spread {res.pixel_std.join(', ')}.
              {res.predefined_split ? ' The official split is used.' : ''}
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
