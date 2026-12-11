import { useState } from 'react'
import { api, ApiError, type DatasetDetail, type Recipe } from '../api'
import { fmt } from './DataTable'
import { classPalette, rgb } from './palette'

const DEFAULT: Recipe = {
  val: 0.15, test: 0.15, stratify: true, seed: 0, use_predefined_split: true,
  missing: 'median', scaling: 'standard', encoding: 'onehot',
}

const HELP: Record<string, string> = {
  standard: 'Resta la media y divide entre la desviación estándar (media 0, σ 1).',
  minmax: 'Lleva cada columna al rango [0, 1].',
  robust: 'Usa mediana y rango intercuartil: resiste valores atípicos.',
  none: 'Deja los valores como vienen.',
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
            <label>Objetivo
              <select value={r.target ?? ''} onChange={(e) => set('target', e.target.value || null)}>
                <option value="">(sin objetivo: no supervisado)</option>
                {cols.map((c) => <option key={c}>{c}</option>)}
              </select>
            </label>
          )}
          <label>Validación: {Math.round(r.val * 100)}%
            <input type="range" min={0} max={0.4} step={0.05} value={r.val} onChange={(e) => set('val', Number(e.target.value))} /></label>
          <label>Prueba: {Math.round(r.test * 100)}%
            <input type="range" min={0} max={0.5} step={0.05} value={r.test} onChange={(e) => set('test', Number(e.target.value))} /></label>
          {tabular && <>
            <label>Faltantes
              <select value={r.missing} onChange={(e) => set('missing', e.target.value)}>
                <option value="median">rellenar con mediana</option><option value="mean">rellenar con media</option>
                <option value="most_frequent">valor más frecuente</option><option value="zero">rellenar con 0</option>
                <option value="drop">eliminar filas</option>
              </select></label>
            <label>Escalado
              <select value={r.scaling} onChange={(e) => set('scaling', e.target.value)} title={HELP[r.scaling]}>
                <option value="standard">estandarizar (z-score)</option><option value="minmax">min-max [0,1]</option>
                <option value="robust">robusto (mediana/IQR)</option><option value="none">ninguno</option>
              </select></label>
            <label>Categóricas
              <select value={r.encoding} onChange={(e) => set('encoding', e.target.value)}>
                <option value="onehot">one-hot</option><option value="ordinal">ordinal</option>
              </select></label>
          </>}
          <label className="check"><input type="checkbox" checked={r.stratify} onChange={(e) => set('stratify', e.target.checked)} /> estratificar por clase</label>
          {ds.meta.predefined_split && (
            <label className="check"><input type="checkbox" checked={r.use_predefined_split} onChange={(e) => set('use_predefined_split', e.target.checked)} /> usar el split oficial entrenamiento/prueba</label>
          )}
          <label>Semilla<input type="number" min={0} value={r.seed} onChange={(e) => set('seed', Number(e.target.value))} /></label>
        </div>
        <div className="split-bar">
          <span style={{ width: `${train}%` }} className="s-train">entrenamiento {train}%</span>
          {r.val > 0 && <span style={{ width: `${r.val * 100}%` }} className="s-val">val {Math.round(r.val * 100)}%</span>}
          {r.test > 0 && <span style={{ width: `${r.test * 100}%` }} className="s-test">prueba {Math.round(r.test * 100)}%</span>}
        </div>
        {tabular && <small className="muted">{HELP[r.scaling]}</small>}
        {error && <p className="error">{error}</p>}
        <button className="self-start" onClick={run} disabled={busy}>{busy ? 'Preparando…' : 'Aplicar receta'}</button>
      </div>

      {res && (
        <div className="card inner">
          <p className="ok-text small">
            ✓ El escalado y la imputación se ajustaron solo con el set de <b>entrenamiento</b> y luego se aplicaron a
            validación y prueba. Así el modelo nunca “ve” estadísticas de los datos con los que se evalúa (sin data leakage).
          </p>
          <div className="splits">
            {(['train', 'val', 'test'] as const).filter((k) => res.splits[k]).map((k) => [k, res.splits[k]] as [string, any]).map(([k, v]) => (
              <div key={k} className="split-card">
                <strong>{k === 'train' ? 'Entrenamiento' : k === 'val' ? 'Validación' : 'Prueba'}</strong>
                <span>{v.rows.toLocaleString()} filas</span>
                {v.class_counts && <ClassBar counts={v.class_counts} names={res.classes ?? []} />}
                {v.target_mean !== undefined && <small className="muted">objetivo: media {fmt(v.target_mean)} · σ {fmt(v.target_std)}</small>}
              </div>
            ))}
          </div>
          {tabular && (
            <>
              <p className="small muted">
                Tarea: <b>{res.task === 'classification' ? 'clasificación' : res.task === 'regression' ? 'regresión' : 'sin objetivo'}</b>
                {' · '}{res.numeric.length} numéricas, {res.categorical.length} categóricas ({res.encoding})
                {' → '}<b>{res.features_out}</b> características de entrada
                {res.rows_dropped > 0 && ` · ${res.rows_dropped} filas descartadas`}
              </p>
              {res.preview.rows.length > 0 && (
                <div className="preview">
                  <small className="muted">Primeras filas de entrenamiento ya transformadas:</small>
                  <table><thead><tr>{res.preview.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
                    <tbody>{res.preview.rows.map((row: number[], i: number) => <tr key={i}>{row.map((v, j) => <td key={j}>{fmt(v)}</td>)}</tr>)}</tbody>
                  </table>
                </div>
              )}
            </>
          )}
          {!tabular && (
            <p className="small muted">
              Normalización calculada con entrenamiento: media de píxel {res.pixel_mean.join(', ')} · σ {res.pixel_std.join(', ')}
              {res.predefined_split ? ' · split oficial' : ''}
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
