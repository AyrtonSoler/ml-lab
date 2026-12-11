import { useEffect, useRef } from 'react'
import { classColor, rgb } from './palette'
import { col, colA, useTheme } from '../theme'

/* eslint-disable @typescript-eslint/no-explicit-any */
type Report = Record<string, any>

const ORDER = ['train', 'val', 'test']
const SPLIT_NAMES: Record<string, string> = { train: 'Entrenamiento', val: 'Validación', test: 'Prueba' }
const METRIC_NAMES: Record<string, string> = {
  accuracy: 'Exactitud', balanced_accuracy: 'Exactitud balanceada', precision: 'Precisión (macro)',
  recall: 'Sensibilidad (macro)', f1: 'F1 (macro)', r2: 'R²', mse: 'ECM', rmse: 'RECM', mae: 'EAM',
}

export function EvalReport({ report }: { report: Report }) {
  return (
    <div className="eval">
      <p className="muted small">
        {report.algo_name} · {report.features} características · filas{' '}
        {ORDER.filter((k) => report.rows?.[k]).map((k) => `${SPLIT_NAMES[k]}: ${report.rows[k]}`).join(', ')} · {report.seconds} s
      </p>
      {report.splits && <SplitTable report={report} />}
      <div className="eval-grid">
        {report.confusion && <Confusion matrix={report.confusion} classes={report.classes} split={report.eval_split} />}
        {report.roc?.length > 0 && <Curves title="Curva ROC" items={report.roc.map((r: any) => ({
          cls: r.class, x: r.fpr, y: r.tpr, label: `AUC ${r.auc}`,
        }))} xLabel="falsos positivos" yLabel="verdaderos positivos" diagonal classes={report.classes} />}
        {report.pr?.length > 0 && <Curves title="Precisión–sensibilidad" items={report.pr.map((r: any) => ({
          cls: r.class, x: r.recall, y: r.precision, label: `AP ${r.ap}`,
        }))} xLabel="sensibilidad" yLabel="precisión" classes={report.classes} />}
        {report.residuals && <Residuals r={report.residuals} split={report.eval_split} />}
        {report.residual_hist && <Hist title="Distribución de residuales (real − predicho)" h={report.residual_hist} />}
        {report.importance && <Importance items={report.importance} />}
        {report.type === 'clustering' && <ClusterStats r={report} />}
        {report.type === 'embedding' && <EmbeddingStats r={report} />}
      </div>
    </div>
  )
}

function SplitTable({ report }: { report: Report }) {
  const splits = ORDER.filter((s) => s in report.splits)
  const metrics = Object.keys(report.splits[splits[0]] ?? {})
  return (
    <table className="metrics">
      <thead><tr><th />{splits.map((s) => <th key={s}>{SPLIT_NAMES[s] ?? s}</th>)}</tr></thead>
      <tbody>
        {metrics.map((m) => (
          <tr key={m}>
            <td>{METRIC_NAMES[m] ?? m}</td>
            {splits.map((s) => <td key={s} className={s === report.eval_split ? 'hl' : ''}>{fmt(report.splits[s][m])}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Confusion({ matrix, classes, split }: { matrix: number[][]; classes: string[] | null; split: string }) {
  const max = Math.max(1, ...matrix.flat())
  const names = classes ?? matrix.map((_, i) => String(i))
  const big = names.length > 12
  return (
    <div className="card">
      <h3>Matriz de confusión · {SPLIT_NAMES[split] ?? split}</h3>
      <div className="confusion-wrap">
        <table className={`confusion${big ? ' compact' : ''}`}>
          <thead>
            <tr><th className="corner">real ↓ / pred →</th>{names.map((c) => <th key={c} title={c}>{abbr(c)}</th>)}</tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <th title={names[i]}>{abbr(names[i])}</th>
                {row.map((v, j) => {
                  const t = v / max
                  const ok = i === j
                  return (
                    <td key={j} style={{ background: ok ? colA(3, 0.12 + 0.75 * t) : v ? colA(8, 0.12 + 0.75 * t) : 'transparent' }}>
                      {v || ''}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">Diagonal = aciertos. Fuera de la diagonal: qué clase confunde con cuál.</p>
    </div>
  )
}

const CW = 260, CH = 220, PAD = 34

function Curves({ title, items, xLabel, yLabel, diagonal, classes }: {
  title: string; items: { cls: number; x: number[]; y: number[]; label: string }[]
  xLabel: string; yLabel: string; diagonal?: boolean; classes: string[] | null
}) {
  const px = (x: number) => PAD + x * (CW - PAD - 8)
  const py = (y: number) => CH - PAD - y * (CH - PAD - 8)
  return (
    <div className="card">
      <h3>{title}</h3>
      <svg width={CW} height={CH}>
        <rect x={PAD} y={8} width={CW - PAD - 8} height={CH - PAD - 8} fill={col('canvas')} stroke={col('grid')} />
        {diagonal && <line x1={px(0)} y1={py(0)} x2={px(1)} y2={py(1)} stroke={col('axis')} strokeDasharray="4 4" />}
        {items.map((it) => (
          <polyline key={it.cls} fill="none" stroke={rgb(classColor(it.cls))} strokeWidth={1.8}
            points={it.x.map((x, i) => `${px(x)},${py(it.y[i])}`).join(' ')} />
        ))}
        <text x={CW / 2 + PAD / 2} y={CH - 6} textAnchor="middle" className="axis">{xLabel}</text>
        <text x={10} y={CH / 2 - PAD / 2} textAnchor="middle" className="axis" transform={`rotate(-90 10 ${CH / 2 - PAD / 2})`}>{yLabel}</text>
        <text x={PAD - 4} y={py(0) + 4} textAnchor="end" className="axis">0</text>
        <text x={PAD - 4} y={py(1) + 4} textAnchor="end" className="axis">1</text>
      </svg>
      <div className="legend">
        {items.map((it) => (
          <span key={it.cls}><i style={{ background: rgb(classColor(it.cls)) }} />
            {items.length > 1 ? `${classes?.[it.cls] ?? it.cls}: ` : ''}{it.label}</span>
        ))}
      </div>
    </div>
  )
}

function Residuals({ r, split }: { r: { actual: number[]; predicted: number[] }; split: string }) {
  const T = useTheme()
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = canvas.current!.getContext('2d')!
    const S = 240
    ctx.fillStyle = col('canvas')
    ctx.fillRect(0, 0, S, S)
    const all = [...r.actual, ...r.predicted]
    const lo = Math.min(...all), hi = Math.max(...all)
    const p = (v: number) => 8 + ((v - lo) / (hi - lo || 1)) * (S - 16)
    ctx.strokeStyle = col('axis')
    ctx.setLineDash([4, 4])
    ctx.beginPath(); ctx.moveTo(p(lo), S - p(lo)); ctx.lineTo(p(hi), S - p(hi)); ctx.stroke()
    ctx.setLineDash([])
    ctx.fillStyle = colA(1, 0.7)
    for (let i = 0; i < r.actual.length; i++) {
      ctx.beginPath(); ctx.arc(p(r.actual[i]), S - p(r.predicted[i]), 2.2, 0, Math.PI * 2); ctx.fill()
    }
  }, [T, r])
  return (
    <div className="card">
      <h3>Real vs. predicho · {SPLIT_NAMES[split] ?? split}</h3>
      <canvas ref={canvas} width={240} height={240} />
      <p className="muted small">Sobre la diagonal = predicción perfecta.</p>
    </div>
  )
}

function Hist({ title, h }: { title: string; h: { counts: number[]; edges: number[] } }) {
  const max = Math.max(1, ...h.counts)
  return (
    <div className="card">
      <h3>{title}</h3>
      <div className="hist-bars tall">
        {h.counts.map((c, i) => <span key={i} style={{ height: `${(100 * c) / max}%` }} title={`${fmt(h.edges[i])} … ${fmt(h.edges[i + 1])}: ${c}`} />)}
      </div>
      <div className="muted small spread"><span>{fmt(h.edges[0])}</span><span>{fmt(h.edges[h.edges.length - 1])}</span></div>
    </div>
  )
}

function Importance({ items }: { items: { feature: string; value: number; method: string }[] }) {
  const max = Math.max(1e-12, ...items.map((i) => Math.abs(i.value)))
  return (
    <div className="card importance">
      <h3>Importancia de variables · {items[0]?.method}</h3>
      {items.map((it) => (
        <div key={it.feature} className="imp-row" title={String(it.value)}>
          <span className="imp-name">{it.feature}</span>
          <span className="imp-bar"><i style={{ width: `${(100 * Math.abs(it.value)) / max}%` }} /></span>
          <span className="imp-val">{fmt(it.value)}</span>
        </div>
      ))}
    </div>
  )
}

function ClusterStats({ r }: { r: Report }) {
  return (
    <div className="card">
      <h3>Clusters</h3>
      <table className="metrics">
        <tbody>
          <tr><td>Clusters encontrados</td><td>{r.n_clusters}</td></tr>
          {r.noise > 0 && <tr><td>Puntos de ruido</td><td>{r.noise}</td></tr>}
          {r.silhouette !== undefined && <tr><td title="−1 a 1: qué tan separados y compactos">Silhouette</td><td>{fmt(r.silhouette)}</td></tr>}
          {r.davies_bouldin !== undefined && <tr><td title="menor es mejor">Davies–Bouldin</td><td>{fmt(r.davies_bouldin)}</td></tr>}
          {r.inertia !== undefined && <tr><td>Inercia</td><td>{fmt(r.inertia)}</td></tr>}
          {r.iterations !== undefined && <tr><td>Iteraciones</td><td>{r.iterations}</td></tr>}
          {r.ari !== undefined && <tr><td title="Acuerdo con las etiquetas reales (1 = perfecto, 0 = azar)">ARI vs. etiquetas</td><td>{fmt(r.ari)}</td></tr>}
          {r.nmi !== undefined && <tr><td>NMI vs. etiquetas</td><td>{fmt(r.nmi)}</td></tr>}
        </tbody>
      </table>
      <div className="legend">
        {Object.entries(r.sizes ?? {}).map(([c, n]) => (
          <span key={c}><i style={{ background: rgb(classColor(Number(c))) }} />{c}: {String(n)}</span>
        ))}
      </div>
    </div>
  )
}

function EmbeddingStats({ r }: { r: Report }) {
  return (
    <>
      {r.explained && (
        <div className="card">
          <h3>Varianza explicada por componente</h3>
          <div className="hist-bars tall">
            {r.explained.map((v: number, i: number) => <span key={i} style={{ height: `${100 * v / r.explained[0]}%` }} title={`PC${i + 1}: ${(100 * v).toFixed(1)} %`} />)}
          </div>
          <p className="muted small">
            PC1 + PC2 = {(100 * (r.explained[0] + (r.explained[1] ?? 0))).toFixed(1)} % · total {r.explained.length} comp. ={' '}
            {(100 * r.explained.reduce((a: number, b: number) => a + b, 0)).toFixed(1)} %
          </p>
        </div>
      )}
      {r.loadings && (
        <div className="card importance">
          <h3>Qué variables forman PC1 y PC2</h3>
          {r.loadings.map((l: any[], c: number) => (
            <div key={c}>
              <p className="muted small">PC{c + 1}</p>
              {l.map((it) => (
                <div key={it.feature} className="imp-row">
                  <span className="imp-name">{it.feature}</span>
                  <span className="imp-bar"><i className={it.weight < 0 ? 'neg' : ''} style={{ width: `${100 * Math.abs(it.weight) / Math.abs(l[0].weight)}%` }} /></span>
                  <span className="imp-val">{fmt(it.weight)}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      )}
      {r.image_components && (
        <div className="card">
          <h3>Componentes como imágenes</h3>
          <div className="components">
            {r.image_components.map((c: any, i: number) => <Component key={i} c={c} i={i} />)}
          </div>
          <p className="muted small">Claro = peso positivo, oscuro = negativo.</p>
        </div>
      )}
      {r.points && <div className="card"><h3>Embedding</h3><p className="muted small">{r.points} puntos · {r.device ?? 'cpu'}</p></div>}
    </>
  )
}

function Component({ c, i }: { c: { shape: number[]; pixels: number[] }; i: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const [h, w, ch] = c.shape
    const g = canvas.current!.getContext('2d')!
    const img = g.createImageData(w, h)
    for (let p = 0; p < h * w; p++) {
      for (let k = 0; k < 3; k++) img.data[p * 4 + k] = c.pixels[p * ch + (ch === 3 ? k : 0)]
      img.data[p * 4 + 3] = 255
    }
    g.putImageData(img, 0, 0)
  }, [c])
  return (
    <figure>
      <canvas ref={canvas} width={c.shape[1]} height={c.shape[0]} className="pix" />
      <figcaption className="muted small">PC{i + 1}</figcaption>
    </figure>
  )
}

const abbr = (s: string) => (s.length > 8 ? `${s.slice(0, 7)}…` : s)

function fmt(v: unknown): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return v === null || v === undefined ? '—' : String(v)
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2)
  return String(+v.toFixed(4))
}
