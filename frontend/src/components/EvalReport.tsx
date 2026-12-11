import { useEffect, useRef } from 'react'
import { classColor, rgb } from './palette'
import { col, colA, useTheme } from '../theme'

/* eslint-disable @typescript-eslint/no-explicit-any */
type Report = Record<string, any>

const ORDER = ['train', 'val', 'test']
const SPLIT_NAMES: Record<string, string> = { train: 'Training', val: 'Validation', test: 'Test' }
const METRIC_NAMES: Record<string, string> = {
  accuracy: 'Accuracy', balanced_accuracy: 'Balanced accuracy', precision: 'Precision (macro)',
  recall: 'Recall (macro)', f1: 'F1 (macro)', r2: 'R²', mse: 'MSE', rmse: 'RMSE', mae: 'MAE',
}

export function EvalReport({ report }: { report: Report }) {
  return (
    <div className="eval">
      <dl className="facts">
        <div><dt>Model</dt><dd>{report.algo_name}</dd></div>
        <div><dt>Features</dt><dd>{report.features}</dd></div>
        {ORDER.filter((k) => report.rows?.[k]).map((k) => (
          <div key={k}><dt>{SPLIT_NAMES[k]} rows</dt><dd>{report.rows[k]}</dd></div>
        ))}
        <div><dt>Time</dt><dd>{report.seconds} s</dd></div>
      </dl>
      {report.splits && <SplitTable report={report} />}
      <div className="eval-grid">
        {report.confusion && <Confusion matrix={report.confusion} classes={report.classes} split={report.eval_split} />}
        {report.roc?.length > 0 && <Curves title="ROC curve" metric="AUC" items={report.roc.map((r: any) => ({
          cls: r.class, x: r.fpr, y: r.tpr, value: r.auc,
        }))} xLabel="false positive rate" yLabel="true positive rate" diagonal classes={report.classes} />}
        {report.pr?.length > 0 && <Curves title="Precision–recall curve" metric="AP" items={report.pr.map((r: any) => ({
          cls: r.class, x: r.recall, y: r.precision, value: r.ap,
        }))} xLabel="recall" yLabel="precision" classes={report.classes} />}
        {report.residuals && <Residuals r={report.residuals} split={report.eval_split} />}
        {report.residual_hist && <Hist title="Residuals (actual − predicted)" h={report.residual_hist} />}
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
    <table className="metrics wide split-table">
      <thead><tr><th />{splits.map((s) => <th key={s} className={s === report.eval_split ? 'hl' : ''}>{SPLIT_NAMES[s] ?? s}</th>)}</tr></thead>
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
  const label = (c: string) => (c.length > 16 ? `${c.slice(0, 15)}…` : c)
  return (
    <div className="card">
      <h3 className="card-title">Confusion matrix <span className="muted">{SPLIT_NAMES[split] ?? split} set</span></h3>
      <div className="confusion-wrap">
        <table className={`confusion${big ? ' compact' : ''}`}>
          <thead>
            <tr><th colSpan={2} /><th colSpan={names.length} className="axis-title">Predicted</th></tr>
            <tr><th colSpan={2} />{names.map((c) => <th key={c} title={c} className="col-name">{label(c)}</th>)}</tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                {i === 0 && <th rowSpan={names.length} className="axis-title side"><span>Actual</span></th>}
                <th title={names[i]} className="row-name">{label(names[i])}</th>
                {row.map((v, j) => {
                  const t = v / max
                  const ok = i === j
                  return (
                    <td key={j} title={`actual ${names[i]}, predicted ${names[j]}: ${v}`}
                      style={{ background: ok ? colA(3, 0.12 + 0.75 * t) : v ? colA(8, 0.12 + 0.75 * t) : 'transparent' }}>
                      {v || ''}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="card-sub">The diagonal counts correct answers. Any other cell shows which class was mistaken for which.</p>
    </div>
  )
}

const CW = 360, CH = 300, PL = 46, PB = 40, PT = 10, PR = 12

function Curves({ title, items, xLabel, yLabel, diagonal, classes, metric }: {
  title: string; items: { cls: number; x: number[]; y: number[]; value: number }[]
  xLabel: string; yLabel: string; diagonal?: boolean; classes: string[] | null; metric: string
}) {
  const px = (x: number) => PL + x * (CW - PL - PR)
  const py = (y: number) => CH - PB - y * (CH - PB - PT)
  const ticks = [0, 0.5, 1]
  return (
    <div className="card">
      <h3 className="card-title">{title}</h3>
      <svg viewBox={`0 0 ${CW} ${CH}`} className="curve-svg" role="img" aria-label={title}>
        <rect x={PL} y={PT} width={CW - PL - PR} height={CH - PB - PT} fill={col('canvas')} />
        {ticks.map((t) => (
          <g key={t}>
            <line x1={px(t)} x2={px(t)} y1={PT} y2={CH - PB} stroke={col('grid')} />
            <line x1={PL} x2={CW - PR} y1={py(t)} y2={py(t)} stroke={col('grid')} />
            <text x={px(t)} y={CH - PB + 16} textAnchor="middle" className="axis">{t}</text>
            <text x={PL - 8} y={py(t) + 4} textAnchor="end" className="axis">{t}</text>
          </g>
        ))}
        {diagonal && <line x1={px(0)} y1={py(0)} x2={px(1)} y2={py(1)} stroke={col('axis')} strokeDasharray="4 4" />}
        {items.map((it) => (
          <polyline key={it.cls} fill="none" stroke={rgb(classColor(it.cls))} strokeWidth={2}
            points={it.x.map((x, i) => `${px(x)},${py(it.y[i])}`).join(' ')} />
        ))}
        <text x={(PL + CW - PR) / 2} y={CH - 6} textAnchor="middle" className="axis-label">{xLabel}</text>
        <text x={14} y={(PT + CH - PB) / 2} textAnchor="middle" className="axis-label"
          transform={`rotate(-90 14 ${(PT + CH - PB) / 2})`}>{yLabel}</text>
      </svg>
      <table className="curve-key">
        <tbody>
          {items.map((it) => (
            <tr key={it.cls}>
              <td><i style={{ background: rgb(classColor(it.cls)) }} />{classes?.[it.cls] ?? `class ${it.cls}`}</td>
              <td>{metric} {fmt(it.value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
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
      <h3>Actual vs. predicted · {SPLIT_NAMES[split] ?? split}</h3>
      <canvas ref={canvas} width={240} height={240} />
      <p className="muted small">Points on the diagonal are perfect predictions.</p>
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
      <h3>Feature importance · {items[0]?.method}</h3>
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
          <tr><td>Clusters found</td><td>{r.n_clusters}</td></tr>
          {r.noise > 0 && <tr><td>Noise points</td><td>{r.noise}</td></tr>}
          {r.silhouette !== undefined && <tr><td title="From −1 to 1: how tight and well separated the clusters are">Silhouette</td><td>{fmt(r.silhouette)}</td></tr>}
          {r.davies_bouldin !== undefined && <tr><td title="lower is better">Davies–Bouldin</td><td>{fmt(r.davies_bouldin)}</td></tr>}
          {r.inertia !== undefined && <tr><td>Inertia</td><td>{fmt(r.inertia)}</td></tr>}
          {r.iterations !== undefined && <tr><td>Iterations</td><td>{r.iterations}</td></tr>}
          {r.ari !== undefined && <tr><td title="Agreement with the true labels (1 = perfect, 0 = chance)">ARI vs. labels</td><td>{fmt(r.ari)}</td></tr>}
          {r.nmi !== undefined && <tr><td>NMI vs. labels</td><td>{fmt(r.nmi)}</td></tr>}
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
          <h3>Variance explained per component</h3>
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
          <h3>Which features make up PC1 and PC2</h3>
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
          <h3>Components as images</h3>
          <div className="components">
            {r.image_components.map((c: any, i: number) => <Component key={i} c={c} i={i} />)}
          </div>
          <p className="muted small">Light is a positive weight, dark is negative.</p>
        </div>
      )}
      {r.points && <div className="card"><h3>Embedding</h3><p className="muted small">{r.points} points · {r.device ?? 'cpu'}</p></div>}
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

function fmt(v: unknown): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return v === null || v === undefined ? '—' : String(v)
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2)
  return String(+v.toFixed(4))
}
