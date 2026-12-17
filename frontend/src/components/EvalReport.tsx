import { useEffect, useRef, type ReactNode } from 'react'
import { classColor, rgb } from './palette'
import { colA, type Theme } from '../theme'
import { FitPlot, axes, padRange } from '../learn/figure'

/* eslint-disable @typescript-eslint/no-explicit-any */
type Report = Record<string, any>

const ORDER = ['train', 'val', 'test']
const SPLIT_NAMES: Record<string, string> = { train: 'Training', val: 'Validation', test: 'Test' }
const METRIC_NAMES: Record<string, string> = {
  accuracy: 'Accuracy', balanced_accuracy: 'Balanced accuracy', precision: 'Precision (macro)',
  recall: 'Recall (macro)', f1: 'F1 (macro)', r2: 'R²', mse: 'MSE', rmse: 'RMSE', mae: 'MAE',
}
const RATIO = 0.78 // every chart in the report has the same shape, so a row of them lines up

/** The evaluation of a finished run: what was trained, the scores per split, then the charts. One surface, no
 *  boxes inside boxes. */
export function EvalReport({ report }: { report: Report }) {
  const split = SPLIT_NAMES[report.eval_split] ?? report.eval_split
  const figs: ReactNode[] = []
  if (report.confusion) figs.push(<Confusion key="cm" matrix={report.confusion} classes={report.classes} split={split} />)
  if (report.roc?.length > 0) figs.push(<Curves key="roc" title="ROC curve" metric="AUC" diagonal classes={report.classes}
    items={report.roc.map((r: any) => ({ cls: r.class, x: r.fpr, y: r.tpr, value: r.auc }))}
    xLabel="false positive rate" yLabel="true positive rate"
    note="The closer a curve hugs the top-left corner, the better. The dashed line is guessing." />)
  if (report.pr?.length > 0) figs.push(<Curves key="pr" title="Precision and recall" metric="AP" classes={report.classes}
    items={report.pr.map((r: any) => ({ cls: r.class, x: r.recall, y: r.precision, value: r.ap }))}
    xLabel="recall" yLabel="precision"
    note="How precision drops as the model tries to catch more of a class. Top right is best." />)
  if (report.residuals) figs.push(<Scatter key="avp" r={report.residuals} split={split} />)
  if (report.residual_hist) figs.push(<ResidualHist key="res" h={report.residual_hist} />)
  if (report.importance) figs.push(<Importance key="imp" items={report.importance} />)
  if (report.type === 'clustering') figs.push(<ClusterStats key="cl" r={report} />)
  if (report.type === 'embedding') figs.push(<EmbeddingStats key="emb" r={report} />)
  return (
    <div className="eval">
      <dl className="facts">
        {report.algo_name && <div><dt>Model</dt><dd>{report.algo_name}</dd></div>}
        {report.features !== undefined && <div><dt>Features</dt><dd>{report.features}</dd></div>}
        {ORDER.filter((k) => report.rows?.[k]).map((k) => (
          <div key={k}><dt>{SPLIT_NAMES[k]} rows</dt><dd>{report.rows[k]}</dd></div>
        ))}
        {report.seconds !== undefined && <div><dt>Time</dt><dd>{report.seconds} s</dd></div>}
      </dl>
      {report.splits && (
        <section className="eval-section">
          <h4>Scores</h4>
          <p className="eval-note">Trust the {split.toLowerCase()} column most. The model never saw those rows while it trained.</p>
          <SplitTable report={report} />
        </section>
      )}
      {figs.length > 0 && <section className="eval-section"><div className="eval-figs">{figs}</div></section>}
    </div>
  )
}

function Panel({ title, sub, note, children, wide }: { title: string; sub?: string; note?: ReactNode; children: ReactNode; wide?: boolean }) {
  return (
    <figure className={`eval-fig${wide ? ' wide' : ''}`}>
      <h4>{title}{sub && <span className="muted"> {sub}</span>}</h4>
      {children}
      {note && <figcaption className="eval-note">{note}</figcaption>}
    </figure>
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
    <Panel title="Confusion matrix" sub={`${split} set`}
      note="The diagonal counts correct answers. Any other cell shows which class was mistaken for which.">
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
                  return (
                    <td key={j} title={`actual ${names[i]}, predicted ${names[j]}: ${v}`}
                      style={{ background: i === j ? colA(3, 0.12 + 0.75 * t) : v ? colA(8, 0.12 + 0.75 * t) : 'transparent' }}>
                      {v || ''}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  )
}

/** The plotting area inside a w×h canvas, leaving room for tick labels and axis titles. */
const frame = (w: number, h: number) => ({ x0: 58, x1: w - 14, y0: 10, y1: h - 46 })

function Curves({ title, items, xLabel, yLabel, diagonal, classes, metric, note }: {
  title: string; items: { cls: number; x: number[]; y: number[]; value: number }[]
  xLabel: string; yLabel: string; diagonal?: boolean; classes: string[] | null; metric: string; note: string
}) {
  const draw = (ctx: CanvasRenderingContext2D, t: Theme, w: number, h: number) => {
    const box = frame(w, h)
    const { sx, sy } = axes(ctx, t, box, [0, 1], [0, 1], xLabel, yLabel)
    if (diagonal) {
      ctx.setLineDash([5, 5]); ctx.strokeStyle = t.axis; ctx.lineWidth = 1
      ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); ctx.lineTo(sx(1), sy(1)); ctx.stroke(); ctx.setLineDash([])
    }
    ctx.lineWidth = 2; ctx.lineJoin = 'round'
    for (const it of items) {
      ctx.strokeStyle = rgb(classColor(it.cls))
      ctx.beginPath()
      it.x.forEach((x, i) => (i ? ctx.lineTo(sx(x), sy(it.y[i])) : ctx.moveTo(sx(x), sy(it.y[i]))))
      ctx.stroke()
    }
  }
  return (
    <Panel title={title} note={note}>
      <FitPlot ratio={RATIO} draw={draw} deps={[items]} label={title} />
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
    </Panel>
  )
}

function Scatter({ r, split }: { r: { actual: number[]; predicted: number[] }; split: string }) {
  const draw = (ctx: CanvasRenderingContext2D, t: Theme, w: number, h: number) => {
    const all = [...r.actual, ...r.predicted]
    const range = padRange(Math.min(...all), Math.max(...all))
    const box = frame(w, h)
    const { sx, sy } = axes(ctx, t, box, range, range, 'actual', 'predicted')
    ctx.save()
    ctx.beginPath(); ctx.rect(box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0); ctx.clip()
    ctx.setLineDash([5, 5]); ctx.strokeStyle = t.muted; ctx.lineWidth = 1.2
    ctx.beginPath(); ctx.moveTo(sx(range[0]), sy(range[0])); ctx.lineTo(sx(range[1]), sy(range[1])); ctx.stroke()
    ctx.setLineDash([])
    const n = r.actual.length
    const rad = n > 800 ? 2.2 : n > 150 ? 3 : 4.5
    ctx.fillStyle = rgb(t.series[0], n > 800 ? 0.45 : n > 150 ? 0.6 : 0.85)
    for (let i = 0; i < r.actual.length; i++) {
      ctx.beginPath(); ctx.arc(sx(r.actual[i]), sy(r.predicted[i]), rad, 0, Math.PI * 2); ctx.fill()
    }
    ctx.restore()
  }
  return (
    <Panel title="Actual against predicted" sub={`${split} set`}
      note="Each point is one row. On the dashed line the prediction is exact. Above it the model guessed too high, below it too low.">
      <FitPlot ratio={RATIO} draw={draw} deps={[r]} label="Actual values against the model's predictions" />
    </Panel>
  )
}

function ResidualHist({ h }: { h: { counts: number[]; edges: number[] } }) {
  const draw = (ctx: CanvasRenderingContext2D, t: Theme, w: number, hh: number) => {
    const box = frame(w, hh)
    const xr: [number, number] = [h.edges[0], h.edges[h.edges.length - 1]]
    const { sx, sy } = axes(ctx, t, box, xr, [0, Math.max(1, ...h.counts) * 1.08], 'actual − predicted', 'rows')
    ctx.fillStyle = rgb(t.series[0], 0.8)
    h.counts.forEach((c, i) => {
      const a = sx(h.edges[i]) + 1, b = sx(h.edges[i + 1]) - 1
      if (c > 0) ctx.fillRect(a, sy(c), Math.max(1, b - a), sy(0) - sy(c))
    })
    if (xr[0] < 0 && xr[1] > 0) {
      ctx.setLineDash([5, 5]); ctx.strokeStyle = t.text; ctx.lineWidth = 1.2
      ctx.beginPath(); ctx.moveTo(sx(0), box.y0); ctx.lineTo(sx(0), box.y1); ctx.stroke(); ctx.setLineDash([])
    }
  }
  return (
    <Panel title="How far off the predictions are"
      note="Errors grouped by size. A narrow peak centered on the dashed zero line is what you want.">
      <FitPlot ratio={RATIO} draw={draw} deps={[h]} label="Histogram of prediction errors" />
    </Panel>
  )
}

// Older runs stored the coefficient method under its Spanish name.
const IMPORTANCE_METHOD: Record<string, string> = {
  model: 'The model reports these itself.',
  coefficient: 'Each bar is the size of that column\'s coefficient.',
  '|coeficiente|': 'Each bar is the size of that column\'s coefficient.',
  permutation: 'Each bar is how much the score drops when that column is shuffled.',
}

function Importance({ items }: { items: { feature: string; value: number; method: string }[] }) {
  const method = items[0]?.method
  const max = Math.max(1e-12, ...items.map((i) => Math.abs(i.value)))
  return (
    <Panel title="Feature importance" wide={items.length > 12}
      note={<>Longer bars matter more to the predictions. {method && IMPORTANCE_METHOD[method]}</>}>
      <div className="importance">
        {items.map((it) => (
          <div key={it.feature} className="imp-row" title={String(it.value)}>
            <span className="imp-name">{it.feature}</span>
            <span className="imp-bar"><i style={{ width: `${(100 * Math.abs(it.value)) / max}%` }} /></span>
            <span className="imp-val">{fmt(it.value)}</span>
          </div>
        ))}
      </div>
    </Panel>
  )
}

function ClusterStats({ r }: { r: Report }) {
  return (
    <Panel title="Clusters">
      <table className="metrics wide">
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
    </Panel>
  )
}

function EmbeddingStats({ r }: { r: Report }) {
  return (
    <>
      {r.explained && (
        <Panel title="Variance explained per component">
          <div className="hist-bars tall">
            {r.explained.map((v: number, i: number) => <span key={i} style={{ height: `${100 * v / r.explained[0]}%` }} title={`PC${i + 1}: ${(100 * v).toFixed(1)} %`} />)}
          </div>
          <p className="muted small">
            PC1 + PC2 = {(100 * (r.explained[0] + (r.explained[1] ?? 0))).toFixed(1)} % · total {r.explained.length} comp. ={' '}
            {(100 * r.explained.reduce((a: number, b: number) => a + b, 0)).toFixed(1)} %
          </p>
        </Panel>
      )}
      {r.loadings && (
        <Panel title="Which features make up PC1 and PC2"><div className="importance">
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
        </div></Panel>
      )}
      {r.image_components && (
        <Panel title="Components as images">
          <div className="components">
            {r.image_components.map((c: any, i: number) => <Component key={i} c={c} i={i} />)}
          </div>
          <p className="eval-note">Light is a positive weight, dark is negative.</p>
        </Panel>
      )}
      {r.points && <Panel title="Embedding"><p className="eval-note">{r.points} points, computed on {r.device ?? 'cpu'}.</p></Panel>}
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
      <canvas ref={canvas} width={c.shape[1]} height={c.shape[0]} className="pix" role="img" aria-label={`Principal component ${i + 1} drawn as an image`} />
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
