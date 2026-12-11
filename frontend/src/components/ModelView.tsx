import { useState } from 'react'
import { classColor, negColor, posColor, rgb } from './palette'
import { TreeView, type TreeMsg } from './TreeView'
import { FitPlot, padRange, scale, xAxis } from '../learn/figure'
import type { Theme } from '../theme'

/** What the server sends on the "model" channel when a classic run ends (see backend classic/describe.py). */
export type ModelMsg =
  | { kind: 'linear'; target: string | null; terms: Term[]; bias: number; more: number; original?: { terms: Term[]; bias: number } }
  | { kind: 'logistic'; classes: string[]; features: string[]; weights: number[][]; bias: number[]; more: number }
  | { kind: 'trees'; trees: TreeMsg[]; labels: string[]; total: number; combine: 'vote' | 'average' | 'sum' }
  | { kind: 'naive_bayes'; classes: string[]; prior: number[]; features: { name: string; mean: number[]; std: number[] }[]; more: number }
  | { kind: 'kmeans'; features: string[]; sizes: number[] | null; scaled: number[][]; original: number[][]; more: number }
  | { kind: 'svm'; kernel: string | null; classes: string[] | null; per_class: number[] | null; total: number; trained_on: number | null }
interface Term { name: string; weight: number }

export function ModelView({ m, classes }: { m: ModelMsg; classes: string[] | null }) {
  switch (m.kind) {
    case 'linear': return <LinearModel m={m} />
    case 'logistic': return <LogisticModel m={m} />
    case 'trees': return <TreesModel m={m} classes={classes} />
    case 'naive_bayes': return <BayesModel m={m} />
    case 'kmeans': return <KmeansModel m={m} />
    case 'svm': return <SvmModel m={m} />
  }
}

const num = (v: number) => {
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2)
  return String(+v.toPrecision(3))
}
const more = (n: number, what: string) => (n > 0 ? ` ${n} more ${what} are left out.` : '')

/* ------------------------------------------------------------------------------------------------ linear */

function Equation({ target, terms, bias }: { target: string | null; terms: Term[]; bias: number }) {
  return (
    <p className="equation">
      <span className="eq-target">{target ?? 'prediction'}</span> =
      {terms.map((t, i) => (
        <span key={t.name} className="eq-term">
          {' '}{i === 0 ? (t.weight < 0 ? '−' : '') : t.weight < 0 ? '− ' : '+ '}{num(Math.abs(t.weight))} × <i>{t.name}</i>
        </span>
      ))}
      <span className="eq-term"> {bias < 0 ? '−' : '+'} {num(Math.abs(bias))}</span>
    </p>
  )
}

function LinearModel({ m }: { m: Extract<ModelMsg, { kind: 'linear' }> }) {
  const max = Math.max(1e-12, ...m.terms.map((t) => Math.abs(t.weight)))
  return (
    <>
      <section className="model-part">
        <h4>The fitted {m.original ? 'line' : 'formula'}</h4>
        {m.original
          ? <><Equation target={m.target} terms={m.original.terms} bias={m.original.bias} />
            <p className="eval-note">In the columns' own units: raise one input by 1 and the prediction moves by its
              number, with the others held still.</p></>
          : <><Equation target={m.target} terms={m.terms.slice(0, 6)} bias={m.bias} />
            <p className="eval-note">The terms are the scaled inputs{m.terms.length > 6 ? ', and only the six largest are written out' : ''}.</p></>}
      </section>
      <section className="model-part">
        <h4>How much each input matters</h4>
        <div className="weight-bars">
          {m.terms.map((t) => (
            <div key={t.name} className="wb-row">
              <span className="wb-name" title={t.name}>{t.name}</span>
              <span className="wb-track">
                <i style={{ width: `${(50 * Math.abs(t.weight)) / max}%`, background: rgb(t.weight < 0 ? negColor() : posColor()),
                  [t.weight < 0 ? 'right' : 'left']: '50%' }} />
              </span>
              <span className="wb-val">{num(t.weight)}</span>
            </div>
          ))}
        </div>
        <p className="eval-note">Weights on the scaled inputs, so columns with different units compare fairly. Bars to the
          right push the prediction up, bars to the left push it down.{more(m.more, 'terms')}</p>
      </section>
    </>
  )
}

/** Background for a signed value: the positive or negative color, stronger the larger it is. */
const signed = (v: number, max: number) => rgb(v < 0 ? negColor() : posColor(), 0.12 + 0.68 * Math.min(1, Math.abs(v) / max))

function LogisticModel({ m }: { m: Extract<ModelMsg, { kind: 'logistic' }> }) {
  const max = Math.max(1e-12, ...m.weights.flat().map(Math.abs))
  return (
    <section className="model-part">
      <h4>Weight of each column for each class</h4>
      <div className="table-scroll">
        <table className="heat">
          <thead><tr><th />{m.classes.map((c, k) => <th key={c}><i className="swatch" style={{ background: rgb(classColor(k)) }} />{c}</th>)}</tr></thead>
          <tbody>
            {m.features.map((f, i) => (
              <tr key={f}>
                <th className="row-name" title={f}>{f}</th>
                {m.classes.map((c, k) => {
                  const w = m.weights[k][i]
                  return <td key={c} style={{ background: signed(w, max) }} title={`${f}, ${c}: ${w}`}>{num(w)}</td>
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="eval-note">Each class gets its own score, and the highest score wins. A positive weight raises that
        class's score as the column grows, a negative one lowers it. Measured on the scaled inputs.{more(m.more, 'columns')}</p>
    </section>
  )
}

/* ------------------------------------------------------------------------------------------------ trees */

function TreesModel({ m, classes }: { m: Extract<ModelMsg, { kind: 'trees' }>; classes: string[] | null }) {
  const [i, setI] = useState(0)
  const tree = m.trees[Math.min(i, m.trees.length - 1)]
  const note = m.combine === 'sum'
    ? `Boosting builds ${m.total} small trees, one after another. Each tree corrects what the earlier ones got wrong: a row
       follows the questions down to a leaf, and that leaf's number is added to its score.`
    : `A random forest grows ${m.total} trees like these, each on a random sample of the rows. To predict, ${m.combine === 'vote'
      ? 'every tree votes and the most common answer wins' : 'the forest averages what all the trees say'}.`
  return (
    <section className="model-part">
      <div className="model-head">
        <h4>{m.combine === 'sum' ? `The first ${m.trees.length} trees, out of ${m.total} rounds` : `The first ${m.trees.length} of ${m.total} trees`}</h4>
        {m.trees.length > 1 && (
          <div className="seg" role="group" aria-label="Tree to show">
            {m.labels.map((l, k) => <button key={l} className={k === i ? 'on' : ''} onClick={() => setI(k)}>{l}</button>)}
          </div>
        )}
      </div>
      <p className="eval-note">{note}</p>
      {tree && <TreeView tree={tree} classes={m.combine === 'sum' ? null : classes} />}
    </section>
  )
}

/* ------------------------------------------------------------------------------------------------ naive bayes */

function BayesModel({ m }: { m: Extract<ModelMsg, { kind: 'naive_bayes' }> }) {
  return (
    <section className="model-part">
      <h4>The bell curve it learned for each class</h4>
      <ul className="key-list inline">
        {m.classes.map((c, k) => <li key={c}><i className="swatch" style={{ background: rgb(classColor(k)) }} />{c}
          <span className="muted"> {Math.round(100 * m.prior[k])}% of rows</span></li>)}
      </ul>
      <div className="bell-grid">
        {m.features.map((f) => <Bells key={f.name} f={f} />)}
      </div>
      <p className="eval-note">For every column, Naive Bayes stores where each class's values sit and how spread out they
        are. To classify a row it checks how likely each of its values is under each class's curve and multiplies those
        together. Columns where the curves sit apart are the ones that tell the classes apart; they come
        first.{more(m.more, 'columns')}</p>
    </section>
  )
}

function Bells({ f }: { f: { name: string; mean: number[]; std: number[] } }) {
  const draw = (ctx: CanvasRenderingContext2D, t: Theme, w: number, h: number) => {
    const lo = Math.min(...f.mean.map((mu, k) => mu - 3 * f.std[k])), hi = Math.max(...f.mean.map((mu, k) => mu + 3 * f.std[k]))
    const xr = padRange(lo, hi, 0)
    const pdf = (x: number, mu: number, s: number) => Math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * Math.sqrt(2 * Math.PI))
    const peak = Math.max(...f.std.map((s) => 1 / (Math.max(s, 1e-9) * Math.sqrt(2 * Math.PI))))
    const box = { x0: 12, x1: w - 12, y0: 8, y1: h - 36 }
    const sx = xAxis(ctx, t, box, xr, f.name)
    const sy = scale(0, peak * 1.05, box.y1, box.y0)
    f.mean.forEach((mu, k) => {
      const s = Math.max(f.std[k], 1e-9)
      ctx.beginPath()
      for (let i = 0; i <= 120; i++) {
        const x = xr[0] + ((xr[1] - xr[0]) * i) / 120
        const y = sy(Math.min(pdf(x, mu, s), peak * 1.05))
        if (i) ctx.lineTo(sx(x), y); else ctx.moveTo(sx(x), y)
      }
      ctx.strokeStyle = rgb(classColor(k)); ctx.lineWidth = 2; ctx.stroke()
      ctx.lineTo(sx(xr[1]), sy(0)); ctx.lineTo(sx(xr[0]), sy(0)); ctx.closePath()
      ctx.fillStyle = rgb(classColor(k), 0.14); ctx.fill()
    })
  }
  return <FitPlot ratio={0.55} draw={draw} deps={[f]} label={`Bell curves for ${f.name}`} />
}

/* ------------------------------------------------------------------------------------------------ k-means */

function KmeansModel({ m }: { m: Extract<ModelMsg, { kind: 'kmeans' }> }) {
  // Per column: which centroid is highest. Color grows from the lowest to the highest centroid in that column.
  const lo = m.features.map((_, j) => Math.min(...m.original.map((r) => r[j])))
  const hi = m.features.map((_, j) => Math.max(...m.original.map((r) => r[j])))
  return (
    <section className="model-part">
      <h4>The centroids</h4>
      <div className="table-scroll">
        <table className="heat">
          <thead><tr><th />{m.sizes && <th>rows</th>}{m.features.map((f) => <th key={f} title={f}>{f}</th>)}</tr></thead>
          <tbody>
            {m.original.map((row, c) => (
              <tr key={c}>
                <th className="row-name"><i className="swatch" style={{ background: rgb(classColor(c)) }} />Cluster {c + 1}</th>
                {m.sizes && <td className="plain">{m.sizes[c]}</td>}
                {row.map((v, j) => (
                  <td key={j} style={{ background: rgb(posColor(), 0.08 + 0.6 * ((v - lo[j]) / (hi[j] - lo[j] || 1))) }}>{num(v)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="eval-note">Each row is a centroid: the average of the rows in that cluster, in the columns' own units.
        A new row joins the cluster whose centroid is closest. Stronger color marks the higher values in each
        column.{more(m.more, 'columns')}</p>
    </section>
  )
}

/* ------------------------------------------------------------------------------------------------ SVM */

function SvmModel({ m }: { m: Extract<ModelMsg, { kind: 'svm' }> }) {
  const max = Math.max(1, ...(m.per_class ?? [1]))
  return (
    <section className="model-part">
      <h4>{m.total} support vectors{m.trained_on ? ` out of ${m.trained_on} training rows` : ''}</h4>
      {m.per_class && m.classes && (
        <div className="weight-bars">
          {m.per_class.map((n, k) => (
            <div key={k} className="wb-row">
              <span className="wb-name">{m.classes![k]}</span>
              <span className="wb-track"><i style={{ width: `${(100 * n) / max}%`, left: 0, background: rgb(classColor(k)) }} /></span>
              <span className="wb-val">{n}</span>
            </div>
          ))}
        </div>
      )}
      <p className="eval-note">Only these rows decide where the boundary goes; the rest could be removed and the model would
        stay the same. They are the rows closest to the boundary, or on the wrong side of it. Fewer of them usually means
        the classes are easy to separate. They are ringed on the plane below.
        {m.kernel && m.kernel !== 'linear' ? ` The ${m.kernel} kernel lets the boundary curve.` : ''}</p>
    </section>
  )
}
