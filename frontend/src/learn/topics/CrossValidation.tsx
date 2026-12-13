import { useEffect, useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, mulberry32, xAxis } from '../figure'
import { tr, useLearnLang } from '../lang'
import { accuracy, makeData, type P } from '../plane'

export function CrossValidation() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A score measured on one validation set depends on which rows happened to land in it. With small datasets that
        luck can be large. Cross-validation measures the score several times on different rows and averages.
      </p>

      <h2>k-fold cross-validation</h2>
      <p>
        Shuffle the rows and cut them into <i>k</i> equal parts, called folds. Train the model <i>k</i> times, each time
        holding out a different fold for validation and training on the rest. Every row is used for validation exactly
        once. The average of the <i>k</i> scores is the estimate, and their spread says how much it can be trusted.
        Five or ten folds are the usual choice.
      </p>

      <CvFigure />

      <p>
        Press <b>Shuffle 20 times</b> and compare the two rows of dots. Each dot in the top row is the score from a single
        split, and each dot below is the average over the folds, for the same shuffle. The single-split scores scatter
        widely around the vertical line, which is the model's real accuracy measured on 2,000 new points. The averages
        stay much closer to it. With 60 rows, one validation set of 12 can be lucky or unlucky by several points.
      </p>

      <h2>The price, and the variants</h2>
      <p>
        Cross-validation trains <i>k</i> models instead of one, so it costs <i>k</i> times as much. That is cheap for
        small tables and classic models, and usually too expensive for large neural networks, where a single big
        validation set is already a stable estimate.
      </p>
      <ul>
        <li><b>Stratified folds</b> keep the share of each class the same in every fold, which matters when a class is
          rare.</li>
        <li><b>Time series</b> must not be shuffled, or the model trains on the future. Each fold validates on a period
          that comes after all of its training data.</li>
        <li><b>Groups</b>, such as several rows from the same patient, must stay in the same fold. Otherwise the model is
          validated on people it has already seen.</li>
      </ul>
      <p>
        Cross-validation is for comparing settings and models. Once the choice is made, the final model is trained on
        all the training data, and the test set is still used just once at the end to report the result.
      </p>

      <h2>In the lab</h2>
      <p>
        The lab uses one fixed split into training, validation and test sets, the faster choice that works well for
        larger datasets and for networks. To see how much a score depends on the split, change the seed under Prepare
        in <a href="#/data">Data</a> and train again. If the score moves a lot, the validation set is too small to tell
        close models apart.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una calificación medida en un solo conjunto de validación depende de qué filas cayeron en él por casualidad. Con
        conjuntos chicos esa suerte puede pesar mucho. La validación cruzada mide la calificación varias veces con filas
        distintas y promedia.
      </p>

      <h2>Validación cruzada con k partes</h2>
      <p>
        Revuelve las filas y córtalas en <i>k</i> partes iguales, llamadas folds. Entrena el modelo <i>k</i> veces, cada
        vez apartando un fold distinto para validación y entrenando con el resto. Cada fila se usa para validar
        exactamente una vez. El promedio de las <i>k</i> calificaciones es la estimación, y su dispersión dice qué tanto
        se puede confiar en ella. Lo usual es usar cinco o diez folds.
      </p>

      <CvFigure />

      <p>
        Presiona <b>Revolver 20 veces</b> y compara las dos filas de puntos. Cada punto de la fila de arriba es la
        calificación de una sola división, y cada punto de abajo es el promedio de los folds, para el mismo revuelto. Las
        calificaciones de una sola división se dispersan mucho alrededor de la línea vertical, que es la exactitud real
        del modelo medida en 2,000 puntos nuevos. Los promedios se quedan mucho más cerca de ella. Con 60 filas, un
        conjunto de validación de 12 puede tener buena o mala suerte por varios puntos.
      </p>

      <h2>El costo, y las variantes</h2>
      <p>
        La validación cruzada entrena <i>k</i> modelos en vez de uno, así que cuesta <i>k</i> veces más. Es barato con
        tablas chicas y modelos clásicos, y normalmente demasiado caro con redes neuronales grandes, donde un solo
        conjunto de validación grande ya da una estimación estable.
      </p>
      <ul>
        <li><b>Folds estratificados</b> mantienen igual la proporción de cada clase en todos los folds, lo que importa
          cuando una clase es rara.</li>
        <li><b>Las series de tiempo</b> no se deben revolver, o el modelo entrena con el futuro. Cada fold valida con un
          periodo que viene después de todos sus datos de entrenamiento.</li>
        <li><b>Los grupos</b>, como varias filas del mismo paciente, deben quedar en el mismo fold. Si no, el modelo se
          valida con personas que ya vio.</li>
      </ul>
      <p>
        La validación cruzada sirve para comparar ajustes y modelos. Una vez tomada la decisión, el modelo final se
        entrena con todos los datos de entrenamiento, y el conjunto de prueba se sigue usando una sola vez al final para
        reportar el resultado.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        El laboratorio usa una sola división fija en entrenamiento, validación y prueba, la opción más rápida, que
        funciona bien con conjuntos grandes y con redes. Para ver cuánto depende una calificación de la división, cambia
        la semilla (Seed) en Prepare, dentro de <a href="#/data">Data</a>, y vuelve a entrenar. Si la calificación se
        mueve mucho, el conjunto de validación es demasiado chico para distinguir modelos parecidos.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const DATA = makeData('moons', 60, 5, 2.4)
const BIGSET = makeData('moons', 2000, 505, 2.4)
const K_NN = 7

function knn(train: P[]) {
  return (x: number, y: number) => {
    const d = train.map((p) => [(p.x - x) ** 2 + (p.y - y) ** 2, p.c]).sort((a, b) => a[0] - b[0])
    let v = 0
    for (let j = 0; j < K_NN; j++) v += d[j][1]
    return [1 - v / K_NN, v / K_NN]
  }
}
const TRUE_ACC = accuracy(knn(DATA), BIGSET)

function evaluate(k: number, seed: number) {
  const r = mulberry32(seed * 131 + 7)
  const perm = DATA.map((_, i) => i)
  for (let i = perm.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]] }
  const foldOf = Array(DATA.length).fill(0)
  perm.forEach((row, pos) => { foldOf[row] = Math.floor((pos * k) / perm.length) })
  const folds = Array.from({ length: k }, (_, f) => {
    const tr = DATA.filter((_, i) => foldOf[i] !== f), va = DATA.filter((_, i) => foldOf[i] === f)
    return accuracy(knn(tr), va)
  })
  // one plain split with a fifth held out, from the same shuffle
  const cut = Math.round(perm.length * 0.8)
  const one = accuracy(knn(perm.slice(0, cut).map((i) => DATA[i])), perm.slice(cut).map((i) => DATA[i]))
  return { foldOf, perm, folds, mean: folds.reduce((a, b) => a + b, 0) / k, one }
}
const sd = (v: number[]) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / v.length) }

const STRIP = { x0: 150, x1: 620, y0: 6, y1: 96 }

function CvFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [k, setK] = useState(5)
  const [seed, setSeed] = useState(1)
  const [hist, setHist] = useState<{ one: number[]; cv: number[] }>({ one: [], cv: [] })
  const ev = useMemo(() => evaluate(k, seed), [k, seed])
  useEffect(() => { setHist({ one: [], cv: [] }) }, [k])
  useEffect(() => { setHist((h) => ({ one: [...h.one, ev.one], cv: [...h.cv, ev.mean] })) }, [ev])

  const shuffleMany = (n: number) => {
    const one: number[] = [], cv: number[] = []
    for (let s = seed + 1; s < seed + n; s++) { const e = evaluate(k, s); one.push(e.one); cv.push(e.mean) }
    setHist((h) => ({ one: [...h.one, ...one], cv: [...h.cv, ...cv] }))
    setSeed((s) => s + n) // the effect adds the last one
  }

  const rowH = Math.min(26, 170 / k)
  const H = Math.round(rowH * k + 8)
  const drawFolds = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const x0 = 150, x1 = 560, w = (x1 - x0) / DATA.length
    ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle'
    for (let f = 0; f < k; f++) {
      const y = 4 + f * rowH
      ctx.fillStyle = t.muted; ctx.textAlign = 'left'
      ctx.fillText(t_(`Round ${f + 1}`, `Ronda ${f + 1}`), 20, y + rowH / 2)
      ev.perm.forEach((row, pos) => {
        const isVal = ev.foldOf[row] === f
        ctx.fillStyle = isVal ? rgb(t.series[1]) : rgb(t.series[0], 0.35)
        ctx.fillRect(x0 + pos * w + 0.5, y + 2, w - 1, rowH - 4)
      })
      ctx.fillStyle = t.text; ctx.textAlign = 'right'
      ctx.fillText(`${Math.round(ev.folds[f] * 100)}%`, 620, y + rowH / 2)
    }
  }
  const drawStrip = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const sx = xAxis(ctx, t, STRIP, [0.5, 1], t_('validation accuracy', 'exactitud en validación'))
    const rows: [string, number[], number][] = [
      [t_('One split', 'Una división'), hist.one, 24], [t_(`${k}-fold average`, `Promedio de ${k} folds`), hist.cv, 72]]
    ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left'
    for (const [name, vals, y] of rows) {
      ctx.fillStyle = t.text; ctx.fillText(name, 20, y)
      // equal scores are stacked above and below the row instead of hiding each other
      const seen = new Map<number, number>()
      vals.forEach((v, i) => {
        const last = i === vals.length - 1
        const key = Math.round(v * 200), n = seen.get(key) ?? 0
        seen.set(key, n + 1)
        const dy = Math.max(-15, Math.min(15, (n % 2 ? 1 : -1) * Math.ceil(n / 2) * 5))
        ctx.beginPath(); ctx.arc(sx(Math.max(0.5, v)), y + dy, last ? 6 : 4.5, 0, Math.PI * 2)
        ctx.fillStyle = rgb(t.series[0], last ? 1 : 0.35); ctx.fill()
        if (last) { ctx.strokeStyle = t.panel; ctx.lineWidth = 2; ctx.stroke() }
      })
    }
    ctx.beginPath(); ctx.moveTo(sx(TRUE_ACC), STRIP.y0); ctx.lineTo(sx(TRUE_ACC), STRIP.y1)
    ctx.strokeStyle = t.text; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.setLineDash([])
  }

  const pc = (v: number) => `${(v * 100).toFixed(1)}%`
  return (
    <Figure caption={t_(
      'Top: the 60 rows in shuffled order, one line per round of training. Orange rows are held out for validation in that round, and the number on the right is the accuracy on them. Bottom: the results of every shuffle so far. The dashed line is the accuracy on 2,000 new points, the number both estimates are trying to hit.',
      'Arriba: las 60 filas en orden revuelto, una línea por cada ronda de entrenamiento. Las filas naranjas se apartan para validar en esa ronda, y el número de la derecha es la exactitud con ellas. Abajo: los resultados de cada revuelto hasta ahora. La línea punteada es la exactitud con 2,000 puntos nuevos, el número al que intentan atinar las dos estimaciones.')}>
      <div className="lfig-controls">
        <Slider label={t_('Folds (k)', 'Folds (k)')} value={k} min={2} max={10} step={1} onChange={setK} />
        <button onClick={() => setSeed((s) => s + 1)}>{t_('Shuffle again', 'Revolver otra vez')}</button>
        <button className="primary" onClick={() => shuffleMany(20)}>{t_('Shuffle 20 times', 'Revolver 20 veces')}</button>
      </div>
      <Plot w={640} h={H} draw={drawFolds} deps={[ev, lang]} label={t_('How the rows are split into folds', 'Cómo se reparten las filas en folds')} />
      <Plot w={640} h={136} draw={drawStrip} deps={[hist, k, lang]} label={t_('Single-split scores against fold averages', 'Calificaciones de una división contra promedios de folds')} />
      <Readout items={[
        [t_('Average over the folds', 'Promedio de los folds'), pc(ev.mean)],
        [t_('Accuracy on 2,000 new points', 'Exactitud con 2,000 puntos nuevos'), pc(TRUE_ACC)],
        [t_('Spread of single splits', 'Dispersión de una división'), hist.one.length > 2 ? `± ${pc(sd(hist.one))}` : '–'],
        [t_('Spread of fold averages', 'Dispersión de los promedios'), hist.cv.length > 2 ? `± ${pc(sd(hist.cv))}` : '–'],
      ]} />
    </Figure>
  )
}
