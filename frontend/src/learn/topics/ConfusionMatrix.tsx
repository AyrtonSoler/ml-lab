import { useMemo, useState } from 'react'
import { rgb, useTheme, type Theme } from '../../theme'
import { Figure, Plot, dot } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, drawRegions, frame, makeData, sx, sy, type P } from '../plane'

export function ConfusionMatrix() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A confusion matrix counts every combination of true class and predicted class. Where a single score says how
        often the model is wrong, the matrix shows which mistakes it makes.
      </p>

      <h2>How to read it</h2>
      <p>
        Each row is a true class and each column a predicted class, so the cell in row <i>i</i>, column <i>j</i> counts
        the examples of class <i>i</i> that the model called <i>j</i>. The diagonal holds the correct predictions.
        Everything off the diagonal is a mistake, and its position says exactly which one.
      </p>
      <p>
        The rows and columns also give the per-class scores from the previous topic. Reading along a row, the diagonal
        cell divided by the row total is that class's <em>recall</em>: how many of its examples were found. Reading
        down a column, the diagonal cell divided by the column total is its <em>precision</em>: how many of the
        predictions for that class were right.
      </p>

      <MatrixFigure />

      <h2>What it tells you</h2>
      <p>
        Mistakes are rarely spread evenly. On handwritten digits, a model typically mixes up 4 with 9 and 3 with 5, and
        almost never 0 with 1. That tells you where to look: maybe those digits need more examples, or a feature that
        tells them apart. A class whose row is spread across many columns is one the model barely understands. A column
        that collects mistakes from many rows is a class the model uses as a default when unsure.
      </p>
      <p>
        When classes have very different sizes, raw counts hide the small ones. Dividing each row by its total shows
        every row as shares that add up to 100%, which makes the recall of each class directly visible.
      </p>
      <p>
        With two classes the matrix has just four cells, and they are the four outcomes from the topic on precision and
        recall: true negatives and false positives in the first row, false negatives and true positives in the second.
      </p>

      <h2>In the lab</h2>
      <p>
        The Results tab of every classifier shows the confusion matrix on the test set, or on the validation set if
        there is no test set. Rows are the actual class and columns the predicted one, as here.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una matriz de confusión cuenta cada combinación de clase real y clase predicha. Donde una sola calificación dice
        qué tan seguido se equivoca el modelo, la matriz muestra en qué se equivoca.
      </p>

      <h2>Cómo leerla</h2>
      <p>
        Cada fila es una clase real y cada columna una clase predicha, así que la celda de la fila <i>i</i>, columna
        <i> j</i> cuenta los ejemplos de la clase <i>i</i> que el modelo llamó <i>j</i>. La diagonal tiene las
        predicciones correctas. Todo lo que está fuera de la diagonal es un error, y su posición dice exactamente cuál.
      </p>
      <p>
        Las filas y columnas también dan las calificaciones por clase del tema anterior. A lo largo de una fila, la celda
        de la diagonal entre el total de la fila es la <em>exhaustividad</em> de esa clase: cuántos de sus ejemplos se
        encontraron. Hacia abajo en una columna, la celda de la diagonal entre el total de la columna es su
        <em> precisión</em>: cuántas de las predicciones de esa clase fueron correctas.
      </p>

      <MatrixFigure />

      <h2>Lo que te dice</h2>
      <p>
        Los errores casi nunca se reparten parejo. Con dígitos escritos a mano, un modelo suele confundir el 4 con el 9 y
        el 3 con el 5, y casi nunca el 0 con el 1. Eso te dice dónde buscar: quizá esos dígitos necesitan más ejemplos, o
        una variable que los distinga. Una clase cuya fila se reparte en muchas columnas es una que el modelo apenas
        entiende. Una columna que junta errores de muchas filas es una clase que el modelo usa por defecto cuando duda.
      </p>
      <p>
        Cuando las clases tienen tamaños muy distintos, los conteos crudos esconden a las chicas. Dividir cada fila entre
        su total muestra cada fila como porcentajes que suman 100%, y así la exhaustividad de cada clase se ve
        directamente.
      </p>
      <p>
        Con dos clases la matriz tiene solo cuatro celdas, y son los cuatro resultados del tema de precisión y
        exhaustividad: verdaderos negativos y falsos positivos en la primera fila, falsos negativos y verdaderos
        positivos en la segunda.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        La pestaña Results de cada clasificador muestra la matriz de confusión en el conjunto de prueba, o en el de
        validación si no hay de prueba. Las filas son la clase real y las columnas la predicha, como aquí.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: a matrix tied to the points it counts */

function knn(train: P[], k: number) {
  return (x: number, y: number) => {
    const d = train.map((p) => [(p.x - x) ** 2 + (p.y - y) ** 2, p.c]).sort((a, b) => a[0] - b[0])
    const v = [0, 0, 0]
    for (let j = 0; j < k; j++) v[d[j][1]]++
    return v.map((c) => c / k)
  }
}
const argmax = (v: number[]) => v.indexOf(Math.max(...v))

function MatrixFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const T = useTheme()
  const [hard, setHard] = useState(false)
  const [sel, setSel] = useState<[number, number] | null>(null)
  const { held, predict, pred } = useMemo(() => {
    const noise = hard ? 2 : 1.3
    const train = makeData('blobs', 150, 61, noise)
    // the test set: more blue and orange than green, so the class sizes differ
    const held = makeData('blobs', 240, 62, noise).filter((p, i) => p.c !== 2 || i % 9 === 2)
    const predict = knn(train, 9)
    return { held, predict, pred: held.map((p) => argmax(predict(p.x, p.y))) }
  }, [hard])
  const M = [0, 1, 2].map((a) => [0, 1, 2].map((b) => held.filter((p, i) => p.c === a && pred[i] === b).length))
  const rowSum = M.map((r) => r.reduce((s, v) => s + v, 0))
  const colSum = [0, 1, 2].map((j) => M.reduce((s, r) => s + r[j], 0))
  const max = Math.max(...M.flat())

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, predict, 5)
    held.forEach((p, i) => {
      const on = !sel || (p.c === sel[0] && pred[i] === sel[1])
      const hue = t.series[p.c]
      if (on) dot(ctx, sx(p.x), sy(p.y), sel ? 5.5 : 4, rgb(hue), t.panel)
      else dot(ctx, sx(p.x), sy(p.y), 3, rgb(hue, 0.18))
    })
    frame(ctx, t)
  }

  const names = [t_('Blue', 'Azul'), t_('Orange', 'Naranja'), t_('Green', 'Verde')]
  const pct = (a: number, b: number) => (b ? `${Math.round((100 * a) / b)}%` : '–')
  return (
    <Figure caption={t_(
      'Top: held-out points, colored by their true class, over the regions where the model predicts each class. Bottom: the confusion matrix of those points. Click a cell to see which points it counts; click it again to see them all. The last column is each class\'s recall, the last row its precision.',
      'Arriba: puntos apartados, coloreados por su clase real, sobre las regiones donde el modelo predice cada clase. Abajo: la matriz de confusión de esos puntos. Haz clic en una celda para ver qué puntos cuenta; haz clic otra vez para verlos todos. La última columna es la exhaustividad de cada clase, y la última fila su precisión.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Difficulty', 'Dificultad')}>
          <button className={!hard ? 'on' : ''} onClick={() => { setHard(false); setSel(null) }}>{t_('Groups apart', 'Grupos separados')}</button>
          <button className={hard ? 'on' : ''} onClick={() => { setHard(true); setSel(null) }}>{t_('Groups overlapping', 'Grupos encimados')}</button>
        </div>
      </div>
      <div className="cm-row">
        <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[held, sel, lang]} label={t_('Held-out points and the model\'s regions', 'Puntos apartados y las regiones del modelo')} />
        <table className="cm-table">
          <thead>
            <tr><th colSpan={2} /><th colSpan={3} className="axis">{t_('Predicted', 'Predicha')}</th><th /></tr>
            <tr><th colSpan={2} />{names.map((n, j) => <th key={n} className="name"><i style={{ background: rgb(T.series[j]) }} />{n}</th>)}<th className="sum">{t_('Recall', 'Exhaustividad')}</th></tr>
          </thead>
          <tbody>
            {M.map((row, i) => (
              <tr key={i}>
                {i === 0 && <th rowSpan={3} className="axis side"><span>{t_('Actual', 'Real')}</span></th>}
                <th className="name"><i style={{ background: rgb(T.series[i]) }} />{names[i]}</th>
                {row.map((v, j) => {
                  const on = sel && sel[0] === i && sel[1] === j
                  const share = 0.06 + 0.5 * (v / max)
                  const bg = i === j ? rgb(T.series[i], share) : `color-mix(in srgb, var(--text) ${Math.round(share * 60)}%, transparent)`
                  return (
                    <td key={j}>
                      <button className={`cm-cell${on ? ' on' : ''}${i === j ? ' diag' : ''}`}
                        style={{ background: bg }}
                        aria-pressed={!!on} onClick={() => setSel(on ? null : [i, j])}>{v}</button>
                    </td>
                  )
                })}
                <td className="sum">{pct(row[i], rowSum[i])}</td>
              </tr>
            ))}
            <tr>
              <th colSpan={2} className="sum">{t_('Precision', 'Precisión')}</th>
              {colSum.map((s, j) => <td key={j} className="sum">{pct(M[j][j], s)}</td>)}
              <td />
            </tr>
          </tbody>
        </table>
      </div>
    </Figure>
  )
}
