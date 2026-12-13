import { useMemo, useState, type ReactNode } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, dot, gauss, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'

export function RegressionMetrics() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Eq = ({ lhs, body }: { lhs: string; body: ReactNode }) => (
  <math display="block"><mtext>{lhs}</mtext><mo>=</mo>{body}</math>
)
const mean = (inner: ReactNode) => (
  <><mfrac><mn>1</mn><mi>n</mi></mfrac><munder><mo>∑</mo><mi>i</mi></munder>{inner}</>
)
const err = <mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>−</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>)</mo></mrow>
const MAE = () => <Eq lhs="MAE" body={mean(<mrow><mo>|</mo><msub><mi>y</mi><mi>i</mi></msub><mo>−</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>|</mo></mrow>)} />
const RMSE = () => <Eq lhs="RMSE" body={<msqrt>{mean(<msup>{err}<mn>2</mn></msup>)}</msqrt>} />
const R2 = () => (
  <math display="block">
    <msup><mi>R</mi><mn>2</mn></msup><mo>=</mo><mn>1</mn><mo>−</mo>
    <mfrac><mrow><munder><mo>∑</mo><mi>i</mi></munder><msup>{err}<mn>2</mn></msup></mrow>
      <mrow><munder><mo>∑</mo><mi>i</mi></munder><msup><mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>−</mo><mover><mi>y</mi><mo>‾</mo></mover><mo>)</mo></mrow><mn>2</mn></msup></mrow></mfrac>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        When the target is a number, such as a price or a temperature, every prediction misses by some amount. Regression
        metrics differ in how they add those misses up.
      </p>

      <h2>Mean absolute error</h2>
      <MAE />
      <p>
        MAE is the average size of the miss, in the target's own units. “On average the price estimate is off by
        $24,000” is a sentence anyone can understand, which makes MAE the easiest metric to report. Every dollar of error
        counts the same, whether it comes from a small miss or a large one.
      </p>

      <h2>Mean squared error and its root</h2>
      <RMSE />
      <p>
        MSE squares each miss before averaging, so large misses weigh much more: one miss of 100 counts as much as a
        hundred misses of 10. That is often what you want, when a big error is much worse than several small ones, and
        it is the loss most regression models are trained on. Its units are squared, though (dollars squared), so it is
        usually reported as its square root, RMSE, which is back in the target's units. RMSE is always at least as large
        as MAE, and a big gap between them means a few predictions are far off.
      </p>

      <RegFigure />

      <h2>R²</h2>
      <R2 />
      <p>
        R² compares the model with the simplest possible one, which always predicts the average <i>ȳ</i>. A score of 1
        means perfect predictions; 0 means no better than the average; below 0 means worse than the average. Because it
        has no units, R² is handy for comparing models on the same data. It is not comparable across datasets, though:
        the same model looks better on a target that varies a lot than on one that varies little, without its errors
        changing at all.
      </p>

      <h2>Look beyond the numbers</h2>
      <p>
        Two models with the same RMSE can fail in very different ways. Plot predicted against actual values. Points
        that drift away from the diagonal at high values show the model underestimates expensive houses. A cloud that is
        shifted to one side shows a bias, which the signed average error also reveals. Errors that grow with the target
        suggest predicting the logarithm of the target instead, or reporting errors in percent.
      </p>

      <h2>In the lab</h2>
      <p>
        For regression, the Results tab lists R², MSE, RMSE and MAE for every split. It also plots actual against
        predicted values on the test set, and a histogram of the errors titled “How far off the predictions are”.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Cuando el objetivo es un número, como un precio o una temperatura, cada predicción falla por alguna cantidad. Las
        métricas de regresión se distinguen en cómo suman esas fallas.
      </p>

      <h2>Error absoluto medio</h2>
      <MAE />
      <p>
        El MAE es el tamaño promedio de la falla, en las mismas unidades del objetivo. “En promedio el precio estimado se
        equivoca por $24,000” es una frase que cualquiera entiende, y eso hace del MAE la métrica más fácil de reportar.
        Cada peso de error cuenta igual, venga de una falla chica o de una grande.
      </p>

      <h2>Error cuadrático medio y su raíz</h2>
      <RMSE />
      <p>
        El MSE eleva al cuadrado cada falla antes de promediar, así que las fallas grandes pesan mucho más: una falla de
        100 cuenta tanto como cien fallas de 10. Muchas veces eso es lo que quieres, cuando un error grande es mucho peor
        que varios chicos, y es la pérdida con la que se entrenan la mayoría de los modelos de regresión. Sus unidades
        quedan al cuadrado (pesos al cuadrado), así que normalmente se reporta su raíz, el RMSE, que vuelve a las
        unidades del objetivo. El RMSE siempre es al menos tan grande como el MAE, y una diferencia grande entre los dos
        significa que unas pocas predicciones están muy lejos.
      </p>

      <RegFigure />

      <h2>R²</h2>
      <R2 />
      <p>
        R² compara el modelo con el más simple posible, que siempre predice el promedio <i>ȳ</i>. Un 1 significa
        predicciones perfectas; 0 significa no ser mejor que el promedio; menos de 0 significa ser peor que el promedio.
        Como no tiene unidades, R² sirve para comparar modelos con los mismos datos. Pero no se puede comparar entre
        conjuntos distintos: el mismo modelo se ve mejor con un objetivo que varía mucho que con uno que varía poco, sin
        que sus errores cambien en nada.
      </p>

      <h2>Mira más allá de los números</h2>
      <p>
        Dos modelos con el mismo RMSE pueden fallar de formas muy distintas. Grafica lo predicho contra lo real. Puntos
        que se alejan de la diagonal en valores altos muestran que el modelo subestima las casas caras. Una nube corrida
        hacia un lado muestra un sesgo, que el error promedio con signo también revela. Errores que crecen con el
        objetivo sugieren predecir el logaritmo del objetivo, o reportar los errores en porcentaje.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En regresión, la pestaña Results muestra R², MSE, RMSE y MAE para cada conjunto. También grafica lo real contra
        lo predicho en el conjunto de prueba, y un histograma de los errores con el título “How far off the predictions
        are”.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: house prices, actual against predicted */

const HOUSES = (() => {
  const r = mulberry32(71)
  return Array.from({ length: 30 }, () => {
    const actual = 150 + r() * 450
    return { actual, pred: actual + gauss(r) * 28 }
  })
})()
// the house that gets the big miss: a cheap one, so the miss is large next to its price
const BIG = HOUSES.reduce((b, h, i) => (h.actual < HOUSES[b].actual ? i : b), 0)
const BOX = { x0: 70, x1: 620, y0: 12, y1: 326 }

function RegFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [miss, setMiss] = useState(0)
  const [shift, setShift] = useState(0)
  const pts = useMemo(() => HOUSES.map((h, i) => ({ actual: h.actual, pred: h.pred + shift + (i === BIG ? miss : 0) })), [miss, shift])

  const n = pts.length
  const res = pts.map((p) => p.actual - p.pred)
  const mae = res.reduce((s, e) => s + Math.abs(e), 0) / n
  const mse = res.reduce((s, e) => s + e * e, 0) / n
  const ybar = pts.reduce((s, p) => s + p.actual, 0) / n
  const r2 = 1 - (mse * n) / pts.reduce((s, p) => s + (p.actual - ybar) ** 2, 0)
  const bias = -res.reduce((s, e) => s + e, 0) / n

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX, [100, 650], [50, 750], t_('actual price, thousands', 'precio real, miles'), t_('predicted price, thousands', 'precio predicho, miles'))
    ctx.save(); ctx.beginPath(); ctx.rect(BOX.x0, BOX.y0, BOX.x1 - BOX.x0, BOX.y1 - BOX.y0); ctx.clip()
    ctx.setLineDash([5, 5]); ctx.strokeStyle = t.muted; ctx.lineWidth = 1.25
    ctx.beginPath(); ctx.moveTo(sx(50), sy(50)); ctx.lineTo(sx(750), sy(750)); ctx.stroke(); ctx.setLineDash([])
    pts.forEach((p) => {
      ctx.beginPath(); ctx.moveTo(sx(p.actual), sy(p.actual)); ctx.lineTo(sx(p.actual), sy(p.pred))
      ctx.strokeStyle = rgb(t.series[1], 0.8); ctx.lineWidth = 1.5; ctx.stroke()
    })
    pts.forEach((p, i) => {
      dot(ctx, sx(p.actual), sy(p.pred), 4.5, rgb(t.series[0]), t.panel)
      if (i === BIG && miss > 0) { ctx.beginPath(); ctx.arc(sx(p.actual), sy(p.pred), 9, 0, Math.PI * 2); ctx.strokeStyle = t.text; ctx.lineWidth = 1.5; ctx.stroke() }
    })
    ctx.restore()
  }

  const k = (v: number) => `${v.toFixed(1)}k`
  return (
    <Figure caption={t_(
      'Each dot is a house: its real price across, the model\'s estimate up. Dots on the dashed diagonal are exact, and the orange segments are the errors. Give one house a large miss and watch RMSE react far more than MAE.',
      'Cada punto es una casa: su precio real a lo ancho y lo que estima el modelo hacia arriba. Los puntos sobre la diagonal punteada son exactos, y los segmentos naranjas son los errores. Dale a una casa una falla grande y mira cómo el RMSE reacciona mucho más que el MAE.')}>
      <div className="lfig-controls">
        <Slider label={t_('One big miss', 'Una falla grande')} value={miss} min={0} max={300} step={5} onChange={setMiss} show={(v) => `+${v}k`} />
        <Slider label={t_('Shift every prediction', 'Mover todas las predicciones')} value={shift} min={-80} max={80} step={5} onChange={setShift} show={(v) => `${v > 0 ? '+' : ''}${v}k`} />
      </div>
      <Plot w={640} h={370} draw={draw} deps={[pts, lang]} label={t_('Predicted against actual house prices', 'Precio predicho contra precio real')} />
      <Readout items={[
        ['MAE', k(mae)],
        ['RMSE', k(Math.sqrt(mse))],
        ['R²', r2.toFixed(3)],
        [t_('Average error, with sign', 'Error promedio, con signo'), `${bias >= 0 ? '+' : ''}${k(bias)}`],
      ]} />
    </Figure>
  )
}
