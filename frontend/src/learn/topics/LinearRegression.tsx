import { useRef, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, axes, dot, gauss, mulberry32, scale } from '../figure'
import { tr, useLearnLang } from '../lang'

export function LinearRegression() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Model = () => (
  <math display="block">
    <mover><mi>y</mi><mo>^</mo></mover><mo>=</mo>
    <msub><mi>w</mi><mn>1</mn></msub><msub><mi>x</mi><mn>1</mn></msub><mo>+</mo>
    <msub><mi>w</mi><mn>2</mn></msub><msub><mi>x</mi><mn>2</mn></msub><mo>+</mo><mo>⋯</mo><mo>+</mo>
    <msub><mi>w</mi><mi>k</mi></msub><msub><mi>x</mi><mi>k</mi></msub><mo>+</mo><mi>b</mi>
  </math>
)
const R2 = () => (
  <math display="block">
    <msup><mi>R</mi><mn>2</mn></msup><mo>=</mo><mn>1</mn><mo>−</mo>
    <mfrac>
      <mrow><mo>∑</mo><msup><mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>−</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup></mrow>
      <mrow><mo>∑</mo><msup><mrow><mo>(</mo><msub><mi>y</mi><mi>i</mi></msub><mo>−</mo><mover><mi>y</mi><mo>‾</mo></mover><mo>)</mo></mrow><mn>2</mn></msup></mrow>
    </mfrac>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Linear regression predicts a number by adding up the features, each multiplied by its own weight. It is the
        oldest model in this lab, it trains in an instant, and it is still the first thing worth trying on a
        regression problem.
      </p>

      <h2>The model</h2>
      <Model />
      <p>
        Each feature <i>x</i> gets a weight <i>w</i>, and <i>b</i> shifts the whole prediction up or down. With one
        feature this is a line, with two a flat plane, and with more a flat surface you can't draw. The word
        <em> linear</em> refers to that flatness: doubling a feature always changes the prediction by the same amount,
        whatever the other features are.
      </p>
      <p>
        Training picks the weights that make the average squared error on the training data as small as possible.
        That choice is called <em>least squares</em>.
      </p>

      <DragFigure />

      <p>
        Drag a single point far away from the others and watch the line swing toward it. Because errors are squared,
        a point 10 units off counts 100 times as much as a point 1 unit off, so one bad value can tilt the whole fit.
        The topic on loss functions shows alternatives that care less about such points.
      </p>

      <h2>Two ways to find the weights</h2>
      <p>
        For least squares there is an exact answer, the <em>normal equation</em>, which solves for all the weights at
        once. It is what the figure uses, and what scikit-learn's <code>LinearRegression</code> does. Its cost grows
        with the cube of the number of features, so with thousands of features or millions of rows it gets slow, and
        then gradient descent, which improves the weights step by step, is the better tool. Both end up at the same
        weights.
      </p>

      <h2>How good is the fit</h2>
      <p>
        The average squared error depends on the units of the target, so a common companion is <i>R</i>², which
        compares the model with the laziest possible prediction, the mean of the targets:
      </p>
      <R2 />
      <p>
        1 means every point is on the line. 0 means the model does no better than always predicting the mean. On
        validation data it can even be negative, when the model is worse than that.
      </p>

      <h2>Reading the weights</h2>
      <p>
        A weight says how much the prediction changes when its feature grows by one unit and the others stay put.
        Two cautions:
      </p>
      <ul>
        <li>Weights are only comparable when the features are on similar scales. A feature in millimeters gets a
          weight 1000 times smaller than the same feature in meters.</li>
        <li>A weight describes the data, not cause and effect. If two features move together, the model can split the
          credit between them in odd ways, sometimes with opposite signs.</li>
      </ul>

      <h2>Curves with a straight model</h2>
      <p>
        Linear regression can still fit curves if you give it curved features. Add <i>x</i>² and <i>x</i>³ as extra
        columns and the model becomes a polynomial in <i>x</i>, while staying linear in its weights. That is what the
        figure in Overfitting and underfitting does, and why too many such features overfit. Ridge and lasso
        regression add a penalty on large weights to keep that in check.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/classic">Classic ML</a>, pick a table with a numeric target, such as Diabetes or
        California housing, and choose Linear regression. The Results tab shows <i>R</i>², a plot of each
        prediction against the true value, and the size of each weight under Feature importance. The features are
        scaled first, so those sizes can be compared.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La regresión lineal predice un número sumando las variables, cada una multiplicada por su propio peso. Es el
        modelo más viejo de este laboratorio, entrena en un instante, y sigue siendo lo primero que vale la pena
        probar en un problema de regresión.
      </p>

      <h2>El modelo</h2>
      <Model />
      <p>
        Cada variable <i>x</i> tiene un peso <i>w</i>, y <i>b</i> sube o baja toda la predicción. Con una variable esto
        es una recta, con dos un plano, y con más una superficie plana que no se puede dibujar. La palabra
        <em> lineal</em> se refiere a eso: duplicar una variable siempre cambia la predicción en la misma cantidad,
        sin importar las demás variables.
      </p>
      <p>
        Entrenar es elegir los pesos que hacen lo más chico posible el promedio del error al cuadrado en los datos de
        entrenamiento. A eso se le llama <em>mínimos cuadrados</em>.
      </p>

      <DragFigure />

      <p>
        Arrastra un solo punto lejos de los demás y mira cómo la recta gira hacia él. Como los errores se elevan al
        cuadrado, un punto a 10 unidades cuenta 100 veces más que uno a 1 unidad, así que un solo valor malo puede
        inclinar todo el ajuste. El tema de funciones de pérdida muestra alternativas a las que esos puntos les
        importan menos.
      </p>

      <h2>Dos formas de encontrar los pesos</h2>
      <p>
        Para mínimos cuadrados existe una respuesta exacta, la <em>ecuación normal</em>, que despeja todos los pesos de
        una vez. Es la que usa la figura, y la que usa <code>LinearRegression</code> de scikit-learn. Su costo crece con
        el cubo del número de variables, así que con miles de variables o millones de filas se vuelve lenta, y ahí
        conviene el descenso de gradiente, que mejora los pesos paso a paso. Los dos llegan a los mismos pesos.
      </p>

      <h2>Qué tan bueno es el ajuste</h2>
      <p>
        El promedio del error al cuadrado depende de las unidades del objetivo, así que suele acompañarse de
        <i> R</i>², que compara el modelo con la predicción más floja posible, el promedio de los objetivos:
      </p>
      <R2 />
      <p>
        1 quiere decir que todos los puntos están sobre la recta. 0 quiere decir que el modelo no es mejor que
        predecir siempre el promedio. Con datos de validación puede ser incluso negativo, cuando el modelo es peor que
        eso.
      </p>

      <h2>Cómo leer los pesos</h2>
      <p>
        Un peso dice cuánto cambia la predicción cuando su variable crece una unidad y las demás se quedan quietas.
        Dos precauciones:
      </p>
      <ul>
        <li>Los pesos solo se pueden comparar si las variables están en escalas parecidas. Una variable en milímetros
          tiene un peso 1000 veces más chico que la misma variable en metros.</li>
        <li>Un peso describe los datos, no causas y efectos. Si dos variables se mueven juntas, el modelo puede repartir
          el crédito entre ellas de formas raras, a veces con signos opuestos.</li>
      </ul>

      <h2>Curvas con un modelo recto</h2>
      <p>
        La regresión lineal también puede ajustar curvas si le das variables curvas. Agrega <i>x</i>² y <i>x</i>³ como
        columnas extra y el modelo se vuelve un polinomio en <i>x</i>, aunque sigue siendo lineal en sus pesos. Eso
        hace la figura de Sobreajuste y subajuste, y por eso demasiadas variables así sobreajustan. Las regresiones
        ridge y lasso agregan una penalización a los pesos grandes para controlarlo.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/classic">Classic ML</a>, elige una tabla con un objetivo numérico, como Diabetes o
        California housing, y elige Linear regression. La pestaña Results muestra <i>R</i>², una gráfica de cada
        predicción contra el valor real, y el tamaño de cada peso en Feature importance. Las variables se escalan
        antes, así que esos tamaños se pueden comparar.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: drag points, the line refits */

type Pt = [number, number]
const START: Pt[] = (() => {
  const r = mulberry32(21)
  return Array.from({ length: 14 }, () => { const x = 0.6 + r() * 8.8; return [x, 0.7 * x + 1.5 + gauss(r) * 0.8] as Pt })
})()
const BOX = { x0: 46, x1: 624, y0: 12, y1: 262 }
const XR: [number, number] = [0, 10], YR: [number, number] = [-2, 12]

function ols(pts: Pt[]) {
  const n = pts.length
  const mx = pts.reduce((s, p) => s + p[0], 0) / n, my = pts.reduce((s, p) => s + p[1], 0) / n
  let sxy = 0, sxx = 0, ssTot = 0
  for (const [x, y] of pts) { sxy += (x - mx) * (y - my); sxx += (x - mx) ** 2; ssTot += (y - my) ** 2 }
  const w = sxx ? sxy / sxx : 0, b = my - w * mx
  const ssRes = pts.reduce((s, [x, y]) => s + (w * x + b - y) ** 2, 0)
  return { w, b, mse: ssRes / n, r2: ssTot ? 1 - ssRes / ssTot : 1 }
}

function DragFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [pts, setPts] = useState<Pt[]>(START)
  const drag = useRef<number | null>(null)
  const sx = scale(XR[0], XR[1], BOX.x0, BOX.x1), sy = scale(YR[0], YR[1], BOX.y1, BOX.y0)
  const fit = ols(pts)

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    axes(ctx, t, BOX, XR, YR, 'x', 'y')
    ctx.save(); ctx.beginPath(); ctx.rect(BOX.x0, BOX.y0, BOX.x1 - BOX.x0, BOX.y1 - BOX.y0); ctx.clip()
    for (const [x, y] of pts) {
      ctx.beginPath(); ctx.moveTo(sx(x), sy(y)); ctx.lineTo(sx(x), sy(fit.w * x + fit.b))
      ctx.strokeStyle = rgb(t.series[7], 0.75); ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([])
    }
    ctx.beginPath(); ctx.moveTo(sx(XR[0]), sy(fit.w * XR[0] + fit.b)); ctx.lineTo(sx(XR[1]), sy(fit.w * XR[1] + fit.b))
    ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 2.5; ctx.stroke()
    pts.forEach(([x, y], i) => dot(ctx, sx(x), sy(y), drag.current === i ? 7 : 5, rgb(t.series[0]), t.panel))
    ctx.restore()
  }

  const nearest = (px: number, py: number) => {
    let best = -1, d = 14
    pts.forEach(([x, y], i) => { const e = Math.hypot(sx(x) - px, sy(y) - py); if (e < d) { d = e; best = i } })
    return best
  }
  const inside = (px: number, py: number) => px >= BOX.x0 && px <= BOX.x1 && py >= BOX.y0 && py <= BOX.y1
  const clampPt = (px: number, py: number): Pt => [
    +Math.min(XR[1], Math.max(XR[0], sx.inv(px))).toFixed(2), +Math.min(YR[1], Math.max(YR[0], sy.inv(py))).toFixed(2)]

  return (
    <Figure caption={t_(
      'Drag a point to move it, click an empty spot to add one, and double-click a point to remove it. The line is always the least squares fit, and the dashed lines are the errors it squares.',
      'Arrastra un punto para moverlo, haz clic en un lugar vacío para agregar uno y doble clic en un punto para quitarlo. La recta siempre es el ajuste de mínimos cuadrados, y las líneas punteadas son los errores que eleva al cuadrado.')}>
      <div onDoubleClick={(e) => {
        const r = (e.currentTarget.querySelector('canvas') as HTMLCanvasElement).getBoundingClientRect()
        const i = nearest(((e.clientX - r.left) / r.width) * 640, ((e.clientY - r.top) / r.height) * 300)
        if (i >= 0 && pts.length > 2) setPts((p) => p.filter((_, k) => k !== i))
      }}>
        <Plot w={640} h={300} draw={draw} deps={[pts, lang]}
          label={t_('Points you can drag, with the least squares line through them', 'Puntos que puedes arrastrar, con la recta de mínimos cuadrados')}
          onPointer={(px, py, kind) => {
            if (kind === 'down') {
              const i = nearest(px, py)
              if (i >= 0) drag.current = i
              else if (inside(px, py)) { setPts((p) => [...p, clampPt(px, py)]); drag.current = pts.length }
            } else if (kind === 'move' && drag.current !== null) {
              const i = drag.current
              setPts((p) => p.map((q, k) => (k === i ? clampPt(px, py) : q)))
            } else if (kind === 'up') drag.current = null
          }} />
      </div>
      <div className="lfig-controls">
        <button onClick={() => setPts(START)}>{t_('Reset the points', 'Volver a los puntos iniciales')}</button>
        <Readout items={[
          [t_('The line', 'La recta'), `y = ${fit.w.toFixed(2)} x ${fit.b < 0 ? '−' : '+'} ${Math.abs(fit.b).toFixed(2)}`],
          [t_('Average squared error', 'Error cuadrático medio'), fit.mse.toFixed(2)],
          ['R²', fit.r2.toFixed(2)],
          [t_('Points', 'Puntos'), String(pts.length)],
        ]} />
      </div>
    </Figure>
  )
}
