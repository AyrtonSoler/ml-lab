import { useMemo, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, dot, gauss, leastSquares, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Overfitting() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A model can fail in two opposite ways. It can be too simple to capture the pattern in the data, or so flexible
        that it learns the noise along with the pattern. Both show up as bad scores on new data, but they look
        different on the training data.
      </p>

      <h2>A curve through some points</h2>
      <p>
        In the figure the model is a polynomial: a straight line at degree 1, a parabola at degree 2, and more bends at
        each degree above that. The filled dots are the training points. The rings come from the same curve with the
        same amount of noise, and are kept aside for validation.
      </p>

      <PolyFigure />

      <p>
        At degree 0 or 1 the model cannot bend enough. It misses the training points and the validation points by
        about the same, large amount. That is <em>underfitting</em>: the model is too simple for the pattern.
      </p>
      <p>
        From degree 3 or so the curve follows the shape well, and both errors are low. Keep going and the training
        error keeps falling, because each extra degree gives the curve more freedom to pass close to every training dot.
        The validation error stops improving and then climbs. The curve starts to wiggle between the training points,
        chasing noise that the validation points don't share. That is <em>overfitting</em>. At degree 11, with 12
        points, the curve passes through, or almost through, every training point and the training error is close to zero.
      </p>
      <p>
        Press <b>New sample</b> at a high degree: the curve changes a lot from one sample to the next, even though the
        pattern behind the points is the same. An overfit model depends on the particular sample it saw. At low degree
        the curve barely moves, but it is wrong in the same way every time.
      </p>

      <h2>How to tell which one you have</h2>
      <table className="ltable">
        <thead><tr><th></th><th>Training error</th><th>Validation error</th></tr></thead>
        <tbody>
          <tr><td>Underfitting</td><td>High</td><td>High, close to the training error</td></tr>
          <tr><td>About right</td><td>Low</td><td>Low, a little above the training error</td></tr>
          <tr><td>Overfitting</td><td>Very low</td><td>Clearly higher than the training error, and often rising</td></tr>
        </tbody>
      </table>
      <p>
        During training of a neural network you see the same thing over time instead of over degree. Both loss curves
        fall at first; at some point the validation curve flattens and turns up while the training curve keeps going
        down. Every epoch after that point makes the model worse on new data.
      </p>

      <h2>What helps</h2>
      <ul>
        <li><b>More data.</b> Switch the figure to 50 training points and try degree 11 again. With more points the
          curve has less room to wiggle between them.</li>
        <li><b>A simpler model.</b> Fewer degrees, fewer layers, shallower trees.</li>
        <li><b>Regularization.</b> A penalty on large weights (weight decay) or randomly switching off neurons during
          training (dropout) keeps a flexible model from bending too sharply.</li>
        <li><b>Early stopping.</b> Stop training when the validation loss stops improving and keep the weights from
          that point.</li>
      </ul>
      <p>
        For underfitting the fixes go the other way: a more flexible model, better features, or more training.
      </p>

      <h2>In the lab</h2>
      <p>
        Every training page plots training and validation curves together. In <a href="#/experiment/nets">Neural
        networks</a> you can set early stopping, weight decay and dropout, and the Results tab keeps the weights from
        the best validation epoch.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un modelo puede fallar de dos formas opuestas. Puede ser demasiado simple para captar el patrón de los datos, o
        tan flexible que aprende el ruido junto con el patrón. Las dos se notan como malas calificaciones con datos
        nuevos, pero se ven distintas en los datos de entrenamiento.
      </p>

      <h2>Una curva entre unos puntos</h2>
      <p>
        En la figura el modelo es un polinomio: una recta en grado 1, una parábola en grado 2, y más curvas en cada grado
        siguiente. Los puntos rellenos son los de entrenamiento. Los anillos salen de la misma curva con la misma
        cantidad de ruido, y se apartan para validación.
      </p>

      <PolyFigure />

      <p>
        En grado 0 o 1 el modelo no se puede doblar lo suficiente. Falla con los puntos de entrenamiento y con los de
        validación por más o menos lo mismo, y es mucho. Eso es <em>subajuste</em> (underfitting): el modelo es
        demasiado simple para el patrón.
      </p>
      <p>
        Desde el grado 3 más o menos, la curva sigue bien la forma y los dos errores son bajos. Si sigues subiendo, el
        error de entrenamiento sigue bajando, porque cada grado extra le da a la curva más libertad para pasar cerca de
        cada punto de entrenamiento. El error de validación deja de mejorar y luego sube. La curva empieza a ondular
        entre los puntos de entrenamiento, persiguiendo un ruido que los puntos de validación no tienen. Eso es
        <em> sobreajuste</em> (overfitting). En grado 11, con 12 puntos, la curva pasa por cada punto de entrenamiento, o casi,
        y el error de entrenamiento queda cerca de cero.
      </p>
      <p>
        Presiona <b>Otra muestra</b> con un grado alto: la curva cambia mucho de una muestra a otra, aunque el patrón
        detrás de los puntos es el mismo. Un modelo sobreajustado depende de la muestra que le tocó ver. Con grado bajo
        la curva casi no se mueve, pero se equivoca igual cada vez.
      </p>

      <h2>Cómo saber cuál tienes</h2>
      <table className="ltable">
        <thead><tr><th></th><th>Error de entrenamiento</th><th>Error de validación</th></tr></thead>
        <tbody>
          <tr><td>Subajuste</td><td>Alto</td><td>Alto, parecido al de entrenamiento</td></tr>
          <tr><td>Bien</td><td>Bajo</td><td>Bajo, un poco arriba del de entrenamiento</td></tr>
          <tr><td>Sobreajuste</td><td>Muy bajo</td><td>Claramente más alto que el de entrenamiento, y muchas veces subiendo</td></tr>
        </tbody>
      </table>
      <p>
        Al entrenar una red neuronal ves lo mismo a lo largo del tiempo en vez de a lo largo del grado. Las dos curvas
        de pérdida bajan al principio; en algún momento la de validación se aplana y empieza a subir mientras la de
        entrenamiento sigue bajando. Cada época después de ese punto empeora el modelo con datos nuevos.
      </p>

      <h2>Qué ayuda</h2>
      <ul>
        <li><b>Más datos.</b> Cambia la figura a 50 puntos de entrenamiento y prueba otra vez el grado 11. Con más puntos
          la curva tiene menos espacio para ondular entre ellos.</li>
        <li><b>Un modelo más simple.</b> Menos grados, menos capas, árboles menos profundos.</li>
        <li><b>Regularización.</b> Una penalización a los pesos grandes (weight decay) o apagar neuronas al azar durante
          el entrenamiento (dropout) evitan que un modelo flexible se doble demasiado.</li>
        <li><b>Parada temprana.</b> Detener el entrenamiento cuando la pérdida de validación deja de mejorar y quedarse
          con los pesos de ese momento.</li>
      </ul>
      <p>
        Para el subajuste las soluciones van al revés: un modelo más flexible, mejores variables o más entrenamiento.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Cada página de entrenamiento grafica juntas las curvas de entrenamiento y validación. En <a
        href="#/experiment/nets">Neural networks</a> puedes activar la parada temprana, weight decay y dropout, y la
        pestaña Results se queda con los pesos de la mejor época de validación.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: polynomial degree */

const truth = (x: number) => 0.8 * Math.sin(Math.PI * x) + 0.3 * x
const NOISE = 0.22
const MAXDEG = 11

function sample(seed: number, n: number): [number, number][] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => { const x = -1 + 2 * r(); return [x, truth(x) + gauss(r) * NOISE] as [number, number] })
}
/** Chebyshev polynomials T0..Td at x: a basis that keeps high-degree fits numerically stable on [-1, 1]. */
function cheb(x: number, d: number) {
  const out = [1, x]
  for (let k = 2; k <= d; k++) out.push(2 * x * out[k - 1] - out[k - 2])
  return out.slice(0, d + 1)
}
function fit(pts: [number, number][], d: number) {
  const c = leastSquares(pts.map(([x]) => cheb(x, d)), pts.map(([, y]) => y), 1e-10)
  return (x: number) => cheb(x, d).reduce((s, v, i) => s + v * c[i], 0)
}
const mseOf = (f: (x: number) => number, pts: [number, number][]) => pts.reduce((s, [x, y]) => s + (f(x) - y) ** 2, 0) / pts.length

const BOXL = { x0: 46, x1: 312, y0: 12, y1: 236 }
const BOXR = { x0: 56, x1: 312, y0: 12, y1: 236 }
const YTOP = 0.4

function PolyFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [deg, setDeg] = useState(1)
  const [seed, setSeed] = useState(4)
  const [n, setN] = useState(12)

  const { train, val, curves } = useMemo(() => {
    const train = sample(seed, n), val = sample(seed + 1000, 60)
    const curves = Array.from({ length: MAXDEG + 1 }, (_, d) => {
      const f = fit(train, d)
      return { f, tr: mseOf(f, train), va: mseOf(f, val) }
    })
    return { train, val, curves }
  }, [seed, n])
  const cur = curves[deg]

  const drawFit = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOXL, [-1, 1], [-1.8, 1.8], 'x', 'y')
    ctx.save()
    ctx.beginPath(); ctx.rect(BOXL.x0, BOXL.y0, BOXL.x1 - BOXL.x0, BOXL.y1 - BOXL.y0); ctx.clip()
    for (const [x, y] of val) { ctx.beginPath(); ctx.arc(sx(x), sy(y), 3.5, 0, Math.PI * 2); ctx.strokeStyle = rgb(t.series[1], 0.75); ctx.lineWidth = 1.5; ctx.stroke() }
    ctx.beginPath()
    for (let i = 0; i <= 300; i++) { const x = -1 + (2 * i) / 300; const y = cur.f(x); if (i === 0) ctx.moveTo(sx(x), sy(y)); else ctx.lineTo(sx(x), sy(y)) }
    ctx.strokeStyle = t.text; ctx.lineWidth = 2.25; ctx.stroke()
    for (const [x, y] of train) dot(ctx, sx(x), sy(y), 4.5, rgb(t.series[0]), t.panel)
    ctx.restore()
  }

  const drawErr = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOXR, [0, MAXDEG], [0, YTOP], t_('degree', 'grado'), t_('average squared error', 'error cuadrático medio'))
    const line = (key: 'tr' | 'va', c: string) => {
      ctx.beginPath()
      curves.forEach((cv, d) => { const y = sy(Math.min(cv[key], YTOP * 1.02)); if (d === 0) ctx.moveTo(sx(d), y); else ctx.lineTo(sx(d), y) })
      ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.stroke()
      curves.forEach((cv, d) => dot(ctx, sx(d), sy(Math.min(cv[key], YTOP * 1.02)), d === deg ? 5.5 : 3, c, d === deg ? t.panel : undefined))
    }
    ctx.save(); ctx.beginPath(); ctx.rect(BOXR.x0 - 6, BOXR.y0 - 6, BOXR.x1 - BOXR.x0 + 12, BOXR.y1 - BOXR.y0 + 12); ctx.clip()
    ctx.strokeStyle = rgb(t.series[2], 0.35); ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(sx(0), sy(NOISE ** 2)); ctx.lineTo(sx(MAXDEG), sy(NOISE ** 2)); ctx.stroke(); ctx.setLineDash([])
    line('tr', rgb(t.series[0])); line('va', rgb(t.series[1]))
    ctx.restore()
  }

  const fmt = (v: number) => (v > 99 ? '> 99' : v.toFixed(3))
  return (
    <Figure wide caption={t_(
      'Left: the training points (filled), the validation points (rings) and the fitted curve. Right: the error on each set at every degree, with the current degree marked. The dashed line is the noise level, the lowest error any model could reach on new points. Errors above the top of the plot are drawn at the edge.',
      'Izquierda: los puntos de entrenamiento (rellenos), los de validación (anillos) y la curva ajustada. Derecha: el error en cada conjunto para cada grado, con el grado actual marcado. La línea punteada es el nivel del ruido, el error más bajo que cualquier modelo podría lograr con puntos nuevos. Los errores que se salen por arriba se dibujan en el borde.')}>
      <div className="lfig-controls">
        <Slider label={t_('Degree', 'Grado')} value={deg} min={0} max={MAXDEG} step={1} onChange={setDeg} />
        <div className="seg" role="group" aria-label={t_('Training points', 'Puntos de entrenamiento')}>
          <button className={n === 12 ? 'on' : ''} onClick={() => setN(12)}>{t_('12 training points', '12 puntos')}</button>
          <button className={n === 50 ? 'on' : ''} onClick={() => setN(50)}>{t_('50 training points', '50 puntos')}</button>
        </div>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('New sample', 'Otra muestra')}</button>
      </div>
      <div className="lfig-row">
        <Plot w={324} h={270} draw={drawFit} deps={[deg, seed, n, lang]} label={t_('A polynomial fitted to noisy points', 'Un polinomio ajustado a puntos con ruido')} />
        <Plot w={324} h={270} draw={drawErr} deps={[deg, seed, n, lang]} label={t_('Training and validation error for every degree', 'Error de entrenamiento y de validación para cada grado')} />
      </div>
      <div className="lfig-legend">
        <span><i className="dot" style={{ background: col('c1') }} />{t_('training', 'entrenamiento')}</span>
        <span><i className="ring" style={{ borderColor: col('c2') }} />{t_('validation', 'validación')}</span>
      </div>
      <Readout items={[
        [t_('Training error', 'Error de entrenamiento'), fmt(cur.tr)],
        [t_('Validation error', 'Error de validación'), fmt(cur.va)],
        [t_('Verdict', 'Diagnóstico'), cur.va <= 1.6 * Math.min(...curves.map((c) => c.va)) ? t_('about right', 'bien')
          : cur.tr > 0.7 * cur.va ? t_('underfitting', 'subajuste') : t_('overfitting', 'sobreajuste')],
      ]} />
    </Figure>
  )
}
