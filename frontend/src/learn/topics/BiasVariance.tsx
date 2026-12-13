import { useMemo, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, dot, gauss, leastSquares, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'

export function BiasVariance() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Decomp = ({ b, v, n, e }: { b: string; v: string; n: string; e: string }) => (
  <math display="block">
    <mtext>{e}</mtext><mo>=</mo><msup><mtext>{b}</mtext><mn>2</mn></msup><mo>+</mo><mtext>{v}</mtext><mo>+</mo><mtext>{n}</mtext>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        The error a model makes on new data comes from three sources. Telling them apart explains overfitting and
        underfitting, and says which remedy will help.
      </p>

      <h2>Same model, different training sets</h2>
      <p>
        Imagine collecting the training data many times over, each time a fresh sample from the same source, and training
        the same kind of model on each. You would get a slightly different model every time. Two things describe that
        family of models:
      </p>
      <ul>
        <li><b>Bias</b> is how far their average is from the truth. A straight line fitted to a curve misses in the same
          places whatever the sample. That error is built into the choice of model.</li>
        <li><b>Variance</b> is how much they disagree with each other. A very flexible model follows the noise of each
          sample, so every sample gives a different curve.</li>
      </ul>
      <p>
        For squared error, the expected error on a new point splits exactly into those two plus the noise in the data,
        which no model can remove:
      </p>
      <Decomp e="expected error" b="bias" v="variance" n="noise" />

      <BvFigure />

      <h2>The trade-off</h2>
      <p>
        At degree 1 the fits barely change between samples, but they all miss the curve: high bias, low variance. At
        degree 9 their average follows the curve closely, but each fit wiggles around it, bending toward the noise of
        its own sample: low bias, higher variance. In
        between, the sum is lowest. This is the U shape from the topic on overfitting, now split into its parts.
      </p>
      <p>
        The split tells you what to do. If the error is mostly bias (training and validation errors both high and close
        together), use a more flexible model or better features. If it is mostly variance (training error low,
        validation error much higher), get more data, regularize, simplify the model, or average several models.
      </p>
      <p>
        Ensembles act on exactly these terms. A random forest averages many deep trees, which keeps their low bias and
        cancels much of their variance. Boosting adds many shallow trees, each fixing what is left, which lowers the bias
        of a simple model. Very large neural networks do not always follow the simple U shape, because the training
        method itself limits how wildly they can fit; but the two questions, “systematically off?” and “unstable?”, are
        still the right ones to ask.
      </p>

      <h2>In the lab</h2>
      <p>
        The Progress tab of every run plots training and validation scores together. A large gap between them points to
        variance; both being poor points to bias. k-nearest neighbors and decision trees in
        <a href="#/experiment/classic"> Classic ML</a> sweep their main setting, so one run shows the whole trade-off.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        El error que comete un modelo con datos nuevos viene de tres fuentes. Distinguirlas explica el sobreajuste y el
        subajuste, y dice qué remedio va a ayudar.
      </p>

      <h2>El mismo modelo, distintos datos de entrenamiento</h2>
      <p>
        Imagina juntar los datos de entrenamiento muchas veces, cada vez una muestra nueva de la misma fuente, y entrenar
        el mismo tipo de modelo con cada una. Obtendrías un modelo un poco distinto cada vez. Dos cosas describen esa
        familia de modelos:
      </p>
      <ul>
        <li><b>El sesgo</b> es qué tan lejos está su promedio de la verdad. Una recta ajustada a una curva falla en los
          mismos lugares sin importar la muestra. Ese error viene con la elección del modelo.</li>
        <li><b>La varianza</b> es qué tanto difieren entre sí. Un modelo muy flexible sigue el ruido de cada muestra, así
          que cada muestra da una curva distinta.</li>
      </ul>
      <p>
        Con el error cuadrático, el error esperado en un punto nuevo se separa exactamente en esas dos partes más el ruido
        de los datos, que ningún modelo puede quitar:
      </p>
      <Decomp e="error esperado" b="sesgo" v="varianza" n="ruido" />

      <BvFigure />

      <h2>El equilibrio</h2>
      <p>
        Con grado 1 los ajustes casi no cambian entre muestras, pero todos fallan la curva: sesgo alto, varianza baja.
        Con grado 9 su promedio sigue muy bien la curva, pero cada ajuste ondula a su alrededor, doblándose hacia el
        ruido de su propia muestra: sesgo bajo, varianza más alta. En
        medio, la suma es la más baja. Es la forma de U del tema de sobreajuste, ahora separada en sus partes.
      </p>
      <p>
        La separación dice qué hacer. Si el error es sobre todo sesgo (errores de entrenamiento y validación altos y
        parecidos), usa un modelo más flexible o mejores variables. Si es sobre todo varianza (error de entrenamiento
        bajo y de validación mucho más alto), consigue más datos, regulariza, simplifica el modelo o promedia varios
        modelos.
      </p>
      <p>
        Los conjuntos de modelos actúan justo sobre estas partes. Un random forest promedia muchos árboles profundos, lo
        que conserva su sesgo bajo y cancela buena parte de su varianza. El boosting suma muchos árboles chicos, cada uno
        corrigiendo lo que falta, y eso baja el sesgo de un modelo simple. Las redes neuronales muy grandes no siempre
        siguen la U simple, porque el propio método de entrenamiento limita qué tan alocado puede ser su ajuste; pero las
        dos preguntas, “¿falla de forma sistemática?” y “¿es inestable?”, siguen siendo las correctas.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        La pestaña Progress de cada corrida grafica juntas las calificaciones de entrenamiento y de validación. Una
        diferencia grande entre ellas apunta a varianza; si las dos son malas, apunta a sesgo. k vecinos más cercanos y
        los árboles de decisión en <a href="#/experiment/classic">Classic ML</a> recorren su ajuste principal, así que
        una sola corrida muestra todo el equilibrio.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: many fits of the same degree */

const truth = (x: number) => 0.8 * Math.sin(Math.PI * x) + 0.3 * x
const NOISE = 0.25, N = 20, SAMPLES = 30, MAXDEG = 9
const GRID = Array.from({ length: 81 }, (_, i) => -1 + i / 40)

function cheb(x: number, d: number) {
  const out = [1, x]
  for (let k = 2; k <= d; k++) out.push(2 * x * out[k - 1] - out[k - 2])
  return out.slice(0, d + 1)
}

/** For every degree, the predictions on GRID of SAMPLES models, each fitted to its own sample of N points. */
function simulate() {
  const r = mulberry32(91)
  // x spread evenly with a little jitter, so no fit has to guess far beyond its points; only the noise differs
  const sets = Array.from({ length: SAMPLES }, () => Array.from({ length: N }, (_, i) => {
    const x = -1 + (2 * (i + 0.5)) / N + (r() - 0.5) * (1.6 / N)
    return [x, truth(x) + gauss(r) * NOISE]
  }))
  return Array.from({ length: MAXDEG + 1 }, (_, d) => {
    const preds = sets.map((s) => {
      const c = leastSquares(s.map(([x]) => cheb(x, d)), s.map(([, y]) => y), 1e-10)
      return GRID.map((x) => cheb(x, d).reduce((a, v, i) => a + v * c[i], 0))
    })
    const avg = GRID.map((_, g) => preds.reduce((a, p) => a + p[g], 0) / SAMPLES)
    const bias2 = GRID.reduce((a, x, g) => a + (avg[g] - truth(x)) ** 2, 0) / GRID.length
    const variance = GRID.reduce((a, _, g) => a + preds.reduce((s, p) => s + (p[g] - avg[g]) ** 2, 0) / SAMPLES, 0) / GRID.length
    return { preds, avg, bias2, variance }
  })
}

const BOXL = { x0: 46, x1: 312, y0: 12, y1: 236 }
const BOXR = { x0: 56, x1: 312, y0: 12, y1: 236 }
const YTOP = 0.3

function BvFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [deg, setDeg] = useState(1)
  const sims = useMemo(simulate, [])
  const cur = sims[deg]

  const drawFits = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOXL, [-1, 1], [-1.8, 1.8], 'x', 'y')
    ctx.save(); ctx.beginPath(); ctx.rect(BOXL.x0, BOXL.y0, BOXL.x1 - BOXL.x0, BOXL.y1 - BOXL.y0); ctx.clip()
    const path = (ys: number[]) => { ctx.beginPath(); GRID.forEach((x, g) => (g ? ctx.lineTo(sx(x), sy(ys[g])) : ctx.moveTo(sx(x), sy(ys[g])))) }
    for (const p of cur.preds) { path(p); ctx.strokeStyle = rgb(t.series[0], 0.28); ctx.lineWidth = 1.25; ctx.stroke() }
    path(GRID.map(truth)); ctx.strokeStyle = t.text; ctx.lineWidth = 2; ctx.setLineDash([6, 5]); ctx.stroke(); ctx.setLineDash([])
    path(cur.avg); ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 2.75; ctx.stroke()
    ctx.restore()
  }

  const drawParts = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOXR, [0, MAXDEG], [0, YTOP], t_('degree', 'grado'), t_('squared error', 'error cuadrático'))
    ctx.save(); ctx.beginPath(); ctx.rect(BOXR.x0 - 6, BOXR.y0 - 6, BOXR.x1 - BOXR.x0 + 12, BOXR.y1 - BOXR.y0 + 12); ctx.clip()
    const line = (f: (s: typeof cur) => number, c: string, w: number) => {
      ctx.beginPath()
      sims.forEach((s, d) => { const y = sy(Math.min(f(s), YTOP * 1.02)); if (d) ctx.lineTo(sx(d), y); else ctx.moveTo(sx(d), y) })
      ctx.strokeStyle = c; ctx.lineWidth = w; ctx.stroke()
      dot(ctx, sx(deg), sy(Math.min(f(cur), YTOP * 1.02)), 5.5, c, t.panel)
    }
    line((s) => s.bias2, col('c2'), 2)
    line((s) => s.variance, col('c1'), 2)
    line((s) => s.bias2 + s.variance + NOISE ** 2, t.text, 2.5)
    ctx.restore()
  }

  const f = (v: number) => (v > 9.99 ? '> 10' : v.toFixed(3))
  return (
    <Figure wide caption={t_(
      `Left: ${SAMPLES} polynomials of the chosen degree, each fitted to its own sample of ${N} noisy points (blue), their average (orange) and the true curve (dashed). Right: bias squared, variance, and the expected error on a new point (their sum plus the noise) for every degree. Values above the top are drawn at the edge.`,
      `Izquierda: ${SAMPLES} polinomios del grado elegido, cada uno ajustado a su propia muestra de ${N} puntos con ruido (azul), su promedio (naranja) y la curva real (punteada). Derecha: el sesgo al cuadrado, la varianza y el error esperado en un punto nuevo (su suma más el ruido) para cada grado. Los valores que se salen por arriba se dibujan en el borde.`)}>
      <div className="lfig-controls">
        <Slider label={t_('Degree', 'Grado')} value={deg} min={0} max={MAXDEG} step={1} onChange={setDeg} />
      </div>
      <div className="lfig-row">
        <Plot w={324} h={270} draw={drawFits} deps={[deg, lang]} label={t_('Many fits of the same degree', 'Muchos ajustes del mismo grado')} />
        <Plot w={324} h={270} draw={drawParts} deps={[deg, lang]} label={t_('Bias, variance and total error by degree', 'Sesgo, varianza y error total por grado')} />
      </div>
      <div className="lfig-legend">
        <span><i style={{ background: col('c2') }} />{t_('bias²', 'sesgo²')}</span>
        <span><i style={{ background: col('c1') }} />{t_('variance', 'varianza')}</span>
        <span><i style={{ background: 'var(--text)' }} />{t_('expected error', 'error esperado')}</span>
      </div>
      <Readout items={[
        [t_('Bias²', 'Sesgo²'), f(cur.bias2)],
        [t_('Variance', 'Varianza'), f(cur.variance)],
        [t_('Noise', 'Ruido'), (NOISE ** 2).toFixed(3)],
        [t_('Expected error', 'Error esperado'), f(cur.bias2 + cur.variance + NOISE ** 2)],
      ]} />
    </Figure>
  )
}
