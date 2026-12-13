import { useEffect, useRef, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, dot, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'

export function LogisticRegression() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Sigmoid = () => (
  <math display="block">
    <mi>p</mi><mo>=</mo><mi>σ</mi><mo>(</mo><mi>w</mi><mi>x</mi><mo>+</mo><mi>b</mi><mo>)</mo>
    <mspace width="2.5em" />
    <mi>σ</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>=</mo>
    <mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><msup><mi>e</mi><mrow><mo>−</mo><mi>z</mi></mrow></msup></mrow></mfrac>
  </math>
)
const Softmax = () => (
  <math display="block">
    <msub><mi>p</mi><mi>k</mi></msub><mo>=</mo>
    <mfrac><msup><mi>e</mi><msub><mi>z</mi><mi>k</mi></msub></msup><mrow><msub><mo>∑</mo><mi>j</mi></msub><msup><mi>e</mi><msub><mi>z</mi><mi>j</mi></msub></msup></mrow></mfrac>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Despite its name, logistic regression is a classifier. It takes the same weighted sum as linear regression and
        squeezes it into a probability between 0 and 1.
      </p>

      <h2>Why not a straight line</h2>
      <p>
        Suppose the label is 1 for students who passed and 0 for those who failed. A straight line fitted to those 0s
        and 1s predicts values like 1.4 or −0.3 for students far from the middle, which are not probabilities. Worse,
        a few students who studied a lot pull the line flatter and move the point where it crosses 0.5, even though
        they were never in doubt.
      </p>

      <h2>The S-shaped curve</h2>
      <p>
        Logistic regression passes the weighted sum <i>z</i> through the <em>sigmoid</em> function <i>σ</i>:
      </p>
      <Sigmoid />
      <p>
        Large positive <i>z</i> gives a probability close to 1, large negative close to 0, and <i>z</i> = 0 gives
        exactly 0.5. The weight <i>w</i> sets how steep the step from 0 to 1 is, and together with <i>b</i> it sets
        where the step happens. The model predicts class 1 wherever <i>p</i> is above 0.5. The point where
        <i> p</i> = 0.5 is the <em>decision boundary</em>.
      </p>

      <LogisticFigure />

      <p>
        Press <b>Train</b> and gradient descent adjusts both numbers to lower the cross-entropy. Notice that it keeps
        the curve soft where passing and failing students overlap. Making it steeper there would make the few students
        on the wrong side cost a lot, because the model would be confidently wrong about them.
      </p>

      <h2>Training</h2>
      <p>
        The loss is cross-entropy, the one from the topic on loss functions. Unlike least squares, there is no formula
        that gives the best weights directly, so they are found iteratively, with gradient descent or with faster
        methods built on the same idea. The loss has a single valley, though, so wherever you start you end up at the
        same answer.
      </p>
      <p>
        If the two classes can be separated perfectly, the loss keeps shrinking as the curve gets steeper, and the
        weights grow without limit. Regularization stops that. In scikit-learn it is on by default, and its setting
        <code> C</code> controls how strong it is: a smaller <code>C</code> means a stronger pull toward small weights.
      </p>

      <h2>More features, more classes</h2>
      <p>
        With two features, <i>z</i> = <i>w</i>₁<i>x</i>₁ + <i>w</i>₂<i>x</i>₂ + <i>b</i>, and the points where
        <i> z</i> = 0 form a straight line across the plane. With more features they form a flat surface. That is the
        main limit of the model: it can only separate classes with a straight cut. Curved boundaries need curved
        features, or a different model.
      </p>
      <p>
        For more than two classes the model computes one <i>z</i> per class and turns them into probabilities that add
        up to 1 with the <em>softmax</em> function:
      </p>
      <Softmax />
      <p>
        The last layer of almost every neural network classifier in this lab is exactly this: a weighted sum per class,
        followed by softmax, trained with cross-entropy.
      </p>

      <h2>In the lab</h2>
      <p>
        The <a href="#/play/boundaries">Boundaries</a> page in Playground trains logistic regression next to other
        models on the same 2D points, so you can see its straight boundary against the curves of the others. In
        <a href="#/experiment/classic"> Classic ML</a> its Results include the probabilities, the confusion matrix and
        the ROC curve.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Aunque se llama regresión, la regresión logística es un clasificador. Toma la misma suma con pesos que la
        regresión lineal y la aprieta hasta volverla una probabilidad entre 0 y 1.
      </p>

      <h2>Por qué no una recta</h2>
      <p>
        Supón que la etiqueta es 1 para los alumnos que aprobaron y 0 para los que reprobaron. Una recta ajustada a esos
        ceros y unos predice valores como 1.4 o −0.3 para alumnos lejos del centro, y eso no son probabilidades. Peor
        aún, unos cuantos alumnos que estudiaron mucho aplanan la recta y mueven el punto donde cruza 0.5, aunque nunca
        hubo duda sobre ellos.
      </p>

      <h2>La curva en forma de S</h2>
      <p>
        La regresión logística pasa la suma con pesos <i>z</i> por la función <em>sigmoide</em> <i>σ</i>:
      </p>
      <Sigmoid />
      <p>
        Un <i>z</i> grande y positivo da una probabilidad cercana a 1, uno grande y negativo cercana a 0, y <i>z</i> = 0
        da exactamente 0.5. El peso <i>w</i> define qué tan empinado es el paso de 0 a 1, y junto con <i>b</i> define
        dónde ocurre. El modelo predice la clase 1 donde <i>p</i> es mayor que 0.5. El punto donde <i>p</i> = 0.5 es la
        <em> frontera de decisión</em>.
      </p>

      <LogisticFigure />

      <p>
        Presiona <b>Entrenar</b> y el descenso de gradiente ajusta los dos números para bajar la entropía cruzada. Fíjate
        que deja la curva suave donde se mezclan los que aprobaron y los que reprobaron. Hacerla más empinada ahí haría
        que los pocos alumnos del lado equivocado costaran mucho, porque el modelo se equivocaría con ellos muy seguro.
      </p>

      <h2>El entrenamiento</h2>
      <p>
        La pérdida es la entropía cruzada, la del tema de funciones de pérdida. A diferencia de los mínimos cuadrados, no
        hay una fórmula que dé directamente los mejores pesos, así que se buscan por pasos, con descenso de gradiente o
        con métodos más rápidos basados en la misma idea. Eso sí, la pérdida tiene un solo valle, así que empieces donde
        empieces llegas a la misma respuesta.
      </p>
      <p>
        Si las dos clases se pueden separar perfecto, la pérdida sigue bajando mientras la curva se vuelve más empinada,
        y los pesos crecen sin límite. La regularización lo evita. En scikit-learn viene activada, y su ajuste
        <code> C</code> controla qué tan fuerte es: un <code>C</code> más chico jala con más fuerza hacia pesos chicos.
      </p>

      <h2>Más variables, más clases</h2>
      <p>
        Con dos variables, <i>z</i> = <i>w</i>₁<i>x</i>₁ + <i>w</i>₂<i>x</i>₂ + <i>b</i>, y los puntos donde
        <i> z</i> = 0 forman una recta que cruza el plano. Con más variables forman una superficie plana. Ese es el
        límite principal del modelo: solo puede separar clases con un corte recto. Las fronteras curvas necesitan
        variables curvas, u otro modelo.
      </p>
      <p>
        Para más de dos clases el modelo calcula un <i>z</i> por clase y los convierte en probabilidades que suman 1 con
        la función <em>softmax</em>:
      </p>
      <Softmax />
      <p>
        La última capa de casi todas las redes neuronales que clasifican en este laboratorio es exactamente esto: una
        suma con pesos por clase, seguida de softmax, entrenada con entropía cruzada.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        La página <a href="#/play/boundaries">Boundaries</a> de Playground entrena regresión logística junto a otros
        modelos con los mismos puntos 2D, así que puedes ver su frontera recta contra las curvas de los demás. En
        <a href="#/experiment/classic"> Classic ML</a>, sus resultados incluyen las probabilidades, la matriz de
        confusión y la curva ROC.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: an S-curve over pass / fail */

const STUDENTS: [number, 0 | 1][] = (() => {
  const r = mulberry32(5)
  return Array.from({ length: 26 }, () => {
    const h = 0.3 + r() * 9.4
    return [h, r() < 1 / (1 + Math.exp(-1.3 * (h - 4.8))) ? 1 : 0] as [number, 0 | 1]
  })
})()
const MID = 5
const sig = (z: number) => 1 / (1 + Math.exp(-z))
/** The model as steepness w and threshold t: p = σ(w (x − t)), so b = −w t. */
function stats(w: number, t: number) {
  let ce = 0, ok = 0
  for (const [x, y] of STUDENTS) {
    const p = Math.min(1 - 1e-9, Math.max(1e-9, sig(w * (x - t))))
    ce -= y ? Math.log(p) : Math.log(1 - p)
    if ((p > 0.5 ? 1 : 0) === y) ok++
  }
  return { ce: ce / STUDENTS.length, acc: ok / STUDENTS.length }
}
const BOX = { x0: 56, x1: 624, y0: 14, y1: 250 }

function LogisticFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [w, setW] = useState(0.4)
  const [th, setTh] = useState(7.5)
  const [running, setRunning] = useState(false)

  const cur = useRef({ w, th })
  cur.current = { w, th }
  useEffect(() => {
    if (!running) return
    let steps = 0
    const id = setInterval(() => {
      const { w: w0, th: t0 } = cur.current
      const c = w0 * (MID - t0)
      let gw = 0, gc = 0
      for (const [x, y] of STUDENTS) { const e = sig(w0 * (x - MID) + c) - y; gw += e * (x - MID); gc += e }
      gw /= STUDENTS.length; gc /= STUDENTS.length
      const w1 = w0 - 0.25 * gw, c1 = c - 1.2 * gc
      setW(w1)
      if (Math.abs(w1) > 1e-3) setTh(MID - c1 / w1)
      if (++steps > 400 || Math.hypot(gw, gc) < 1e-4) setRunning(false)
    }, 30)
    return () => clearInterval(id)
  }, [running])

  const s = stats(w, th)
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX, [0, 10], [-0.1, 1.1], t_('hours studied', 'horas de estudio'), t_('probability of passing', 'probabilidad de aprobar'))
    ctx.save(); ctx.beginPath(); ctx.rect(BOX.x0, BOX.y0, BOX.x1 - BOX.x0, BOX.y1 - BOX.y0); ctx.clip()
    // shading: the side predicted as "pass"
    const bx = sx(Math.min(10, Math.max(0, th)))
    ctx.fillStyle = rgb(t.series[2], 0.08)
    if (w >= 0) ctx.fillRect(bx, BOX.y0, BOX.x1 - bx, BOX.y1 - BOX.y0); else ctx.fillRect(BOX.x0, BOX.y0, bx - BOX.x0, BOX.y1 - BOX.y0)
    ctx.setLineDash([5, 4]); ctx.strokeStyle = t.axis; ctx.lineWidth = 1.25
    ctx.beginPath(); ctx.moveTo(bx, BOX.y0); ctx.lineTo(bx, BOX.y1); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(BOX.x0, sy(0.5)); ctx.lineTo(BOX.x1, sy(0.5)); ctx.stroke(); ctx.setLineDash([])
    ctx.beginPath()
    for (let i = 0; i <= 300; i++) { const x = (10 * i) / 300; const y = sy(sig(w * (x - th))); if (i === 0) ctx.moveTo(sx(x), y); else ctx.lineTo(sx(x), y) }
    ctx.strokeStyle = t.text; ctx.lineWidth = 2.5; ctx.stroke()
    STUDENTS.forEach(([x, y], i) => {
      const jitter = ((i * 37) % 7) * 0.012 * (y ? -1 : 1)
      const wrong = (sig(w * (x - th)) > 0.5 ? 1 : 0) !== y
      dot(ctx, sx(x), sy(y + jitter), 5.5, rgb(t.series[y ? 2 : 7]), wrong ? t.text : t.panel)
    })
    ctx.restore()
  }

  return (
    <Figure caption={t_(
      'Each dot is a student: green passed (top), red failed (bottom). The curve is the probability the model gives of passing; the shaded side is where it predicts a pass. Dots with a light ring are predicted wrong. Set the curve by hand, or press Train.',
      'Cada punto es un alumno: verde aprobó (arriba), rojo reprobó (abajo). La curva es la probabilidad de aprobar que da el modelo; el lado sombreado es donde predice que aprueba. Los puntos con un anillo claro están mal predichos. Ajusta la curva a mano, o presiona Entrenar.')}>
      <div className="lfig-controls">
        <Slider label={t_('Steepness w', 'Pendiente w')} value={w} min={-1} max={4} step={0.05} onChange={(v) => { setRunning(false); setW(v) }} show={(v) => v.toFixed(2)} />
        <Slider label={t_('Boundary, in hours', 'Frontera, en horas')} value={th} min={0} max={10} step={0.05} onChange={(v) => { setRunning(false); setTh(v) }} show={(v) => v.toFixed(2)} />
      </div>
      <Plot w={640} h={290} draw={draw} deps={[w, th, lang]} label={t_('Pass or fail against hours studied, with a logistic curve', 'Aprobó o reprobó contra horas de estudio, con una curva logística')} />
      <div className="lfig-controls">
        <button className="primary" onClick={() => setRunning((r) => !r)}>{running ? t_('Pause', 'Pausa') : t_('Train', 'Entrenar')}</button>
        <button onClick={() => { setRunning(false); setW(0.4); setTh(7.5) }}>{t_('Reset', 'Reiniciar')}</button>
        <Readout items={[
          [t_('Cross-entropy', 'Entropía cruzada'), s.ce.toFixed(3)],
          [t_('Right', 'Aciertos'), `${Math.round(s.acc * STUDENTS.length)} ${t_('of', 'de')} ${STUDENTS.length}`],
          [t_('As w x + b', 'Como w x + b'), `w = ${w.toFixed(2)}, b = ${(-w * th).toFixed(2)}`],
        ]} />
      </div>
    </Figure>
  )
}
