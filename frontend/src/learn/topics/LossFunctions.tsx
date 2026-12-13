import { useRef, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, dot, scale } from '../figure'
import { tr, useLearnLang } from '../lang'

export function LossFunctions() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Mse = () => (
  <math display="block">
    <mtext>MSE</mtext><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac><mo>∑</mo>
    <msup><mrow><mo>(</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup>
    <mspace width="2.5em" />
    <mtext>MAE</mtext><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac><mo>∑</mo>
    <mo>|</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo>|</mo>
  </math>
)
const CrossEntropy = () => (
  <math display="block">
    <mtext>loss</mtext><mo>=</mo><mo>−</mo><mi>ln</mi><mo>⁡</mo><msub><mi>p</mi><mtext>correct</mtext></msub>
  </math>
)
const CrossEntropyEs = () => (
  <math display="block">
    <mtext>pérdida</mtext><mo>=</mo><mo>−</mo><mi>ln</mi><mo>⁡</mo><msub><mi>p</mi><mtext>correcta</mtext></msub>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        The loss is the single number training tries to make small. Choosing it is choosing what counts as a mistake
        and how much each mistake costs, and different choices lead to different models from the same data.
      </p>

      <h2>For numbers: squared or absolute</h2>
      <p>
        The two most common losses for regression compare each prediction <i>ŷ</i> with the true value <i>y</i>:
      </p>
      <Mse />
      <p>
        Mean squared error (MSE) squares each miss; mean absolute error (MAE) takes its size. The difference looks small
        but it changes what the model aims for. The clearest way to see it is the simplest model there is, one that
        predicts the same number <i>c</i> for every row.
      </p>

      <MeanMedianFigure />

      <p>
        The best constant under squared error is the <em>mean</em> of the values. Under absolute error it is the
        <em> median</em>, the middle value. Drag the last delivery out to two hours: the mean follows it, because a miss
        of 90 minutes squared outweighs everything else, while the median stays where most deliveries are. The same
        happens with full models. MSE pulls a regression line toward outliers, and MAE mostly ignores them.
      </p>
      <p>
        Which one is right depends on the cost of the errors. If a few large errors are much worse than many small
        ones, as with a bridge's load, squared error matches that. If outliers are mostly bad data, absolute error is
        safer. The <em>Huber</em> loss is a compromise: squared for small misses and absolute for large ones.
      </p>

      <h2>For classes: cross-entropy</h2>
      <p>
        A classifier usually outputs a probability for each class. Counting mistakes (the error rate) is a poor loss
        for training: it only changes when a prediction flips from one class to another, so it gives no signal about
        which direction to move the weights. Instead classifiers are trained with <em>cross-entropy</em>, which only
        looks at the probability given to the correct class:
      </p>
      <CrossEntropy />

      <CrossEntropyFigure />

      <p>
        Giving the right class a probability of 0.9 costs about 0.1. Giving it 0.5 costs 0.69. Giving it 0.01, being
        confident and wrong, costs 4.6, and the cost has no upper limit. Squared error on the same probability never
        costs more than 1, so it barely distinguishes a hesitant mistake from a confident one. Cross-entropy pushes the
        model hard away from confident mistakes, which is why it trains classifiers faster and is the default
        almost everywhere. You will also see it called log loss or negative log-likelihood.
      </p>

      <h2>The loss is not the score you report</h2>
      <p>
        The loss has to be smooth so that gradient descent can follow it. The number you care about may not be:
        accuracy, the share of correct answers, jumps in steps. So a model is trained on cross-entropy and reported by
        accuracy, or trained on MSE and reported by <i>R</i>² or the average error in the target's own units. It is
        normal for the two to move a little differently from epoch to epoch.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/nets">Neural networks</a>, the training settings include the loss. Classification
        networks use cross-entropy, regression networks use MSE by default and also offer MAE and Huber.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La pérdida es el número que el entrenamiento intenta hacer chico. Elegirla es elegir qué cuenta como error y
        cuánto cuesta cada error, y elecciones distintas dan modelos distintos con los mismos datos.
      </p>

      <h2>Para números: al cuadrado o absoluto</h2>
      <p>
        Las dos pérdidas más comunes en regresión comparan cada predicción <i>ŷ</i> con el valor real <i>y</i>:
      </p>
      <Mse />
      <p>
        El error cuadrático medio (MSE) eleva al cuadrado cada error; el error absoluto medio (MAE) toma su tamaño. La
        diferencia parece chica, pero cambia a qué apunta el modelo. La forma más clara de verlo es con el modelo más
        sencillo que existe, uno que predice el mismo número <i>c</i> para todas las filas.
      </p>

      <MeanMedianFigure />

      <p>
        La mejor constante con error al cuadrado es la <em>media</em> de los valores. Con error absoluto es la
        <em> mediana</em>, el valor de en medio. Arrastra la última entrega hasta dos horas: la media la sigue, porque
        un error de 90 minutos al cuadrado pesa más que todo lo demás, mientras que la mediana se queda donde están la
        mayoría de las entregas. Con modelos completos pasa lo mismo. El MSE jala una recta de regresión hacia los
        valores atípicos, y el MAE casi no les hace caso.
      </p>
      <p>
        Cuál conviene depende de lo que cuesta cada error. Si unos pocos errores grandes son mucho peores que muchos
        chicos, como con la carga de un puente, el error al cuadrado refleja eso. Si los valores atípicos son sobre todo
        datos malos, el error absoluto es más seguro. La pérdida <em>Huber</em> es un punto medio: al cuadrado para los
        errores chicos y absoluta para los grandes.
      </p>

      <h2>Para clases: entropía cruzada</h2>
      <p>
        Un clasificador normalmente da una probabilidad para cada clase. Contar errores (la tasa de error) es una mala
        pérdida para entrenar: solo cambia cuando una predicción pasa de una clase a otra, así que no indica hacia dónde
        mover los pesos. Por eso los clasificadores se entrenan con <em>entropía cruzada</em> (cross-entropy), que solo
        mira la probabilidad que se le dio a la clase correcta:
      </p>
      <CrossEntropyEs />

      <CrossEntropyFigure />

      <p>
        Darle 0.9 de probabilidad a la clase correcta cuesta cerca de 0.1. Darle 0.5 cuesta 0.69. Darle 0.01, es decir,
        equivocarse muy seguro, cuesta 4.6, y el costo no tiene tope. El error al cuadrado sobre la misma probabilidad
        nunca cuesta más de 1, así que casi no distingue un error con duda de uno con seguridad. La entropía cruzada
        empuja con fuerza al modelo lejos de los errores seguros, y por eso entrena más rápido a los clasificadores y es
        la opción por defecto casi en todos lados. También la vas a ver como log loss o log-verosimilitud negativa.
      </p>

      <h2>La pérdida no es la calificación que reportas</h2>
      <p>
        La pérdida tiene que ser suave para que el descenso de gradiente la pueda seguir. El número que te importa puede
        no serlo: la exactitud, la proporción de respuestas correctas, cambia a saltos. Así que un modelo se entrena con
        entropía cruzada y se reporta con exactitud, o se entrena con MSE y se reporta con <i>R</i>² o con el error
        promedio en las unidades del objetivo. Es normal que los dos se muevan un poco distinto de una época a otra.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/nets">Neural networks</a>, la configuración de entrenamiento incluye la pérdida. Las
        redes de clasificación usan entropía cruzada, y las de regresión usan MSE por defecto y también ofrecen MAE y
        Huber.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure 1: mean against median */

const TIMES = [21, 24, 25, 27, 28, 30, 31, 34, 38]
const TR: [number, number] = [0, 130]
const BOX1 = { x0: 30, x1: 620, y0: 104, y1: 262 }

function MeanMedianFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [vals, setVals] = useState(TIMES)
  const drag = useRef<number | null>(null)
  const sx = scale(TR[0], TR[1], BOX1.x0, BOX1.x1)
  const LINE_Y = 48
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length
  const median = [...vals].sort((a, b) => a - b)[Math.floor(vals.length / 2)]

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    // the values on a line
    ctx.strokeStyle = t.axis; ctx.lineWidth = 1
    ctx.beginPath(); ctx.moveTo(BOX1.x0, LINE_Y); ctx.lineTo(BOX1.x1, LINE_Y); ctx.stroke()
    ctx.font = '12px system-ui, sans-serif'; ctx.fillStyle = t.muted; ctx.textAlign = 'center'
    for (let v = 0; v <= 120; v += 20) { ctx.fillText(String(v), sx(v), LINE_Y + 22); ctx.beginPath(); ctx.moveTo(sx(v), LINE_Y - 3); ctx.lineTo(sx(v), LINE_Y + 3); ctx.stroke() }
    ctx.fillStyle = t.text; ctx.font = '13px system-ui, sans-serif'
    ctx.fillText(t_('minutes per delivery', 'minutos por entrega'), (BOX1.x0 + BOX1.x1) / 2, LINE_Y + 40)
    // the loss of each constant c, each curve scaled to the same height
    const cs = Array.from({ length: 261 }, (_, i) => TR[0] + ((TR[1] - TR[0]) * i) / 260)
    const sq = cs.map((c) => vals.reduce((s, v) => s + (c - v) ** 2, 0) / vals.length)
    const ab = cs.map((c) => vals.reduce((s, v) => s + Math.abs(c - v), 0) / vals.length)
    const h = BOX1.y1 - BOX1.y0
    const curve = (ys: number[], c: string) => {
      const lo = Math.min(...ys), hi = Math.max(...ys)
      ctx.beginPath()
      ys.forEach((y, i) => { const py = BOX1.y1 - ((y - lo) / (hi - lo)) * h; if (i === 0) ctx.moveTo(sx(cs[i]), py); else ctx.lineTo(sx(cs[i]), py) })
      ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.stroke()
    }
    ctx.strokeStyle = t.grid; ctx.beginPath(); ctx.moveTo(BOX1.x0, BOX1.y1); ctx.lineTo(BOX1.x1, BOX1.y1); ctx.stroke()
    curve(sq, rgb(t.series[0])); curve(ab, rgb(t.series[1]))
    for (const [v, c] of [[mean, t.series[0]], [median, t.series[1]]] as const) {
      ctx.setLineDash([4, 4]); ctx.strokeStyle = rgb(c, 0.9); ctx.lineWidth = 1.5
      ctx.beginPath(); ctx.moveTo(sx(v), LINE_Y + 6); ctx.lineTo(sx(v), BOX1.y1); ctx.stroke(); ctx.setLineDash([])
      dot(ctx, sx(v), BOX1.y1, 5, rgb(c), t.panel)
    }
    vals.forEach((v, i) => dot(ctx, sx(v), LINE_Y, drag.current === i ? 7.5 : 6, t.text, t.panel))
  }

  return (
    <Figure caption={t_(
      'Top: nine delivery times. Drag any of them. Bottom: how bad each constant guess c would be, under squared error (blue) and absolute error (orange). Each curve is scaled to the same height, since only where it bottoms out matters here. The dashed lines mark the best guess for each.',
      'Arriba: nueve tiempos de entrega. Arrastra cualquiera. Abajo: qué tan mala sería cada suposición constante c, con error al cuadrado (azul) y con error absoluto (naranja). Cada curva está escalada a la misma altura, porque aquí solo importa dónde toca fondo. Las líneas punteadas marcan la mejor suposición de cada una.')}>
      <Plot w={640} h={280} draw={draw} deps={[vals, lang]}
        label={t_('Delivery times on a line, with the squared and absolute loss of every constant guess', 'Tiempos de entrega en una recta, con la pérdida al cuadrado y absoluta de cada suposición constante')}
        onPointer={(px, py, kind) => {
          if (kind === 'down') {
            let best = -1, d = 16
            vals.forEach((v, i) => { const e = Math.hypot(sx(v) - px, LINE_Y - py); if (e < d) { d = e; best = i } })
            drag.current = best >= 0 ? best : null
          } else if (kind === 'move' && drag.current !== null) {
            const i = drag.current, v = Math.round(Math.min(125, Math.max(5, sx.inv(px))))
            setVals((vs) => vs.map((x, k) => (k === i ? v : x)))
          } else if (kind === 'up') drag.current = null
        }} />
      <div className="lfig-controls">
        <button onClick={() => setVals(TIMES)}>{t_('Reset', 'Reiniciar')}</button>
        <button onClick={() => setVals([...TIMES.slice(0, -1), 120])}>{t_('One very late delivery', 'Una entrega muy tarde')}</button>
        <Readout items={[
          [t_('Best under squared error: the mean', 'Mejor con error al cuadrado: la media'), `${mean.toFixed(1)} min`],
          [t_('Best under absolute error: the median', 'Mejor con error absoluto: la mediana'), `${median} min`],
        ]} />
      </div>
    </Figure>
  )
}

/* ------------------------------------------------------------ figure 2: cross-entropy */

const BOX2 = { x0: 56, x1: 624, y0: 12, y1: 232 }

function CrossEntropyFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [p, setP] = useState(0.7)
  const ce = -Math.log(p), sq = (1 - p) ** 2

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX2, [0, 1], [0, 5], t_('probability given to the correct class', 'probabilidad que se le da a la clase correcta'), t_('loss', 'pérdida'))
    ctx.save(); ctx.beginPath(); ctx.rect(BOX2.x0, BOX2.y0, BOX2.x1 - BOX2.x0, BOX2.y1 - BOX2.y0); ctx.clip()
    const plotF = (f: (q: number) => number, c: string) => {
      ctx.beginPath()
      for (let i = 1; i <= 400; i++) { const q = i / 400; const y = sy(Math.min(6, f(q))); if (i === 1) ctx.moveTo(sx(q), y); else ctx.lineTo(sx(q), y) }
      ctx.strokeStyle = c; ctx.lineWidth = 2.25; ctx.stroke()
    }
    plotF((q) => -Math.log(q), rgb(t.series[0]))
    plotF((q) => (1 - q) ** 2, rgb(t.series[1]))
    ctx.setLineDash([4, 4]); ctx.strokeStyle = t.axis; ctx.lineWidth = 1
    ctx.beginPath(); ctx.moveTo(sx(p), BOX2.y0); ctx.lineTo(sx(p), BOX2.y1); ctx.stroke(); ctx.setLineDash([])
    dot(ctx, sx(p), sy(Math.min(5, ce)), 6, rgb(t.series[0]), t.panel)
    dot(ctx, sx(p), sy(sq), 6, rgb(t.series[1]), t.panel)
    ctx.restore()
  }

  return (
    <Figure caption={t_(
      'Move the slider to change how much probability the model gives to the right answer. Blue is cross-entropy, orange is squared error on the same probability. Toward the left, the model is confidently wrong.',
      'Mueve el control para cambiar cuánta probabilidad le da el modelo a la respuesta correcta. Azul es la entropía cruzada, naranja es el error al cuadrado sobre la misma probabilidad. Hacia la izquierda, el modelo se equivoca con seguridad.')}>
      <div className="lfig-controls">
        <Slider label={t_('Probability of the correct class', 'Probabilidad de la clase correcta')} value={p} min={0.01} max={0.99} step={0.01} onChange={setP} show={(v) => v.toFixed(2)} />
      </div>
      <Plot w={640} h={270} draw={draw} deps={[p, lang]} label={t_('Cross-entropy and squared error against the probability of the correct class', 'Entropía cruzada y error al cuadrado contra la probabilidad de la clase correcta')} />
      <div className="lfig-legend">
        <span><i style={{ background: col('c1') }} />{t_('cross-entropy', 'entropía cruzada')}</span>
        <span><i style={{ background: col('c2') }} />{t_('squared error', 'error al cuadrado')}</span>
      </div>
      <Readout items={[
        [t_('Cross-entropy', 'Entropía cruzada'), ce.toFixed(2)],
        [t_('Squared error', 'Error al cuadrado'), sq.toFixed(2)],
      ]} />
    </Figure>
  )
}
