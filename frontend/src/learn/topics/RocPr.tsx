import { useMemo, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, dot, scale, xAxis } from '../figure'
import { tr, useLearnLang } from '../lang'
import { counts, curves, fprOf, pctOr, population, precisionOf, recallOf } from '../scores'

export function RocPr() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        Precision and recall depend on where the threshold is set. ROC and precision-recall curves show every threshold
        at once, so you can judge the model's scores before choosing one.
      </p>

      <h2>The ROC curve</h2>
      <p>
        For each possible threshold, compute two rates: the <em>true positive rate</em> (recall: the share of positives
        flagged) and the <em>false positive rate</em> (the share of negatives flagged by mistake). The ROC curve plots one
        against the other as the threshold goes from flagging nobody, at the bottom left, to flagging everybody, at the
        top right.
      </p>
      <p>
        A perfect model reaches the top left corner: every positive caught with no false alarms. A model that guesses at
        random follows the diagonal. The <em>area under the curve</em>, AUC, sums this up in one number between 0.5
        (random) and 1 (perfect). It also has a plain meaning: the AUC is the probability that a randomly chosen positive gets
        a higher score than a randomly chosen negative.
      </p>

      <RocFigure />

      <h2>The precision-recall curve</h2>
      <p>
        The second plot shows precision against recall for the same thresholds. Its baseline is not a diagonal but a
        flat line at the share of positives in the data, since that is the precision of flagging people at random. The
        summary number is <em>average precision</em>, AP, which is close to the area under this curve.
      </p>
      <p>
        Now switch to the rare disease, where only 5% are sick. The ROC curve barely changes, because both of its rates
        are computed within one class each. The precision-recall curve drops a lot: with 19 healthy people for every
        sick one, even a small false positive rate produces more false alarms than true cases. When positives are rare
        and false alarms have a cost, the precision-recall curve is the more honest of the two.
      </p>

      <h2>Choosing a threshold</h2>
      <p>
        The curves describe the model; the threshold is a decision about costs. Pick the point on the curve that fits
        the use: a minimum recall a screening must reach, a maximum number of false alarms a team can handle, or the
        lowest total cost if you can put a price on each kind of mistake. Choose it on the validation set, never on the
        test set.
      </p>

      <h2>In the lab</h2>
      <p>
        For classifiers that output probabilities, the Results tab draws the ROC curve with its AUC and the
        precision-recall curve with its AP, on the test set. With more than two classes there is one curve per class,
        each treating that class as positive and all the others as negative.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La precisión y la exhaustividad dependen de dónde se ponga el umbral. Las curvas ROC y de
        precisión-exhaustividad muestran todos los umbrales a la vez, así que puedes juzgar las calificaciones del modelo
        antes de elegir uno.
      </p>

      <h2>La curva ROC</h2>
      <p>
        Para cada umbral posible se calculan dos tasas: la <em>tasa de verdaderos positivos</em> (la exhaustividad: la
        parte de los positivos que se marcan) y la <em>tasa de falsos positivos</em> (la parte de los negativos que se
        marcan por error). La curva ROC grafica una contra la otra mientras el umbral va de no marcar a nadie, abajo a la
        izquierda, a marcar a todos, arriba a la derecha.
      </p>
      <p>
        Un modelo perfecto llega a la esquina de arriba a la izquierda: todos los positivos detectados sin falsas
        alarmas. Un modelo que adivina al azar sigue la diagonal. El <em>área bajo la curva</em>, AUC, lo resume en un
        número entre 0.5 (al azar) y 1 (perfecto). Tiene un significado muy claro: el AUC es la probabilidad de que un
        positivo elegido al azar tenga una calificación más alta que un negativo elegido al azar.
      </p>

      <RocFigure />

      <h2>La curva de precisión-exhaustividad</h2>
      <p>
        La segunda gráfica muestra la precisión contra la exhaustividad para los mismos umbrales. Su referencia no es una
        diagonal sino una línea plana a la altura de la proporción de positivos en los datos, porque esa es la precisión
        de marcar personas al azar. El número que la resume es la <em>precisión promedio</em>, AP, que se parece mucho
        al área bajo esta curva.
      </p>
      <p>
        Ahora cambia a la enfermedad rara, donde solo el 5% está enfermo. La curva ROC casi no cambia, porque cada una de
        sus tasas se calcula dentro de una sola clase. La curva de precisión-exhaustividad baja mucho: con 19 personas
        sanas por cada enferma, hasta una tasa chica de falsos positivos produce más falsas alarmas que casos reales.
        Cuando los positivos son raros y las falsas alarmas cuestan, la curva de precisión-exhaustividad es la más
        honesta de las dos.
      </p>

      <h2>Cómo elegir el umbral</h2>
      <p>
        Las curvas describen al modelo; el umbral es una decisión sobre costos. Elige el punto de la curva que se ajuste
        al uso: una exhaustividad mínima que debe alcanzar una detección, un máximo de falsas alarmas que un equipo puede
        atender, o el menor costo total si puedes ponerle precio a cada tipo de error. Elígelo con el conjunto de
        validación, nunca con el de prueba.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Para los clasificadores que dan probabilidades, la pestaña Results dibuja la curva ROC con su AUC y la curva de
        precisión-exhaustividad con su AP, en el conjunto de prueba. Con más de dos clases hay una curva por clase, cada
        una tratando a esa clase como positiva y a todas las demás como negativas.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const HB = { x0: 20, x1: 620, y0: 8, y1: 112 }
const BOX = { x0: 58, x1: 312, y0: 12, y1: 248 }
const BINS = 30

function RocFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [prev, setPrev] = useState(0.5)
  const [sep, setSep] = useState(2)
  const [th, setTh] = useState(0.5)
  const ps = useMemo(() => population(2000, prev, sep, 23), [prev, sep])
  const cv = useMemo(() => curves(ps), [ps])
  const c = counts(ps, th)
  const tpr = recallOf(c), fpr = fprOf(c), prec = precisionOf(c)

  const hist = useMemo(() => {
    const h = [Array(BINS).fill(0), Array(BINS).fill(0)]
    for (const p of ps) h[p.sick ? 1 : 0][Math.min(BINS - 1, Math.floor(p.score * BINS))]++
    // each class scaled to its own peak, so a rare class is still visible
    // a light [1, 2, 1] smoothing, so a class with few people does not look jagged
    return h.map((a) => {
      const sm = a.map((v, i) => ((a[i - 1] ?? v) + 2 * v + (a[i + 1] ?? v)) / 4)
      const m = Math.max(...sm, 1)
      return sm.map((v) => v / m)
    })
  }, [ps])

  const drawHist = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const sxh = xAxis(ctx, t, HB, [0, 1], t_('score from the model', 'calificación del modelo'))
    const sh = scale(0, 1, HB.y1, HB.y0 + 4)
    for (const k of [0, 1]) {
      ctx.beginPath(); ctx.moveTo(sxh(0), HB.y1)
      hist[k].forEach((v, i) => { ctx.lineTo(sxh((i + 0.5) / BINS), sh(v)) })
      ctx.lineTo(sxh(1), HB.y1); ctx.closePath()
      ctx.fillStyle = rgb(t.series[k], 0.28); ctx.fill()
      ctx.strokeStyle = rgb(t.series[k]); ctx.lineWidth = 1.75; ctx.stroke()
    }
    ctx.save(); ctx.globalAlpha = 0.07; ctx.fillStyle = t.text; ctx.fillRect(sxh(th), HB.y0, sxh(1) - sxh(th), HB.y1 - HB.y0); ctx.restore()
    ctx.beginPath(); ctx.moveTo(sxh(th), HB.y0); ctx.lineTo(sxh(th), HB.y1); ctx.strokeStyle = t.text; ctx.lineWidth = 2; ctx.stroke()
  }

  const curve = (ctx: CanvasRenderingContext2D, t: Theme, pts: [number, number][], sx: (v: number) => number, sy: (v: number) => number) => {
    ctx.beginPath()
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y))))
    ctx.strokeStyle = t.text; ctx.lineWidth = 2.25; ctx.stroke()
  }
  const drawRoc = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX, [0, 1], [0, 1], t_('false positive rate', 'tasa de falsos positivos'), t_('true positive rate', 'tasa de verdaderos positivos'))
    ctx.setLineDash([4, 4]); ctx.strokeStyle = t.muted; ctx.lineWidth = 1.25
    ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); ctx.lineTo(sx(1), sy(1)); ctx.stroke(); ctx.setLineDash([])
    curve(ctx, t, cv.roc, sx, sy)
    dot(ctx, sx(fpr), sy(tpr), 6, col('c3'), t.panel)
  }
  const drawPr = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX, [0, 1], [0, 1], t_('recall', 'exhaustividad'), t_('precision', 'precisión'))
    const base = cv.P / (cv.P + cv.N)
    ctx.setLineDash([4, 4]); ctx.strokeStyle = t.muted; ctx.lineWidth = 1.25
    ctx.beginPath(); ctx.moveTo(sx(0), sy(base)); ctx.lineTo(sx(1), sy(base)); ctx.stroke(); ctx.setLineDash([])
    curve(ctx, t, cv.pr, sx, sy)
    if (Number.isFinite(prec)) dot(ctx, sx(tpr), sy(prec), 6, col('c3'), t.panel)
  }

  const deps = [ps, th, lang]
  return (
    <Figure wide caption={t_(
      'Top: how the model scores the healthy (blue) and the sick (orange), each scaled to its own height. Everyone right of the threshold is flagged. Bottom: the ROC curve and the precision-recall curve over every threshold, with the current one marked in green. Dashed lines are what random guessing would give.',
      'Arriba: cómo califica el modelo a los sanos (azul) y a los enfermos (naranja), cada uno escalado a su propia altura. Todos a la derecha del umbral quedan marcados. Abajo: la curva ROC y la curva de precisión-exhaustividad para todos los umbrales, con el actual marcado en verde. Las líneas punteadas son lo que daría adivinar al azar.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('How common the positive class is', 'Qué tan común es la clase positiva')}>
          <button className={prev === 0.5 ? 'on' : ''} onClick={() => setPrev(0.5)}>{t_('Half are sick', 'Mitad enfermos')}</button>
          <button className={prev === 0.05 ? 'on' : ''} onClick={() => setPrev(0.05)}>{t_('5% are sick', '5% enfermos')}</button>
        </div>
        <Slider label={t_('How well the model separates', 'Qué tan bien separa el modelo')} value={sep} min={0} max={4} step={0.1} onChange={setSep} show={(v) => v.toFixed(1)} />
      </div>
      <div className="lfig-controls">
        <Slider label={t_('Threshold', 'Umbral')} value={th} min={0.02} max={0.98} step={0.01} onChange={setTh} show={(v) => v.toFixed(2)} />
      </div>
      <Plot w={640} h={150} draw={drawHist} deps={deps} label={t_('Score distributions of the two classes', 'Distribución de calificaciones de las dos clases')} />
      <div className="lfig-row">
        <Plot w={324} h={290} draw={drawRoc} deps={deps} label={t_('ROC curve', 'Curva ROC')} />
        <Plot w={324} h={290} draw={drawPr} deps={deps} label={t_('Precision-recall curve', 'Curva de precisión-exhaustividad')} />
      </div>
      <Readout items={[
        ['AUC', cv.auc.toFixed(3)],
        ['AP', cv.ap.toFixed(3)],
        [t_('Recall at the threshold', 'Exhaustividad en el umbral'), pctOr(tpr)],
        [t_('False positive rate', 'Tasa de falsos positivos'), pctOr(fpr)],
        [t_('Precision', 'Precisión'), pctOr(prec)],
      ]} />
    </Figure>
  )
}
