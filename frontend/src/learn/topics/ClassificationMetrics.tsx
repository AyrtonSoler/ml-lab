import { useMemo, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { accuracyOf, counts, f1Of, pctOr, population, precisionOf, recallOf } from '../scores'

export function ClassificationMetrics() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Frac = ({ name, num, den }: { name: string; num: string; den: string }) => (
  <math display="block">
    <mtext>{name}</mtext><mo>=</mo>
    <mfrac><mrow><mtext>{num}</mtext></mrow><mrow><mtext>{den}</mtext></mrow></mfrac>
  </math>
)
const F1 = () => (
  <math display="block">
    <msub><mi>F</mi><mn>1</mn></msub><mo>=</mo>
    <mfrac><mrow><mn>2</mn><mo>×</mo><mtext>precision</mtext><mo>×</mo><mtext>recall</mtext></mrow>
      <mrow><mtext>precision</mtext><mo>+</mo><mtext>recall</mtext></mrow></mfrac>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        A single number rarely says how good a classifier is. Accuracy, the share of predictions that are right, is the
        obvious one, and on unbalanced data it can be badly misleading.
      </p>

      <h2>When 98% accuracy is useless</h2>
      <p>
        Picture a screening test for a disease that 2% of people have. A “model” that declares everyone healthy is right
        about 98% of them, and it never finds a single sick person. Accuracy counts every right answer the same, so the
        large healthy group swamps the small group you actually care about.
      </p>
      <p>
        The fix is to look at the two kinds of mistake separately. With the sick as the <em>positive</em> class, each
        prediction is one of four things: a true positive (sick, flagged), a false positive (healthy, flagged), a false
        negative (sick, missed) or a true negative (healthy, not flagged).
      </p>

      <h2>Precision and recall</h2>
      <Frac name="precision" num="true positives" den="true positives + false positives" />
      <p>
        Precision asks: of the people the test flagged, how many are really sick? Low precision means many false alarms.
      </p>
      <Frac name="recall" num="true positives" den="true positives + false negatives" />
      <p>
        Recall asks: of the people who are sick, how many did the test catch? Low recall means many missed cases. It is
        also called sensitivity, or the true positive rate.
      </p>

      <ScreeningFigure />

      <p>
        Most classifiers output a score, and the label comes from comparing it with a threshold. Lower the threshold and
        the test flags more people: recall goes up, and so do false alarms, so precision usually drops. Raise it and the
        opposite happens. There is no setting that is best in general. A cancer screening wants high recall, because a
        missed case is far worse than an extra check. A spam filter wants high precision, because losing a real email is
        worse than seeing some spam.
      </p>

      <h2>F1 and other summaries</h2>
      <p>
        When you need one number that respects both, the F1 score is their harmonic mean:
      </p>
      <F1 />
      <p>
        The harmonic mean stays low if either one is low, so a test can't score well by maximizing one and ignoring the
        other. With more than two classes, precision, recall and F1 are computed for each class as if it were the
        positive one, then averaged. The <em>macro</em> average gives every class the same weight, so a rare class
        counts as much as a common one. <em>Balanced accuracy</em> is the average recall over the classes; on the
        everyone-is-healthy model above it is 50%, which is the honest score for a model that learned nothing.
      </p>

      <h2>In the lab</h2>
      <p>
        The Results tab of every classifier in <a href="#/experiment/classic">Classic ML</a> and
        <a href="#/experiment/nets"> Neural networks</a> lists accuracy, balanced accuracy, and the macro precision,
        recall and F1, for the training, validation and test sets side by side. If accuracy is much higher than
        balanced accuracy, the classes are unbalanced and the rare ones are being missed.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un solo número casi nunca dice qué tan bueno es un clasificador. La exactitud, la parte de las predicciones que
        son correctas, es la obvia, y con datos desbalanceados puede engañar mucho.
      </p>

      <h2>Cuando 98% de exactitud no sirve</h2>
      <p>
        Imagina una prueba de detección de una enfermedad que tiene el 2% de las personas. Un “modelo” que declara sanos
        a todos acierta con el 98% de ellos, y nunca encuentra a ninguna persona enferma. La exactitud cuenta igual cada
        acierto, así que el grupo grande de sanos tapa al grupo chico que de verdad importa.
      </p>
      <p>
        La solución es mirar por separado los dos tipos de error. Con los enfermos como la clase <em>positiva</em>, cada
        predicción es una de cuatro cosas: un verdadero positivo (enfermo, detectado), un falso positivo (sano, marcado
        como enfermo), un falso negativo (enfermo, no detectado) o un verdadero negativo (sano, no marcado).
      </p>

      <h2>Precisión y exhaustividad</h2>
      <Frac name="precisión" num="verdaderos positivos" den="verdaderos positivos + falsos positivos" />
      <p>
        La precisión pregunta: de las personas que la prueba marcó, ¿cuántas están enfermas de verdad? Una precisión baja
        significa muchas falsas alarmas.
      </p>
      <Frac name="exhaustividad" num="verdaderos positivos" den="verdaderos positivos + falsos negativos" />
      <p>
        La exhaustividad (recall) pregunta: de las personas enfermas, ¿a cuántas detectó la prueba? Una exhaustividad
        baja significa muchos casos que se escapan. También se le llama sensibilidad, o tasa de verdaderos positivos.
      </p>

      <ScreeningFigure />

      <p>
        La mayoría de los clasificadores dan una calificación, y la etiqueta sale de compararla con un umbral. Si bajas
        el umbral la prueba marca a más personas: la exhaustividad sube, y también las falsas alarmas, así que la
        precisión casi siempre baja. Si lo subes pasa lo contrario. No hay un ajuste que sea el mejor en general. Una
        detección de cáncer quiere exhaustividad alta, porque un caso que se escapa es mucho peor que un estudio de más.
        Un filtro de spam quiere precisión alta, porque perder un correo real es peor que ver algo de spam.
      </p>

      <h2>F1 y otros resúmenes</h2>
      <p>
        Cuando necesitas un solo número que respete a las dos, el F1 es su media armónica:
      </p>
      <F1 />
      <p>
        La media armónica se queda baja si cualquiera de las dos es baja, así que una prueba no puede calificar bien
        maximizando una e ignorando la otra. Con más de dos clases, la precisión, la exhaustividad y el F1 se calculan
        para cada clase como si fuera la positiva, y luego se promedian. El promedio <em>macro</em> le da el mismo peso a
        cada clase, así que una clase rara cuenta tanto como una común. La <em>exactitud balanceada</em> es el promedio de
        la exhaustividad de las clases; para el modelo de arriba que dice que todos están sanos da 50%, que es la
        calificación honesta para un modelo que no aprendió nada.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        La pestaña Results de cada clasificador en <a href="#/experiment/classic">Classic ML</a> y
        <a href="#/experiment/nets"> Neural networks</a> muestra la exactitud, la exactitud balanceada y la precisión,
        la exhaustividad y el F1 macro, para los conjuntos de entrenamiento, validación y prueba lado a lado. Si la
        exactitud es mucho más alta que la exactitud balanceada, las clases están desbalanceadas y las raras se están
        escapando.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: 1,000 people and a threshold */

const COLS = 40, ROWS = 25, CELL = 15

function ScreeningFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [prev, setPrev] = useState(0.02)
  const [th, setTh] = useState(0.5)
  const ps = useMemo(() => population(COLS * ROWS, prev, 2.6, 13), [prev])
  const c = counts(ps, th)

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    ps.forEach((p, i) => {
      const x = 20 + (i % COLS) * CELL, y = 8 + Math.floor(i / COLS) * CELL
      const flag = p.score >= th
      const hue = t.series[p.sick ? 1 : 0]
      ctx.beginPath(); ctx.roundRect(x + 1.5, y + 1.5, CELL - 3, CELL - 3, 2.5)
      if (flag) { ctx.fillStyle = rgb(hue); ctx.fill() }
      else if (p.sick) { ctx.strokeStyle = rgb(hue); ctx.lineWidth = 2; ctx.stroke() }
      else { ctx.fillStyle = rgb(hue, 0.16); ctx.fill() }
    })
  }

  return (
    <Figure caption={t_(
      'Each square is one of 1,000 people. Solid squares are the ones the test flags as sick. Orange means really sick, so a solid orange square is a case caught, an orange outline a case missed, and a solid blue square a false alarm.',
      'Cada cuadro es una de 1,000 personas. Los cuadros rellenos son los que la prueba marca como enfermos. Naranja significa enfermo de verdad, así que un cuadro naranja relleno es un caso detectado, un contorno naranja un caso que se escapó, y un cuadro azul relleno una falsa alarma.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('How common the disease is', 'Qué tan común es la enfermedad')}>
          <button className={prev === 0.02 ? 'on' : ''} onClick={() => setPrev(0.02)}>{t_('2% are sick', '2% enfermos')}</button>
          <button className={prev === 0.3 ? 'on' : ''} onClick={() => setPrev(0.3)}>{t_('30% are sick', '30% enfermos')}</button>
        </div>
        <Slider label={t_('Threshold', 'Umbral')} value={th} min={0.05} max={1} step={0.01} onChange={setTh}
          show={(v) => (v >= 1 ? t_('flag nobody', 'no marca a nadie') : v.toFixed(2))} />
      </div>
      <Plot w={640} h={392} draw={draw} deps={[ps, th, lang]} label={t_('A grid of 1,000 people and what the test says about each', 'Una cuadrícula de 1,000 personas y lo que dice la prueba de cada una')} />
      <div className="lfig-legend">
        <span><i className="sq" style={{ background: col('c2') }} />{t_('caught', 'detectado')} {c.tp}</span>
        <span><i className="sq ring" style={{ borderColor: col('c2') }} />{t_('missed', 'se escapó')} {c.fn}</span>
        <span><i className="sq" style={{ background: col('c1') }} />{t_('false alarm', 'falsa alarma')} {c.fp}</span>
        <span><i className="sq faint" style={{ background: col('c1') }} />{t_('healthy, not flagged', 'sano, no marcado')} {c.tn}</span>
      </div>
      <Readout items={[
        [t_('Accuracy', 'Exactitud'), pctOr(accuracyOf(c))],
        [t_('Precision', 'Precisión'), pctOr(precisionOf(c), t_('nobody flagged', 'nadie marcado'))],
        [t_('Recall', 'Exhaustividad'), pctOr(recallOf(c))],
        ['F1', pctOr(f1Of(c))],
      ]} />
    </Figure>
  )
}
