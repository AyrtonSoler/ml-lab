import { useEffect, useRef, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, dot, gauss, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'

export function WhatAModelLearns() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A model is a formula with some numbers left blank. Learning means filling in those numbers from examples, so
        that the formula gives good answers on examples it has not seen yet.
      </p>

      <h2>A formula with blanks</h2>
      <p>
        Say you want to guess a student's exam score from the hours they studied. A simple guess is a straight line:
      </p>
      <math display="block">
        <mtext>score</mtext><mo>=</mo><mi>w</mi><mo>×</mo><mtext>hours</mtext><mo>+</mo><mi>b</mi>
      </math>
      <p>
        <i>w</i> is how many points one more hour of study adds, and <i>b</i> is the score of someone who did not
        study at all. Before learning, nobody knows either number. They are the model's <em>parameters</em>. Here
        there are two. A network that reads handwritten digits has tens of thousands, and a large language model has
        billions, but the job is the same: find values that make the predictions match the examples.
      </p>

      <FitByHand />

      <p>
        To say which line is better you need a single number that measures how wrong it is. The figure uses the
        average of the squared misses. Squaring makes every miss positive and punishes big misses more than small
        ones. That number is the <em>loss</em>, and training means making it as small as possible. For a line there
        is an exact formula for the best values. For most models there isn't, and they get there step by step with
        gradient descent.
      </p>

      <h2>What you choose and what it learns</h2>
      <p>
        Some decisions are yours, not the model's: that the formula is a straight line and not a curve, how many layers
        a network has, how big each training step is. Those are <em>hyperparameters</em>. Training never changes them.
        You pick them, train, look at the result and maybe pick again. Most of the forms in this lab are
        hyperparameters.
      </p>

      <h2>Three ways to learn</h2>
      <table className="ltable">
        <thead><tr><th>Kind</th><th>What the examples contain</th><th>Example in the lab</th></tr></thead>
        <tbody>
          <tr><td>Supervised</td><td>Inputs and the right answer for each one</td><td>Predict the species of an iris from four measurements</td></tr>
          <tr><td>Unsupervised</td><td>Only inputs, no answers</td><td>Group similar rows with k-means, or place images on a map</td></tr>
          <tr><td>Reinforcement</td><td>No examples at first. The model acts and gets rewards</td><td>An agent that learns to play Snake</td></tr>
        </tbody>
      </table>
      <p>
        Supervised learning splits again by the kind of answer. If it is a category, such as a species or a digit,
        the task is <em>classification</em>. If it is a number, such as a price or a temperature, it is
        <em> regression</em>.
      </p>

      <h2>The point is new data</h2>
      <p>
        A model that only repeats the examples it was given is useless: you already have those answers. What matters
        is how it does on rows it never saw during training. That is why every page in this lab scores models on data
        kept aside, and why a model can look excellent on its training data and still be bad. The next topics cover
        how to keep data aside and what goes wrong when a model memorizes.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un modelo es una fórmula con algunos números en blanco. Aprender es llenar esos números a partir de ejemplos,
        de forma que la fórmula dé buenas respuestas en ejemplos que todavía no ha visto.
      </p>

      <h2>Una fórmula con espacios en blanco</h2>
      <p>
        Supón que quieres adivinar la calificación de un examen a partir de las horas que estudió cada alumno. Una
        suposición sencilla es una recta:
      </p>
      <math display="block">
        <mtext>calificación</mtext><mo>=</mo><mi>w</mi><mo>×</mo><mtext>horas</mtext><mo>+</mo><mi>b</mi>
      </math>
      <p>
        <i>w</i> es cuántos puntos suma cada hora más de estudio, y <i>b</i> es la calificación de alguien que no
        estudió nada. Antes de aprender, nadie conoce esos dos números. Son los <em>parámetros</em> del modelo. Aquí
        hay dos. Una red que lee dígitos escritos a mano tiene decenas de miles, y un modelo de lenguaje grande tiene
        miles de millones, pero el trabajo es el mismo: encontrar valores con los que las predicciones coincidan con
        los ejemplos.
      </p>

      <FitByHand />

      <p>
        Para decir qué recta es mejor hace falta un solo número que mida qué tan equivocada está. La figura usa el
        promedio de los errores al cuadrado. Elevar al cuadrado vuelve positivo cada error y castiga más los errores
        grandes que los chicos. Ese número es la <em>pérdida</em> (loss), y entrenar es hacerla lo más chica posible.
        Para una recta existe una fórmula exacta con los mejores valores. Para la mayoría de los modelos no, y llegan
        paso a paso con descenso de gradiente.
      </p>

      <h2>Lo que eliges tú y lo que aprende el modelo</h2>
      <p>
        Algunas decisiones son tuyas, no del modelo: que la fórmula sea una recta y no una curva, cuántas capas tiene
        una red, qué tan grande es cada paso del entrenamiento. Son los <em>hiperparámetros</em>. El entrenamiento
        nunca los cambia. Tú los eliges, entrenas, miras el resultado y a lo mejor eliges otra vez. Casi todos los
        formularios de este laboratorio son hiperparámetros.
      </p>

      <h2>Tres formas de aprender</h2>
      <table className="ltable">
        <thead><tr><th>Tipo</th><th>Qué tienen los ejemplos</th><th>Ejemplo en el laboratorio</th></tr></thead>
        <tbody>
          <tr><td>Supervisado</td><td>Entradas y la respuesta correcta de cada una</td><td>Predecir la especie de un iris con cuatro medidas</td></tr>
          <tr><td>No supervisado</td><td>Solo entradas, sin respuestas</td><td>Agrupar filas parecidas con k-means, o acomodar imágenes en un mapa</td></tr>
          <tr><td>Por refuerzo</td><td>Al principio no hay ejemplos. El modelo actúa y recibe recompensas</td><td>Un agente que aprende a jugar Snake</td></tr>
        </tbody>
      </table>
      <p>
        El aprendizaje supervisado se divide otra vez según el tipo de respuesta. Si es una categoría, como una especie
        o un dígito, la tarea es de <em>clasificación</em>. Si es un número, como un precio o una temperatura, es de
        <em> regresión</em>.
      </p>

      <h2>Lo que importa son los datos nuevos</h2>
      <p>
        Un modelo que solo repite los ejemplos que le diste no sirve: esas respuestas ya las tienes. Lo que importa es
        cómo le va con filas que nunca vio durante el entrenamiento. Por eso cada página de este laboratorio evalúa los
        modelos con datos apartados, y por eso un modelo puede verse excelente con sus datos de entrenamiento y aun así
        ser malo. Los siguientes temas explican cómo apartar datos y qué falla cuando un modelo memoriza.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: fit a line by hand */

const POINTS: [number, number][] = (() => {
  const r = mulberry32(11)
  return Array.from({ length: 18 }, () => {
    const h = 0.5 + r() * 9
    return [h, Math.max(5, Math.min(98, 6 * h + 32 + gauss(r) * 8))] as [number, number]
  })
})()
const BEST = (() => {
  const n = POINTS.length
  const mx = POINTS.reduce((s, p) => s + p[0], 0) / n, my = POINTS.reduce((s, p) => s + p[1], 0) / n
  let sxy = 0, sxx = 0
  for (const [x, y] of POINTS) { sxy += (x - mx) * (y - my); sxx += (x - mx) ** 2 }
  const w = sxy / sxx
  return [w, my - w * mx] as const
})()
const loss = (w: number, b: number) => POINTS.reduce((s, [x, y]) => s + (w * x + b - y) ** 2, 0) / POINTS.length
const BOX = { x0: 56, x1: 624, y0: 14, y1: 262 }

function FitByHand() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [w, setW] = useState(2)
  const [b, setB] = useState(60)
  const [moving, setMoving] = useState(false)
  const anim = useRef<number | null>(null)

  useEffect(() => () => { if (anim.current) cancelAnimationFrame(anim.current) }, [])

  function learn() {
    const [w0, b0] = [w, b]
    const t0 = performance.now()
    setMoving(true)
    const tick = (now: number) => {
      const k = Math.min(1, (now - t0) / 1200), e = 1 - (1 - k) ** 3
      setW(w0 + (BEST[0] - w0) * e); setB(b0 + (BEST[1] - b0) * e)
      if (k < 1) anim.current = requestAnimationFrame(tick)
      else setMoving(false)
    }
    anim.current = requestAnimationFrame(tick)
  }

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX, [0, 10], [0, 100], t_('hours studied', 'horas de estudio'), t_('exam score', 'calificación'))
    ctx.save()
    ctx.beginPath(); ctx.rect(BOX.x0, BOX.y0, BOX.x1 - BOX.x0, BOX.y1 - BOX.y0); ctx.clip()
    const miss = rgb(t.series[7], 0.8)
    for (const [x, y] of POINTS) {
      ctx.beginPath(); ctx.moveTo(sx(x), sy(y)); ctx.lineTo(sx(x), sy(w * x + b))
      ctx.strokeStyle = miss; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([])
    }
    ctx.beginPath(); ctx.moveTo(sx(0), sy(b)); ctx.lineTo(sx(10), sy(w * 10 + b))
    ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 2.5; ctx.stroke()
    for (const [x, y] of POINTS) dot(ctx, sx(x), sy(y), 4.5, rgb(t.series[0]), t.panel)
    ctx.restore()
  }

  const L = loss(w, b), Lbest = loss(BEST[0], BEST[1])
  return (
    <Figure caption={t_(
      'Each dot is a student. The dashed lines are how far the line misses each one. Move the sliders to make the average squared miss as small as you can, then let the computer find the best line.',
      'Cada punto es un alumno. Las líneas punteadas son cuánto falla la recta con cada uno. Mueve los controles para que el promedio de los errores al cuadrado sea lo más chico posible, y luego deja que el computador encuentre la mejor recta.')}>
      <div className="lfig-controls">
        <Slider label={t_('w, points per hour', 'w, puntos por hora')} value={w} min={-2} max={14} step={0.1} onChange={setW} show={(v) => v.toFixed(1)} />
        <Slider label={t_('b, score with no study', 'b, calificación sin estudiar')} value={b} min={0} max={90} step={0.5} onChange={setB} show={(v) => v.toFixed(1)} />
      </div>
      <Plot w={640} h={300} draw={draw} deps={[w, b, lang]} label={t_('Exam scores against hours studied, with a line you can adjust', 'Calificaciones contra horas de estudio, con una recta que puedes ajustar')} />
      <div className="lfig-controls">
        <button className="primary" onClick={learn} disabled={moving}>{t_('Find the best line', 'Encontrar la mejor recta')}</button>
        <Readout items={[
          [t_('Average squared miss', 'Promedio del error al cuadrado'), L.toFixed(1)],
          [t_('Best possible', 'El mejor posible'), Lbest.toFixed(1)],
          [t_('The line', 'La recta'), `${w.toFixed(1)} × ${t_('hours', 'horas')} + ${b.toFixed(1)}`],
        ]} />
      </div>
    </Figure>
  )
}
