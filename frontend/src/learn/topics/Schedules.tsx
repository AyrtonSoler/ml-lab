import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'
import { Net } from '../nn'
import { makeData, type P } from '../plane'
import { lrAt, type Sched } from '../practice'

export function Schedules() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A learning rate that is right at the start of training is usually too large at the end. Schedules lower it as
        training goes on, and early stopping ends training once the validation score stops improving.
      </p>

      <h2>Schedules</h2>
      <p>
        Early on, big steps cover ground fast. Near a minimum the same steps jump back and forth across it, and the loss
        stops falling. Lowering the rate lets training settle in. The common schedules differ in how they lower it.
      </p>

      <ScheduleFigure />

      <p>
        <b>Step</b> multiplies the rate by a factor every few epochs. <b>Cosine</b> lowers it along half a cosine wave, slowly
        at first, faster in the middle and slowly again at the end. <b>One-cycle</b> first raises it from a twenty-fifth of
        the maximum over 30% of training, then brings it down far below where it started; the warm-up helps because the
        first steps of a freshly started network are the least reliable. A fourth kind, <b>reduce on plateau</b>, doesn't
        follow a fixed shape: it cuts the rate whenever the validation loss stops improving for a few epochs.
      </p>

      <h2>Early stopping</h2>
      <p>
        Past some point a network starts to learn the quirks of its training data, and the validation loss turns back
        up. Early stopping watches the validation loss and stops when it hasn't improved for a set number of epochs, the
        patience. The weights kept are the ones from the best epoch, not the last.
      </p>

      <StopFigure />

      <p>
        The validation curve is noisy, so patience matters. In this run the validation loss is lowest, 0.434, at epoch 34.
        With a patience from 3 to 10, an early bump stops training around epoch 7 to 14, keeping a loss of 0.479. With 15
        or more, training gets past the bump and keeps the epoch-34 weights. Without stopping it runs all 80 epochs and
        ends at 0.567, worse than its best.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/nets">Networks</a> the scheduler (none, step, cosine, onecycle or plateau), the epochs per
        step and the factor, and early stopping are under More settings; early stopping counts epochs with no improvement,
        and 0 turns it off. Whether it stops early or not, the lab keeps the weights from the epoch with the best validation
        loss, and also saves the last ones. You can also change the learning rate by hand while a network trains.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una tasa de aprendizaje que está bien al principio del entrenamiento normalmente es demasiado grande al final.
        Los calendarios la bajan conforme avanza el entrenamiento, y la parada temprana termina el entrenamiento cuando la
        calificación de validación deja de mejorar.
      </p>

      <h2>Calendarios</h2>
      <p>
        Al principio, los pasos grandes avanzan rápido. Cerca de un mínimo esos mismos pasos brincan de un lado al otro, y
        la pérdida deja de bajar. Bajar la tasa deja que el entrenamiento se asiente. Los calendarios comunes difieren en
        cómo la bajan.
      </p>

      <ScheduleFigure />

      <p>
        <b>Step</b> multiplica la tasa por un factor cada cierto número de épocas. <b>Cosine</b> la baja siguiendo media onda
        de coseno, despacio al principio, más rápido a la mitad y despacio otra vez al final. <b>One-cycle</b> primero la
        sube desde una veinticincoava parte del máximo durante el 30% del entrenamiento, y luego la baja muy por debajo de
        donde empezó; el calentamiento ayuda porque los primeros pasos de una red recién iniciada son los menos confiables.
        Un cuarto tipo, <b>reduce on plateau</b>, no sigue una forma fija: corta la tasa cada vez que la pérdida de
        validación deja de mejorar por unas cuantas épocas.
      </p>

      <h2>Parada temprana</h2>
      <p>
        Pasado cierto punto, una red empieza a aprender las rarezas de sus datos de entrenamiento, y la pérdida de
        validación vuelve a subir. La parada temprana vigila la pérdida de validación y se detiene cuando no ha mejorado
        en cierto número de épocas, la paciencia. Los pesos que se quedan son los de la mejor época, no los de la última.
      </p>

      <StopFigure />

      <p>
        La curva de validación tiene ruido, así que la paciencia importa. En esta corrida la pérdida de validación es la
        más baja, 0.434, en la época 34. Con una paciencia de 3 a 10, un bache temprano detiene el entrenamiento entre
        las épocas 7 y 14, quedándose con una pérdida de 0.479. Con 15 o más, el entrenamiento pasa el bache y se queda con
        los pesos de la época 34. Sin parada corre las 80 épocas y termina en 0.567, peor que su mejor punto.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/nets">Networks</a> el calendario (none, step, cosine, onecycle o plateau), las épocas por
        escalón y el factor, y la parada temprana están en More settings; la parada temprana cuenta épocas sin mejora, y 0
        la apaga. Se detenga antes o no, el laboratorio se queda con los pesos de la época con la mejor pérdida de
        validación, y también guarda los últimos. También puedes cambiar a mano la tasa de aprendizaje mientras una red
        entrena.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure 1: the schedules */

const E = 30
const SCHEDS: { key: Sched; label: string; color: string }[] = [
  { key: 'none', label: 'none', color: 'muted' },
  { key: 'step', label: 'step', color: 'c1' },
  { key: 'cosine', label: 'cosine', color: 'c2' },
  { key: 'onecycle', label: 'one-cycle', color: 'c7' },
]
const SW = 660, SH = 260, SBOX = { x0: 52, x1: SW - 12, y0: 12, y1: SH - 44 }

function ScheduleFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [stepSize, setStepSize] = useState(10)
  const [gamma, setGamma] = useState(0.5)
  const color = (t: Theme, c: string) => (c === 'muted' ? t.muted : rgb(t.series[Number(c.slice(1)) - 1]))
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, SBOX, [0, E], [0, 1.05], t_('epoch', 'época'), t_('learning rate (× the set value)', 'tasa (× el valor fijado)'))
    for (const s of SCHEDS) {
      ctx.strokeStyle = color(t, s.color); ctx.lineWidth = 2; ctx.setLineDash(s.key === 'none' ? [5, 4] : []); ctx.beginPath()
      for (let i = 0; i <= 300; i++) {
        const e = (E * i) / 300, v = lrAt(s.key, s.key === 'onecycle' ? e : Math.min(E - 1, Math.floor(e)), E, stepSize, gamma)
        i ? ctx.lineTo(sx(e), sy(v)) : ctx.moveTo(sx(e), sy(v))
      }
      ctx.stroke()
    }
    ctx.setLineDash([])
  }
  return (
    <Figure wide caption={t_(
      `The learning rate over ${E} epochs under each schedule, as a share of the rate you set. One-cycle changes it every step; the others once per epoch.`,
      `La tasa de aprendizaje en ${E} épocas con cada calendario, como fracción de la tasa que fijas. One-cycle la cambia en cada paso; los demás una vez por época.`)}>
      <div className="lfig-controls">
        <Slider label={t_('Step: epochs per step', 'Step: épocas por escalón')} value={stepSize} min={2} max={15} step={1} onChange={setStepSize} />
        <Slider label={t_('Step: factor', 'Step: factor')} value={gamma} min={0.1} max={0.9} step={0.1} onChange={setGamma} show={(v) => v.toFixed(1)} />
      </div>
      <Plot w={SW} h={SH} draw={draw} deps={[stepSize, gamma, lang]} label={t_('Learning rate schedules', 'Calendarios de tasa de aprendizaje')} />
      <div className="lfig-legend">
        {SCHEDS.map((s) => <span key={s.key}><i style={{ background: `var(--${s.color})` }} />{s.label}</span>)}
      </div>
    </Figure>
  )
}

/* ------------------------------------------------------------ figure 2: early stopping on a real (small) training run */

const EPOCHS = 80

function curves() {
  const train = makeData('moons', 60, 11, 3), val = makeData('moons', 400, 911, 3)
  const loss = (n: Net, ps: P[]) => ps.reduce((s, p) => s - Math.log(Math.max(1e-9, n.predict([p.x, p.y])[p.c])), 0) / ps.length
  const net = new Net([2, 32, 32, 2], 'relu', 5), r = mulberry32(3)
  const tl: number[] = [], vl: number[] = []
  for (let e = 0; e < EPOCHS; e++) {
    for (let k = 0; k < 3; k++) net.step(Array.from({ length: 10 }, () => train[Math.floor(r() * train.length)]), { lr: 0.005, optimizer: 'adam' })
    tl.push(loss(net, train)); vl.push(loss(net, val))
  }
  return { tl, vl }
}

const CW = 660, CH = 280, CBOX = { x0: 52, x1: CW - 12, y0: 12, y1: CH - 44 }

function StopFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const { tl, vl } = useMemo(curves, [])
  const [patience, setPatience] = useState(5)
  let bestE = 0, bv = Infinity, stale = 0, stop = EPOCHS
  for (let e = 0; e < EPOCHS; e++) {
    if (vl[e] < bv - 1e-6) { bv = vl[e]; bestE = e + 1; stale = 0 } else stale++
    if (patience && stale >= patience) { stop = e + 1; break }
  }
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, CBOX, [1, EPOCHS], [0, 0.8], t_('epoch', 'época'), t_('loss', 'pérdida'))
    ctx.fillStyle = rgb(t.series[0], 0.07); ctx.fillRect(sx(stop), CBOX.y0, CBOX.x1 - sx(stop), CBOX.y1 - CBOX.y0)
    const line = (ys: number[], color: string, until: number, dash: number[] = []) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dash); ctx.beginPath()
      ys.slice(0, until).forEach((v, i) => (i ? ctx.lineTo(sx(i + 1), sy(Math.min(0.8, v))) : ctx.moveTo(sx(i + 1), sy(Math.min(0.8, v)))))
      ctx.stroke(); ctx.setLineDash([])
    }
    line(tl, rgb(t.series[0], 0.25), EPOCHS); line(vl, rgb(t.series[1], 0.25), EPOCHS)
    line(tl, rgb(t.series[0]), stop); line(vl, rgb(t.series[1]), stop)
    ctx.strokeStyle = t.text; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3])
    ctx.beginPath(); ctx.moveTo(sx(bestE) + 0.5, CBOX.y0); ctx.lineTo(sx(bestE) + 0.5, CBOX.y1); ctx.stroke(); ctx.setLineDash([])
    ctx.font = '13px system-ui, sans-serif'; ctx.fillStyle = t.text; ctx.textAlign = 'left'; ctx.textBaseline = 'top'
    ctx.fillText(t_('best', 'mejor'), sx(bestE) + 5, CBOX.y0 + 4)
  }
  return (
    <Figure wide caption={t_(
      'A small network trained on 60 noisy points. Blue: training loss. Orange: validation loss. The faint part is what training would have done after the stop; the dashed line marks the best epoch, whose weights are kept.',
      'Una red chica entrenada con 60 puntos con ruido. Azul: pérdida de entrenamiento. Naranja: pérdida de validación. La parte tenue es lo que habría pasado después de detenerse; la línea punteada marca la mejor época, cuyos pesos se conservan.')}>
      <div className="lfig-controls">
        <Slider label={t_('Patience in epochs (0 = off)', 'Paciencia en épocas (0 = apagada)')} value={patience} min={0} max={40} step={1} onChange={setPatience} />
      </div>
      <Plot w={CW} h={CH} draw={draw} deps={[patience, lang]} label={t_('Training and validation loss', 'Pérdida de entrenamiento y validación')} />
      <div className="lfig-legend">
        <span><i style={{ background: 'var(--c1)' }} />{t_('training', 'entrenamiento')}</span>
        <span><i style={{ background: 'var(--c2)' }} />{t_('validation', 'validación')}</span>
      </div>
      <Readout items={[
        [t_('Stops after epoch', 'Se detiene en la época'), String(stop)],
        [t_('Best epoch', 'Mejor época'), String(bestE)],
        [t_('Validation loss kept', 'Pérdida de validación conservada'), bv.toFixed(3)],
        [t_('At the last epoch run', 'En la última época corrida'), vl[stop - 1].toFixed(3)],
      ]} />
    </Figure>
  )
}
