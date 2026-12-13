import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, dot } from '../figure'
import { tr, useLearnLang } from '../lang'
import { DROP, LG, best, gridTrials, randomTrials, valLoss } from '../practice'

export function HyperSearch() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        The learning rate, the batch size, how much dropout: these settings, the hyperparameters, aren't learned by
        training. They have to be chosen, and the usual way is to train several times and keep what scores best on the
        validation set.
      </p>

      <h2>Grid or random</h2>
      <p>
        <b>Grid search</b> picks a few values for each setting and tries every combination. <b>Random search</b> draws
        each setting at random for every trial. With the same number of trials, random search usually does better, for
        a simple reason: most settings barely matter, and the few that do get more distinct values tried.
      </p>

      <SearchFigure />

      <p>
        In the figure the loss depends mostly on the learning rate and only a little on dropout. A grid of 9 trials tries
        just 3 learning rates, and none falls in the good band. Random search tries 9 different learning rates. Over
        1,000 random draws, random search beat the grid 86% of the time with 9 trials, 90% with 16, and every time with
        25. The 25-trial grid even does worse than the 16-trial one: its learning rates, 10⁻⁵, 10⁻⁴ and so on, step over
        the band entirely. Learning rates, like other settings that span several orders of magnitude, are searched on a
        log scale, as here.
      </p>

      <h2>Smarter searches</h2>
      <p>
        <b>Bayesian methods</b> use the trials so far to guess where good settings are, and try there next. TPE, the
        method Optuna uses by default, keeps two models, one of the settings that scored well and one of those that
        scored badly, and picks the next trial where the first is high and the second low. <b>Pruning</b> saves time by
        stopping a trial early when its validation curve is already worse than most earlier trials were at the same
        epoch.
      </p>
      <p>
        Two habits keep the result honest. Search on a validation set and report the final score on a separate test set,
        because after enough trials the best validation score is partly luck. And search over short training runs
        first, then train the winner for the full length.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/nets">Networks</a>, under “Search for good settings instead”, tick the settings to vary
        and set the number of trials and the epochs per trial. The search uses Optuna with TPE, and “stop trials that are
        doing worse than the median” turns on pruning. When it finishes it shows how much each hyperparameter mattered,
        and “Use these settings” copies the best trial into the form.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La tasa de aprendizaje, el tamaño de lote, cuánto dropout: estos ajustes, los hiperparámetros, no se aprenden al
        entrenar. Hay que elegirlos, y la forma usual es entrenar varias veces y quedarse con lo que califique mejor en el
        conjunto de validación.
      </p>

      <h2>Malla o al azar</h2>
      <p>
        La <b>búsqueda en malla</b> elige unos cuantos valores para cada ajuste y prueba todas las combinaciones. La
        <b> búsqueda al azar</b> saca cada ajuste al azar en cada intento. Con el mismo número de intentos, la búsqueda al
        azar suele salir mejor, por una razón simple: la mayoría de los ajustes casi no importan, y los pocos que sí
        importan reciben más valores distintos.
      </p>

      <SearchFigure />

      <p>
        En la figura la pérdida depende sobre todo de la tasa de aprendizaje y muy poco del dropout. Una malla de 9
        intentos prueba solo 3 tasas de aprendizaje, y ninguna cae en la franja buena. La búsqueda al azar prueba 9 tasas
        distintas. En 1,000 sorteos, la búsqueda al azar le ganó a la malla 86% de las veces con 9 intentos, 90% con 16, y
        siempre con 25. La malla de 25 intentos incluso sale peor que la de 16: sus tasas, 10⁻⁵, 10⁻⁴ y así, se saltan la
        franja por completo. Las tasas de aprendizaje, como otros ajustes que abarcan varios órdenes de magnitud, se
        buscan en escala logarítmica, como aquí.
      </p>

      <h2>Búsquedas más listas</h2>
      <p>
        Los <b>métodos bayesianos</b> usan los intentos hechos para adivinar dónde hay buenos ajustes, y prueban ahí
        después. TPE, el método que Optuna usa por defecto, lleva dos modelos, uno de los ajustes que calificaron bien y
        otro de los que calificaron mal, y elige el siguiente intento donde el primero es alto y el segundo bajo. La
        <b> poda</b> ahorra tiempo deteniendo antes un intento cuando su curva de validación ya va peor que la mayoría de
        los intentos anteriores en la misma época.
      </p>
      <p>
        Dos hábitos mantienen honesto el resultado. Busca con un conjunto de validación y reporta la calificación final
        en un conjunto de prueba aparte, porque después de muchos intentos la mejor calificación de validación es en parte
        suerte. Y busca primero con entrenamientos cortos, y luego entrena al ganador completo.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/nets">Networks</a>, en “Search for good settings instead”, marca los ajustes que quieres
        variar y elige el número de intentos y las épocas por intento. La búsqueda usa Optuna con TPE, y “stop trials that
        are doing worse than the median” activa la poda. Al terminar muestra cuánto importó cada hiperparámetro, y “Use
        these settings” copia el mejor intento al formulario.
      </p>
    </>
  )
}

const W = 400, H = 300, BOX = { x0: 44, x1: W - 10, y0: 10, y1: H - 44 }

function SearchFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [k, setK] = useState(3)
  const [seed, setSeed] = useState(1)
  const grid = useMemo(() => gridTrials(k), [k])
  const rand = useMemo(() => randomTrials(k * k, seed), [k, seed])
  const heat = useMemo(() => {
    const cells: [number, number, number][] = []
    for (let x = BOX.x0; x < BOX.x1; x += 6) for (let y = BOX.y0; y < BOX.y1; y += 6) {
      const lg = LG[0] + ((x + 3 - BOX.x0) / (BOX.x1 - BOX.x0)) * (LG[1] - LG[0])
      const dr = DROP[1] - ((y + 3 - BOX.y0) / (BOX.y1 - BOX.y0)) * (DROP[1] - DROP[0])
      cells.push([x, y, valLoss(lg, dr)])
    }
    return cells
  }, [])
  const panel = (ts: [number, number][], title: string) => (ctx: CanvasRenderingContext2D, t: Theme) => {
    for (const [x, y, v] of heat) { ctx.fillStyle = rgb(t.series[0], Math.max(0, (0.8 - v) / 0.6) * 0.65); ctx.fillRect(x, y, 6, 6) }
    ctx.strokeStyle = t.border; ctx.strokeRect(BOX.x0 + 0.5, BOX.y0 + 0.5, BOX.x1 - BOX.x0 - 1, BOX.y1 - BOX.y0 - 1)
    const px = (lg: number) => BOX.x0 + ((lg - LG[0]) / (LG[1] - LG[0])) * (BOX.x1 - BOX.x0)
    const py = (d: number) => BOX.y1 - ((d - DROP[0]) / (DROP[1] - DROP[0])) * (BOX.y1 - BOX.y0)
    ctx.font = '13px system-ui, sans-serif'; ctx.fillStyle = t.muted; ctx.textAlign = 'center'; ctx.textBaseline = 'top'
    for (let e = -5; e <= -1; e++) ctx.fillText(`10${'⁻'}${'⁰¹²³⁴⁵'[-e]}`, px(e), BOX.y1 + 6)
    ctx.fillText(t_('learning rate', 'tasa de aprendizaje'), (BOX.x0 + BOX.x1) / 2, BOX.y1 + 24)
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle'
    for (const d of [0, 0.3, 0.6]) ctx.fillText(d.toFixed(1), BOX.x0 - 6, py(d))
    ctx.save(); ctx.translate(12, (BOX.y0 + BOX.y1) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('dropout', 0, 0); ctx.restore()
    const bi = ts.reduce((b, p, i) => (valLoss(...p) < valLoss(...ts[b]) ? i : b), 0)
    ts.forEach((p, i) => dot(ctx, px(p[0]), py(p[1]), i === bi ? 7 : 5, rgb(t.series[1]), i === bi ? t.text : t.panel))
    ctx.fillStyle = t.text; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.font = '600 13px system-ui, sans-serif'
    ctx.fillText(title, BOX.x0 + 8, BOX.y0 + 6)
  }
  return (
    <Figure wide caption={t_(
      'Validation loss for each pair of settings, made up for the figure: stronger blue is lower. The dots are the trials, and the one with a ring is the best of each search.',
      'Pérdida de validación para cada par de ajustes, inventada para la figura: un azul más intenso es más baja. Los puntos son los intentos, y el del anillo es el mejor de cada búsqueda.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Trials', 'Intentos')}>
          {[3, 4, 5].map((n) => <button key={n} className={k === n ? 'on' : ''} onClick={() => setK(n)}>{t_(`${n * n} trials`, `${n * n} intentos`)}</button>)}
        </div>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('Draw again', 'Sortear de nuevo')}</button>
      </div>
      <div className="lfig-row">
        <Plot w={W} h={H} draw={panel(grid, t_('Grid', 'Malla'))} deps={[grid, lang]} label={t_('Grid search', 'Búsqueda en malla')} />
        <Plot w={W} h={H} draw={panel(rand, t_('Random', 'Al azar'))} deps={[rand, lang]} label={t_('Random search', 'Búsqueda al azar')} />
      </div>
      <Readout items={[
        [t_('Best loss, grid', 'Mejor pérdida, malla'), best(grid).toFixed(3)],
        [t_('Best loss, random', 'Mejor pérdida, al azar'), best(rand).toFixed(3)],
        [t_('Lowest possible', 'La más baja posible'), '0.200'],
      ]} />
    </Figure>
  )
}
