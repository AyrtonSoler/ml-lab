import { useEffect, useMemo, useRef, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, LogSlider, Plot, Readout, axes, dot, reducedMotion } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Optimizers() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        Gradient descent says which way is downhill. Optimizers decide how big a step to take, and how to use what the
        previous steps already learned about the terrain.
      </p>

      <h2>Stochastic gradient descent</h2>
      <p>
        Computing the gradient on the whole dataset for every step is slow, so networks are trained on small random
        batches, often 32 to 256 examples. Each batch gives a noisy estimate of the true gradient, which is good enough,
        and much cheaper. That is stochastic gradient descent, SGD. Its one setting is the learning rate.
      </p>
      <p>
        Plain SGD struggles in long, narrow valleys, which are common in real loss surfaces. The gradient points mostly
        across the valley, toward the steep walls, and only a little along it. With a learning rate large enough to make
        progress along the valley, the steps bounce from wall to wall. With one small enough to stop the bouncing,
        progress along the valley is painfully slow.
      </p>

      <OptFigure />

      <h2>Momentum</h2>
      <p>
        Momentum keeps a running sum of past gradients and steps along that instead, like a ball rolling downhill. The
        pull along the valley points the same way at every step, so it adds up and the ball picks up speed, while the
        pushes across the valley alternate in sign and partly cancel. In the figure, at the same learning rate, momentum
        gets there in about 50 steps where SGD doesn't make it in 120. Speed has a cost: the ball overshoots and swings
        across the valley a few times before it settles. Its setting, usually 0.9, says how much of the previous
        velocity is kept at each step.
      </p>

      <h2>Adam</h2>
      <p>
        Adam combines momentum with a separate step size for every weight. It keeps a running average of each weight's
        squared gradients and divides the step by its square root. A weight whose gradients are large and noisy takes
        careful steps; one whose gradients are small but steady takes bigger ones. On the valley in the figure, that
        means equal progress in both directions from the start. RMSprop is the same idea without the momentum.
      </p>
      <p>
        Adam with a learning rate around 0.001 works on a wide range of problems with little tuning, which is why it is
        the usual default. <em>AdamW</em> fixes how Adam handles weight decay and is the standard choice for
        transformers. SGD with momentum and a well-tuned learning rate schedule is still common for image models, where
        it sometimes generalizes slightly better.
      </p>
      <p>
        Whatever the optimizer, the learning rate is the setting that matters most. In the figure, SGD at 0.1 crawls along the
        valley. Raise its rate to about 0.4 and it zigzags from wall to wall but gets there; past 0.5 it blows up. Changing the learning rate during training, the topic of
        schedules, helps too.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> offers SGD, SGD with momentum, Adam, AdamW and RMSprop, with the
        learning rate, the momentum and weight decay as settings, plus learning rate schedulers. Train the same network
        twice with different optimizers and compare the loss curves.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        El descenso de gradiente dice hacia dónde es cuesta abajo. Los optimizadores deciden qué tan grande es el paso, y
        cómo usar lo que los pasos anteriores ya aprendieron del terreno.
      </p>

      <h2>Descenso de gradiente estocástico</h2>
      <p>
        Calcular el gradiente con todo el conjunto de datos en cada paso es lento, así que las redes se entrenan con
        lotes chicos al azar, muchas veces de 32 a 256 ejemplos. Cada lote da una estimación con ruido del gradiente
        verdadero, que es suficiente y mucho más barata. Eso es el descenso de gradiente estocástico, SGD. Su único
        ajuste es la tasa de aprendizaje.
      </p>
      <p>
        El SGD simple batalla en valles largos y angostos, que son comunes en las superficies de pérdida reales. El
        gradiente apunta sobre todo a lo ancho del valle, hacia las paredes empinadas, y solo un poco a lo largo. Con una
        tasa de aprendizaje suficientemente grande para avanzar a lo largo del valle, los pasos rebotan de pared a pared.
        Con una suficientemente chica para que deje de rebotar, el avance a lo largo del valle es lentísimo.
      </p>

      <OptFigure />

      <h2>Momentum</h2>
      <p>
        El momentum lleva una suma acumulada de los gradientes pasados y da los pasos en esa dirección, como una pelota
        que rueda cuesta abajo. El jalón a lo largo del valle apunta hacia el mismo lado en cada paso, así que se acumula
        y la pelota agarra velocidad, mientras que los empujones a lo ancho cambian de signo y se cancelan en parte. En
        la figura, con la misma tasa de aprendizaje, el momentum llega en unos 50 pasos donde SGD no llega en 120. La
        velocidad tiene un costo: la pelota se pasa y oscila de un lado a otro del valle unas cuantas veces antes de
        asentarse. Su ajuste, normalmente 0.9, dice cuánto de la velocidad anterior se conserva en cada paso.
      </p>

      <h2>Adam</h2>
      <p>
        Adam combina el momentum con un tamaño de paso distinto para cada peso. Lleva un promedio de los gradientes al
        cuadrado de cada peso y divide el paso entre su raíz. Un peso con gradientes grandes y ruidosos da pasos con
        cuidado; uno con gradientes chicos pero constantes da pasos más grandes. En el valle de la figura, eso significa
        avanzar igual en las dos direcciones desde el principio. RMSprop es la misma idea sin el momentum.
      </p>
      <p>
        Adam con una tasa de aprendizaje alrededor de 0.001 funciona en muchos problemas con poco ajuste, y por eso es la
        opción por defecto. <em>AdamW</em> corrige cómo maneja Adam el weight decay y es la opción estándar para
        transformers. SGD con momentum y un calendario de tasa de aprendizaje bien ajustado sigue siendo común en modelos
        de imágenes, donde a veces generaliza un poco mejor.
      </p>
      <p>
        Con cualquier optimizador, la tasa de aprendizaje es el ajuste que más importa. En la figura, SGD con 0.1 se arrastra a lo
        largo del valle. Sube su tasa a cerca de 0.4 y va en zigzag de pared a pared pero llega; arriba de 0.5 se
        dispara. Cambiar la tasa de aprendizaje durante el
        entrenamiento, el tema de los calendarios, también ayuda.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> ofrece SGD, SGD con momentum, Adam, AdamW y RMSprop, con la tasa
        de aprendizaje, el momentum y el weight decay como ajustes, además de calendarios de tasa de aprendizaje. Entrena
        la misma red dos veces con optimizadores distintos y compara las curvas de pérdida.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: three optimizers in a narrow valley */

const loss = (x: number, y: number) => 0.05 * x * x + 2 * y * y
const grad = (x: number, y: number): [number, number] => [0.1 * x, 4 * y]
const START: [number, number] = [-9, 2.4]
const MAXSTEPS = 120
const BOX = { x0: 50, x1: 630, y0: 12, y1: 300 }
const XR: [number, number] = [-10, 10], YR: [number, number] = [-3, 3]

type Kind = 'sgd' | 'momentum' | 'adam'
function path(kind: Kind, lr: number): [number, number][] {
  let [x, y] = START
  const out: [number, number][] = [[x, y]]
  let vx = 0, vy = 0, mx = 0, my = 0, sx2 = 0, sy2 = 0
  for (let t = 1; t <= MAXSTEPS; t++) {
    const [gx, gy] = grad(x, y)
    if (kind === 'sgd') { x -= lr * gx; y -= lr * gy }
    else if (kind === 'momentum') { vx = 0.9 * vx + gx; vy = 0.9 * vy + gy; x -= lr * vx; y -= lr * vy }
    else {
      mx = 0.9 * mx + 0.1 * gx; my = 0.9 * my + 0.1 * gy
      sx2 = 0.999 * sx2 + 0.001 * gx * gx; sy2 = 0.999 * sy2 + 0.001 * gy * gy
      const c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t
      x -= (lr * (mx / c1)) / (Math.sqrt(sx2 / c2) + 1e-8); y -= (lr * (my / c1)) / (Math.sqrt(sy2 / c2) + 1e-8)
    }
    if (!Number.isFinite(x) || Math.abs(x) > 1e6 || Math.abs(y) > 1e6) break
    out.push([x, y])
  }
  return out
}
const stepsTo = (p: [number, number][]) => { const i = p.findIndex(([x, y]) => loss(x, y) < 0.01); return i < 0 ? null : i }

function OptFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [lr, setLr] = useState(0.1)
  const [lrAdam, setLrAdam] = useState(0.5)
  const [shown, setShown] = useState(0)
  const [playing, setPlaying] = useState(false)
  const paths = useMemo(() => ({ sgd: path('sgd', lr), momentum: path('momentum', lr), adam: path('adam', lrAdam) }), [lr, lrAdam])
  useEffect(() => { setShown(0); setPlaying(false) }, [lr, lrAdam])
  const timer = useRef<number | null>(null)
  useEffect(() => {
    if (!playing) return
    timer.current = window.setInterval(() => setShown((s) => { if (s >= MAXSTEPS) { setPlaying(false); return s } return s + 1 }), reducedMotion() ? 5 : 45)
    return () => { if (timer.current) clearInterval(timer.current) }
  }, [playing])

  const colors: Record<Kind, string> = { sgd: col('c1'), momentum: col('c2'), adam: col('c3') }
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX, XR, YR, t_('weight 1', 'peso 1'), t_('weight 2', 'peso 2'))
    ctx.save(); ctx.beginPath(); ctx.rect(BOX.x0, BOX.y0, BOX.x1 - BOX.x0, BOX.y1 - BOX.y0); ctx.clip()
    // contour lines of the loss: ellipses, at levels spaced evenly on a log scale
    for (let k = -3; k <= 3; k++) {
      const L = 2 ** (k * 1.2)
      ctx.beginPath(); ctx.ellipse(sx(0), sy(0), sx(Math.sqrt(L / 0.05)) - sx(0), sy(0) - sy(Math.sqrt(L / 2)), 0, 0, Math.PI * 2)
      ctx.strokeStyle = rgb(t.series[0], 0.22); ctx.lineWidth = 1; ctx.stroke()
    }
    dot(ctx, sx(0), sy(0), 4, t.text)
    for (const k of ['sgd', 'momentum', 'adam'] as Kind[]) {
      const p = paths[k].slice(0, shown + 1)
      ctx.beginPath(); p.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y))))
      ctx.strokeStyle = colors[k]; ctx.lineWidth = 2; ctx.stroke()
      const [ex, ey] = p[p.length - 1]
      dot(ctx, sx(ex), sy(ey), 5.5, colors[k], t.panel)
    }
    ctx.restore()
  }

  const at = (k: Kind) => { const p = paths[k]; const [x, y] = p[Math.min(shown, p.length - 1)]; return loss(x, y) }
  const reach = (k: Kind) => { const s = stepsTo(paths[k]); if (paths[k].length <= MAXSTEPS && s === null) return t_('blew up', 'se disparó'); return s === null ? t_(`over ${MAXSTEPS}`, `más de ${MAXSTEPS}`) : String(s) }

  return (
    <Figure caption={t_(
      'A loss surface shaped like a long, narrow valley, drawn as contour lines around its lowest point in the middle. All three optimizers start at the same place at the left. Press Run to watch them step toward the minimum.',
      'Una superficie de pérdida con forma de valle largo y angosto, dibujada con curvas de nivel alrededor de su punto más bajo en el centro. Los tres optimizadores empiezan en el mismo lugar, a la izquierda. Presiona Correr para verlos avanzar hacia el mínimo.')}>
      <div className="lfig-controls">
        <LogSlider label={t_('Learning rate, SGD and momentum', 'Tasa de aprendizaje, SGD y momentum')} value={lr} lo={0.01} hi={0.6} onChange={setLr} digits={2} />
        <LogSlider label={t_('Learning rate, Adam', 'Tasa de aprendizaje, Adam')} value={lrAdam} lo={0.01} hi={2} onChange={setLrAdam} digits={2} />
      </div>
      <div className="lfig-controls">
        <button className="primary" onClick={() => { if (shown >= MAXSTEPS) setShown(0); setPlaying((p) => !p) }}>{playing ? t_('Pause', 'Pausa') : t_('Run', 'Correr')}</button>
        <button onClick={() => { setPlaying(false); setShown(0) }}>{t_('Back to the start', 'Volver al inicio')}</button>
      </div>
      <Plot w={660} h={340} draw={draw} deps={[paths, shown, lang]} label={t_('Three optimizers on a narrow valley', 'Tres optimizadores en un valle angosto')} />
      <div className="lfig-legend">
        <span><i style={{ background: colors.sgd }} />SGD</span>
        <span><i style={{ background: colors.momentum }} />{t_('SGD with momentum', 'SGD con momentum')}</span>
        <span><i style={{ background: colors.adam }} />Adam</span>
      </div>
      <Readout items={[
        [t_('Step', 'Paso'), String(shown)],
        [t_('Loss now: SGD, momentum, Adam', 'Pérdida ahora: SGD, momentum, Adam'), (['sgd', 'momentum', 'adam'] as Kind[]).map((k) => { const v = at(k); return v > 999 ? '> 999' : v.toFixed(3) }).join(', ')],
        [t_('Steps to reach a loss of 0.01', 'Pasos para llegar a una pérdida de 0.01'), (['sgd', 'momentum', 'adam'] as Kind[]).map(reach).join(', ')],
      ]} />
    </Figure>
  )
}
