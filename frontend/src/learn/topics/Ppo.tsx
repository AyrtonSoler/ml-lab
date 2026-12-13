import { useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Ppo() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Grad = () => (
  <math display="block">
    <mo>∇</mo><mi>J</mi><mo>≈</mo><mo>∑</mo><mo>∇</mo><mi>log</mi><mi>π</mi><mo>(</mo><mi>a</mi><mo>|</mo><mi>s</mi><mo>)</mo><mo>·</mo><mi>A</mi>
  </math>
)
const Clip = () => (
  <math display="block">
    <mi>r</mi><mo>=</mo><mfrac><mrow><msub><mi>π</mi><mtext>new</mtext></msub><mo>(</mo><mi>a</mi><mo>|</mo><mi>s</mi><mo>)</mo></mrow><mrow><msub><mi>π</mi><mtext>old</mtext></msub><mo>(</mo><mi>a</mi><mo>|</mo><mi>s</mi><mo>)</mo></mrow></mfrac>
    <mspace width="1.5em" />
    <mi>L</mi><mo>=</mo><mi>min</mi><mo>(</mo><mi>r</mi><mi>A</mi><mo>,</mo><mspace width="0.3em" /><mtext>clip</mtext><mo>(</mo><mi>r</mi><mo>,</mo><mn>1</mn><mo>−</mo><mi>ε</mi><mo>,</mo><mn>1</mn><mo>+</mo><mi>ε</mi><mo>)</mo><mi>A</mi><mo>)</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Instead of learning what each move is worth, a policy method learns the odds of making each move, and shifts
        those odds toward the moves that worked. PPO is the most widely used method of this kind.
      </p>

      <h2>Policy gradients</h2>
      <p>
        The network takes the state and outputs a probability for each move, <i>π</i>(<i>a</i> | <i>s</i>). The agent
        plays a while with those odds, then looks back. A move that turned out better than expected should become more
        likely, one that turned out worse less likely. That is the policy gradient:
      </p>
      <Grad />
      <p>
        <i>A</i>, the advantage, says how much better the move did than what the agent usually gets from that state.
        To know what it usually gets, a second network, the critic, learns the value of each state, much as in the
        previous topics. A method with both parts is called actor-critic.
      </p>
      <p>
        This works with any number of moves, even continuous ones like how hard to push, and the policy can stay
        random where randomness pays. Its weakness is that the gradient is noisy, and one step too large can wreck a
        policy that was working. Then the agent plays badly, collects poor experience, and may never recover.
      </p>

      <h2>Clipping the step</h2>
      <p>
        PPO, proximal policy optimization, limits how far the policy can move away from the one that collected the
        experience. It compares the new odds of each move with the old ones, as a ratio <i>r</i>, and clips the gain:
      </p>
      <Clip />

      <ClipFigure />

      <p>
        When a move did well (<i>A</i> &gt; 0), making it more likely raises <i>L</i>, but only until the ratio reaches
        1 + ε. Past that the line is flat and pushes no further. When a move did badly (<i>A</i> &lt; 0), making it less
        likely helps only down to 1 − ε. The <b>min</b> only ever removes gains: a change that makes things worse is
        never clipped, so the update can always undo a mistake. With this guard the same batch of experience can be used
        for several passes of training without the policy running off.
      </p>

      <h2>In the lab</h2>
      <p>
        The PPO in <a href="#/play/games">Games</a> plays several games in parallel (8 by default), collects 128 steps
        from each, then makes 4 passes over that batch with a clip of 0.2. Its advantages use GAE, a smoothed estimate
        set by λ, and an entropy bonus rewards keeping some randomness so it doesn't stop exploring too early. All of
        these are under More settings. Progress plots how unsure its choices are (entropy), and Watch it play shows how
        likely it is to pick each move.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        En lugar de aprender cuánto vale cada jugada, un método de política aprende la probabilidad de hacer cada
        jugada, y mueve esas probabilidades hacia las jugadas que funcionaron. PPO es el método de este tipo más usado.
      </p>

      <h2>Gradientes de política</h2>
      <p>
        La red recibe el estado y da una probabilidad para cada jugada, <i>π</i>(<i>a</i> | <i>s</i>). El agente juega un
        rato con esas probabilidades y luego mira hacia atrás. Una jugada que salió mejor de lo esperado debe volverse más
        probable, y una que salió peor, menos probable. Ese es el gradiente de política:
      </p>
      <Grad />
      <p>
        <i>A</i>, la ventaja, dice cuánto mejor le fue a la jugada que lo que el agente suele obtener desde ese estado.
        Para saber lo que suele obtener, una segunda red, el crítico, aprende el valor de cada estado, parecido a los
        temas anteriores. Un método con las dos partes se llama actor-crítico.
      </p>
      <p>
        Esto funciona con cualquier número de jugadas, incluso continuas como qué tan fuerte empujar, y la política puede
        seguir siendo aleatoria donde eso conviene. Su debilidad es que el gradiente es ruidoso, y un paso demasiado
        grande puede arruinar una política que funcionaba. Entonces el agente juega mal, junta experiencia mala, y quizá
        nunca se recupera.
      </p>

      <h2>Recortar el paso</h2>
      <p>
        PPO, optimización de política proximal, limita qué tanto se puede alejar la política de la que juntó la
        experiencia. Compara las probabilidades nuevas de cada jugada con las viejas, como un cociente <i>r</i>, y recorta
        la ganancia:
      </p>
      <Clip />

      <ClipFigure />

      <p>
        Cuando a una jugada le fue bien (<i>A</i> &gt; 0), hacerla más probable sube <i>L</i>, pero solo hasta que el
        cociente llega a 1 + ε. Pasando eso la línea es plana y ya no empuja. Cuando le fue mal (<i>A</i> &lt; 0), hacerla
        menos probable ayuda solo hasta 1 − ε. El <b>min</b> solo quita ganancias: un cambio que empeora las cosas nunca
        se recorta, así que la actualización siempre puede deshacer un error. Con este freno el mismo lote de experiencia
        se puede usar en varias pasadas de entrenamiento sin que la política se desboque.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        El PPO de <a href="#/play/games">Games</a> juega varios juegos en paralelo (8 por defecto), junta 128 pasos de
        cada uno, y luego hace 4 pasadas sobre ese lote con un recorte de 0.2. Sus ventajas usan GAE, una estimación
        suavizada que se ajusta con λ, y un bono de entropía premia conservar algo de azar para que no deje de explorar
        demasiado pronto. Todo esto está en More settings. Progress grafica qué tan inseguras son sus decisiones
        (entropía), y Watch it play muestra qué tan probable es que elija cada jugada.
      </p>
    </>
  )
}

const W = 400, H = 300, BOX = { x0: 52, x1: W - 12, y0: 12, y1: H - 44 }

function ClipFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [eps, setEps] = useState(0.2)
  const panel = (A: number) => (ctx: CanvasRenderingContext2D, t: Theme) => {
    const yr: [number, number] = A > 0 ? [0, 2] : [-2, 0]
    const { sx, sy } = axes(ctx, t, BOX, [0, 2], yr, t_('ratio r', 'cociente r'), 'L')
    const lo = 1 - eps, hi = 1 + eps
    ctx.fillStyle = rgb(t.series[0], 0.08); ctx.fillRect(sx(lo), BOX.y0, sx(hi) - sx(lo), BOX.y1 - BOX.y0)
    ctx.setLineDash([5, 4]); ctx.strokeStyle = t.muted; ctx.lineWidth = 1.5
    ctx.beginPath(); ctx.moveTo(sx(0), sy(0)); ctx.lineTo(sx(2), sy(2 * A)); ctx.stroke(); ctx.setLineDash([])
    ctx.strokeStyle = rgb(t.series[0]); ctx.lineWidth = 2.5; ctx.beginPath()
    for (let i = 0; i <= 200; i++) {
      const r = (2 * i) / 200, L = Math.min(r * A, Math.min(hi, Math.max(lo, r)) * A)
      i ? ctx.lineTo(sx(r), sy(L)) : ctx.moveTo(sx(r), sy(L))
    }
    ctx.stroke()
    ctx.font = '13px system-ui, sans-serif'; ctx.fillStyle = t.text; ctx.textAlign = 'left'; ctx.textBaseline = 'top'
    ctx.fillText(A > 0 ? t_('Move did well, A = +1', 'Le fue bien, A = +1') : t_('Move did badly, A = −1', 'Le fue mal, A = −1'), BOX.x0 + 8, BOX.y0 + 6)
  }
  return (
    <Figure wide caption={t_(
      'The PPO objective L as the new policy makes one move more likely (ratio above 1) or less likely (below 1). Solid: with the clip. Dashed: without it. The shaded band is 1 − ε to 1 + ε.',
      'El objetivo L de PPO cuando la política nueva hace una jugada más probable (cociente arriba de 1) o menos probable (abajo de 1). Sólida: con el recorte. Punteada: sin él. La franja sombreada va de 1 − ε a 1 + ε.')}>
      <div className="lfig-controls">
        <Slider label={t_('Clip ε', 'Recorte ε')} value={eps} min={0.05} max={0.5} step={0.05} onChange={setEps} show={(v) => v.toFixed(2)} />
      </div>
      <div className="lfig-row">
        <Plot w={W} h={H} draw={panel(1)} deps={[eps, lang]} label={t_('Objective for a good move', 'Objetivo para una buena jugada')} />
        <Plot w={W} h={H} draw={panel(-1)} deps={[eps, lang]} label={t_('Objective for a bad move', 'Objetivo para una mala jugada')} />
      </div>
      <Readout items={[
        [t_('A good move stops gaining at', 'Una buena jugada deja de ganar en'), `r = ${(1 + eps).toFixed(2)}`],
        [t_('A bad move stops gaining at', 'Una mala jugada deja de ganar en'), `r = ${(1 - eps).toFixed(2)}`],
      ]} />
    </Figure>
  )
}
