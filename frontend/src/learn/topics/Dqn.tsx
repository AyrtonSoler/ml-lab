import { useEffect, useMemo, useRef, useState } from 'react'
import type { Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { GRID_H, GRID_W, N, QLearner, SPECIAL, drawGrid, path, solve, terminal } from '../rl'

export function Dqn() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Update = () => (
  <math display="block">
    <mi>Q</mi><mo>(</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo>)</mo><mo>←</mo><mi>Q</mi><mo>(</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo>)</mo><mo>+</mo><mi>α</mi>
    <mo>[</mo><mi>r</mi><mo>+</mo><mi>γ</mi><munder><mi>max</mi><mrow><mi>a</mi><mo>′</mo></mrow></munder><mi>Q</mi><mo>(</mo><mi>s</mi><mo>′</mo><mo>,</mo><mi>a</mi><mo>′</mo><mo>)</mo>
    <mo>−</mo><mi>Q</mi><mo>(</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo>)</mo><mo>]</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Q-learning learns the value of each move by playing, without knowing the rules of the game. DQN is the same idea
        with a neural network in place of the table.
      </p>

      <h2>Learning from each move</h2>
      <p>
        <i>Q</i>(<i>s</i>, <i>a</i>) is the return the agent expects if it makes move <i>a</i> in state <i>s</i> and plays
        as well as it can afterwards. Once these values are right, playing well is easy: in each state, pick the move
        with the highest <i>Q</i>. To learn them, the agent starts with every value at 0, and after each move it nudges
        the value toward what it just saw, the reward plus the best value of the state it landed in:
      </p>
      <Update />
      <p>
        α is the learning rate. Values spread backward one move at a time: the move into the exit learns first, then the
        move before it, and so on to the start.
      </p>
      <p>
        The agent also has to explore. If it always takes the move it currently rates best, it keeps doing the first
        thing that paid off and never finds anything better. The common fix is <b>ε-greedy</b>: with probability ε it
        makes a random move instead. Q-learning still learns the values of the best play, whatever moves it actually
        made, because its target uses the best next value and not the move it will really take.
      </p>

      <QFigure />

      <p>
        Here each game starts from a random cell, so that the whole grid gets visited. Even so, with ε = 0 the agent
        settles on the +1 exit: in 20 runs of 1,000 games, its path from the start never ended at the +10. At ε = 0.1
        half the runs found the +10 path within about 510 games, at 0.3 within 470, and at 0.6 within 210, by which point
        the learned values match the exact ones from the previous topic almost to the last digit. The cost shows in the points it scores while learning. In the figure's first
        run, the last 100 games averaged 8.5 points at ε = 0.3 and 3.4 at 0.6, because so many of its moves are random.
      </p>

      <h2>From a table to a network</h2>
      <p>
        The grid has 45 cells and 4 moves, so the table has 180 numbers. A game seen through a few sensors, let alone
        through pixels, has far too many states for a table. DQN replaces the table with a network that takes the state
        and outputs one <i>Q</i> per move, trained to match the same target. Two tricks keep that training stable.
      </p>
      <p>
        <b>A replay buffer</b> stores the agent's recent moves, and each update learns from a random batch of them.
        Consecutive moves are very alike, and learning from them in order makes the network chase the latest situation.
        <b> A target network</b> is a copy of the network that computes the targets and is only updated every few hundred
        steps, so the targets don't shift every time the network learns. A common refinement, double DQN, lets the main
        network choose the next move and the target network score it, which keeps values from drifting too high.
      </p>

      <h2>In the lab</h2>
      <p>
        The DQN in <a href="#/play/games">Games</a> uses all three: a replay buffer, a target network and double DQN. Under
        More settings are the buffer size, the random steps before learning starts, the final ε and how many steps it
        takes to get there, and the steps between target network updates. Progress plots the points per game next to
        the share of random moves (ε), and Watch it play shows what the agent expects from each move at every frame.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Q-learning aprende el valor de cada jugada jugando, sin conocer las reglas del juego. DQN es la misma idea con
        una red neuronal en lugar de la tabla.
      </p>

      <h2>Aprender de cada jugada</h2>
      <p>
        <i>Q</i>(<i>s</i>, <i>a</i>) es el retorno que el agente espera si hace la jugada <i>a</i> en el estado <i>s</i> y
        después juega lo mejor que puede. Cuando estos valores están bien, jugar bien es fácil: en cada estado, elige la
        jugada con la <i>Q</i> más alta. Para aprenderlos, el agente empieza con todos los valores en 0, y después de
        cada jugada acerca el valor a lo que acaba de ver, la recompensa más el mejor valor del estado al que llegó:
      </p>
      <Update />
      <p>
        α es la tasa de aprendizaje. Los valores se propagan hacia atrás una jugada a la vez: primero aprende la jugada
        que entra a la salida, luego la anterior, y así hasta el inicio.
      </p>
      <p>
        El agente también tiene que explorar. Si siempre toma la jugada que hoy califica mejor, repite lo primero que le
        funcionó y nunca encuentra algo mejor. La solución común es <b>ε-greedy</b>: con probabilidad ε hace una jugada al
        azar. Q-learning aprende de todos modos los valores de la mejor forma de jugar, sin importar qué jugadas hizo,
        porque su objetivo usa el mejor valor siguiente y no la jugada que de verdad hará.
      </p>

      <QFigure />

      <p>
        Aquí cada juego empieza en una casilla al azar, para que se visite toda la cuadrícula. Aun así, con ε = 0 el
        agente se queda con la salida de +1: en 20 corridas de 1,000 juegos, su camino desde el inicio nunca terminó en
        el +10. Con ε = 0.1 la mitad de las corridas encontró el camino al +10 en unos 510 juegos, con 0.3 en 470, y con
        0.6 en 210, y para entonces los valores aprendidos coinciden con los exactos del tema anterior casi hasta el
        último dígito. El costo se ve en los puntos que gana mientras aprende. En la primera corrida de
        la figura, los últimos 100 juegos promediaron 8.5 puntos con ε = 0.3 y 3.4 con 0.6, porque muchas de sus jugadas
        son al azar.
      </p>

      <h2>De una tabla a una red</h2>
      <p>
        La cuadrícula tiene 45 casillas y 4 jugadas, así que la tabla tiene 180 números. Un juego visto con unos cuantos
        sensores, ya no digamos con pixeles, tiene demasiados estados para una tabla. DQN cambia la tabla por una red que
        recibe el estado y da una <i>Q</i> por jugada, entrenada para acercarse al mismo objetivo. Dos trucos mantienen
        estable ese entrenamiento.
      </p>
      <p>
        <b>Un buffer de repetición</b> guarda las jugadas recientes del agente, y cada actualización aprende de un lote
        al azar de ellas. Las jugadas seguidas se parecen mucho, y aprender de ellas en orden hace que la red persiga la
        situación más reciente. <b>Una red objetivo</b> es una copia de la red que calcula los objetivos y solo se
        actualiza cada cientos de pasos, para que los objetivos no se muevan cada vez que la red aprende. Una mejora
        común, double DQN, deja que la red principal elija la siguiente jugada y que la red objetivo la califique, lo que
        evita que los valores se inflen.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        El DQN de <a href="#/play/games">Games</a> usa las tres cosas: buffer de repetición, red objetivo y double DQN. En
        More settings están el tamaño del buffer, los pasos al azar antes de empezar a aprender, el ε final y cuántos
        pasos tarda en llegar a él, y los pasos entre actualizaciones de la red objetivo. Progress grafica los puntos por
        juego junto a la proporción de jugadas al azar (ε), y Watch it play muestra lo que el agente espera de cada
        jugada en cada cuadro.
      </p>
    </>
  )
}

const GAMES = 1000, PER_TICK = 10, GAMMA = 0.9

function QFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [eps, setEps] = useState(0.3)
  const [seed, setSeed] = useState(1)
  const [running, setRunning] = useState(false)
  const [, setTick] = useState(0)
  const q = useRef(new QLearner(seed))
  const exact = useMemo(() => solve(GAMMA, 0).V, [])
  useEffect(() => { q.current = new QLearner(seed); setRunning(false); setTick((k) => k + 1) }, [seed, eps])
  useEffect(() => {
    if (!running) return
    const id = setInterval(() => {
      for (let k = 0; k < PER_TICK && q.current.episodes < GAMES; k++) q.current.episode(eps, GAMMA, 0.5, true)
      if (q.current.episodes >= GAMES) setRunning(false)
      setTick((k) => k + 1)
    }, 30)
    return () => clearInterval(id)
  }, [running, eps])

  const L = q.current
  const values = Float64Array.from({ length: N }, (_, s) => (terminal(s) ? 0 : L.maxQ(s)))
  const policy = L.policy()
  const route = path(policy)
  const exit = SPECIAL[route[route.length - 1]]
  const recent = L.returns.slice(-100)
  const avg = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : NaN
  let gap = 0, n = 0
  for (let s = 0; s < N; s++) if (!terminal(s)) { gap += Math.abs(values[s] - exact[s]); n++ }
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => drawGrid(ctx, t, values, policy, route)

  return (
    <Figure wide caption={t_(
      'The same grid, γ = 0.9, learned by playing. Each cell shows the best Q the agent has learned there and the move it would pick; the orange line is the path it would take from the start.',
      'La misma cuadrícula, γ = 0.9, aprendida jugando. Cada casilla muestra la mejor Q que el agente aprendió ahí y la jugada que elegiría; la línea naranja es el camino que tomaría desde el inicio.')}>
      <div className="lfig-controls">
        <Slider label={t_('Random moves ε', 'Jugadas al azar ε')} value={eps} min={0} max={0.6} step={0.05} onChange={setEps} show={(v) => v.toFixed(2)} />
        <button className="primary" onClick={() => setRunning((r) => !r)} disabled={L.episodes >= GAMES}>{running ? t_('Pause', 'Pausa') : t_('Play games', 'Jugar')}</button>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('Start over', 'Empezar de nuevo')}</button>
      </div>
      <Plot w={GRID_W} h={GRID_H} draw={draw} deps={[L.episodes, seed, eps]} label={t_('Learned values', 'Valores aprendidos')} />
      <Readout items={[
        [t_('Games played', 'Juegos jugados'), `${L.episodes} / ${GAMES}`],
        [t_('Path from the start ends at', 'El camino desde el inicio termina en'), exit ? (exit.r > 0 ? `+${exit.r}` : String(exit.r)) : '–'],
        [t_('Points per game, last 100', 'Puntos por juego, últimos 100'), Number.isFinite(avg) ? avg.toFixed(2) : '–'],
        [t_('Average gap from the exact values', 'Diferencia promedio con los valores exactos'), (gap / n).toFixed(3)],
      ]} />
    </Figure>
  )
}
