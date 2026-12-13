import { useMemo, useState } from 'react'
import type { Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { GRID_H, GRID_W, SPECIAL, START, drawGrid, path, solve } from '../rl'

export function RlBasics() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Return = () => (
  <math display="block">
    <mi>G</mi><mo>=</mo><msub><mi>r</mi><mn>1</mn></msub><mo>+</mo><mi>γ</mi><msub><mi>r</mi><mn>2</mn></msub><mo>+</mo>
    <msup><mi>γ</mi><mn>2</mn></msup><msub><mi>r</mi><mn>3</mn></msub><mo>+</mo><mo>…</mo>
  </math>
)
const Bellman = () => (
  <math display="block">
    <mi>V</mi><mo>(</mo><mi>s</mi><mo>)</mo><mo>=</mo><munder><mi>max</mi><mi>a</mi></munder>
    <munder><mo>∑</mo><mrow><mi>s</mi><mo>′</mo></mrow></munder><mi>p</mi><mo>(</mo><mi>s</mi><mo>′</mo><mo>|</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo>)</mo>
    <mo>[</mo><mi>r</mi><mo>+</mo><mi>γ</mi><mi>V</mi><mo>(</mo><mi>s</mi><mo>′</mo><mo>)</mo><mo>]</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        In reinforcement learning nobody hands over the right answers. An agent acts, the world answers with rewards,
        and the agent has to work out which actions lead to the most reward over time.
      </p>

      <h2>The loop</h2>
      <p>
        At each step the agent sees the <b>state</b> of the world, picks an <b>action</b>, and gets back a
        <b> reward</b> and the next state. One game from start to finish is an <b>episode</b>. The rule the agent uses to
        pick actions is its <b>policy</b>, and the goal is a policy that collects as much reward as it can. A reward
        that comes later is usually worth a little less, so what the agent adds up is the <b>return</b>:
      </p>
      <Return />
      <p>
        The discount γ, between 0 and 1, sets how far ahead the agent looks. With γ = 0.9 a reward 10 steps away counts
        for about a third of its size; with γ = 0.5, for a thousandth.
      </p>

      <h2>The value of a state</h2>
      <p>
        The value <i>V</i>(<i>s</i>) of a state is the return the agent can expect from there if it plays as well as
        possible. It satisfies a simple rule, the Bellman equation: a state is worth the best action's reward plus the
        discounted value of where that action leads.
      </p>
      <Bellman />
      <p>
        When the rules of the world are known, as in the figure, you can compute every value by applying this rule to
        every cell over and over until nothing changes. This is called value iteration, and the best move in each cell
        is then the one that leads to the highest value.
      </p>

      <BasicsFigure />

      <p>
        Two exits end the game: +1 four moves from the start, and +10 nine moves away, past a row of pits worth −10. At
        γ = 0.6 the agent takes the small exit, because 10 points eight steps later are worth less than 1 point three
        steps later. From γ = 0.65 up it walks along the pits to the +10. With the slip, a move sometimes goes sideways,
        so walking right next to the pits becomes risky: at 0.1 the agent moves one row up and takes 11 moves, and it
        needs γ = 0.8 before the +10 is worth it.
      </p>
      <p>
        Most real problems don't come with their rules written down, and the states are far too many to list. The next
        topics learn values or policies by playing instead.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/play/games">Games</a> in Playground has three: Cart and pole (+1 for every step the pole stays up, 500
        at most), Snake (+10 for food, −10 for a crash) and Catch (+1 for fruit, −1 for a rock). The discount γ is under
        More settings. Watch it play replays the agent's latest game, with what it senses and what it decides at every
        frame.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        En el aprendizaje por refuerzo nadie entrega las respuestas correctas. Un agente actúa, el mundo le responde con
        recompensas, y el agente tiene que descubrir qué acciones llevan a la mayor recompensa con el tiempo.
      </p>

      <h2>El ciclo</h2>
      <p>
        En cada paso el agente ve el <b>estado</b> del mundo, elige una <b>acción</b>, y recibe una
        <b> recompensa</b> y el siguiente estado. Un juego de principio a fin es un <b>episodio</b>. La regla que usa el
        agente para elegir acciones es su <b>política</b>, y la meta es una política que junte toda la recompensa que
        pueda. Una recompensa que llega después normalmente vale un poco menos, así que lo que el agente suma es el
        <b> retorno</b>:
      </p>
      <Return />
      <p>
        El descuento γ, entre 0 y 1, fija qué tan lejos mira el agente. Con γ = 0.9 una recompensa a 10 pasos cuenta por
        cerca de un tercio de su tamaño; con γ = 0.5, por una milésima.
      </p>

      <h2>El valor de un estado</h2>
      <p>
        El valor <i>V</i>(<i>s</i>) de un estado es el retorno que el agente puede esperar desde ahí si juega lo mejor
        posible. Cumple una regla simple, la ecuación de Bellman: un estado vale la recompensa de la mejor acción más el
        valor descontado de a donde lleva esa acción.
      </p>
      <Bellman />
      <p>
        Cuando se conocen las reglas del mundo, como en la figura, se puede calcular cada valor aplicando esta regla a
        cada casilla una y otra vez hasta que nada cambie. Se llama iteración de valores, y la mejor jugada en cada
        casilla es entonces la que lleva al valor más alto.
      </p>

      <BasicsFigure />

      <p>
        Dos salidas terminan el juego: +1 a cuatro movimientos del inicio, y +10 a nueve, pasando junto a una fila de
        pozos que valen −10. Con γ = 0.6 el agente toma la salida chica, porque 10 puntos ocho pasos después valen menos
        que 1 punto tres pasos después. De γ = 0.65 para arriba camina junto a los pozos hasta el +10. Con el
        resbalón, a veces un movimiento sale de lado, así que caminar pegado a los pozos se vuelve arriesgado: con 0.1 el
        agente sube una fila y hace 11 movimientos, y necesita γ = 0.8 para que el +10 valga la pena.
      </p>
      <p>
        La mayoría de los problemas reales no traen sus reglas por escrito, y los estados son demasiados para
        enlistarlos. Los siguientes temas aprenden valores o políticas jugando.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/play/games">Games</a> en Playground tiene tres: Cart and pole (+1 por cada paso que el palo sigue
        arriba, 500 como máximo), Snake (+10 por comida, −10 por chocar) y Catch (+1 por fruta, −1 por piedra). El
        descuento γ está en More settings. Watch it play repite el último juego del agente, con lo que percibe y lo que
        decide en cada cuadro.
      </p>
    </>
  )
}

function BasicsFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [gamma, setGamma] = useState(0.9)
  const [slip, setSlip] = useState(0)
  const { V, policy } = useMemo(() => solve(gamma, slip), [gamma, slip])
  const route = useMemo(() => path(policy), [policy])
  const last = route[route.length - 1], exit = SPECIAL[last]
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => drawGrid(ctx, t, V, policy, route)
  return (
    <Figure wide caption={t_(
      'Each cell shows its value, with stronger blue for more, and an arrow for the best move from it. The orange line is the path from the start (dot) when every move goes where intended.',
      'Cada casilla muestra su valor, con un azul más intenso cuanto más alto, y una flecha con la mejor jugada desde ahí. La línea naranja es el camino desde el inicio (punto) cuando cada movimiento sale como se quiso.')}>
      <div className="lfig-controls">
        <Slider label={t_('Discount γ', 'Descuento γ')} value={gamma} min={0.5} max={0.99} step={0.01} onChange={setGamma} show={(v) => v.toFixed(2)} />
        <Slider label={t_('Chance a move slips sideways', 'Probabilidad de resbalar de lado')} value={slip} min={0} max={0.2} step={0.05} onChange={setSlip} show={(v) => v.toFixed(2)} />
      </div>
      <Plot w={GRID_W} h={GRID_H} draw={draw} deps={[V, policy, route]} label={t_('Grid world', 'Mundo de casillas')} />
      <Readout items={[
        [t_('The path ends at', 'El camino termina en'), exit ? (exit.r > 0 ? `+${exit.r}` : String(exit.r)) : '–'],
        [t_('Moves', 'Movimientos'), String(route.length - 1)],
        [t_('Value of the start', 'Valor del inicio'), V[START].toFixed(2)],
      ]} />
    </Figure>
  )
}
