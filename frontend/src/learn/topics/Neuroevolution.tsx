import { useEffect, useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, LogSlider, Plot, Readout, dot, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, frame, sx, sy } from '../plane'
import { fitness, generation, startPop, type Ind } from '../rl'

export function Neuroevolution() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        Neuroevolution trains networks without gradients. It tries many of them, keeps the ones that play best, and
        fills the next round with copies changed a little at random.
      </p>

      <h2>A generation</h2>
      <p>
        Each network in the population plays a few games, and its average score is its fitness. The best few, the
        elites, pass to the next generation unchanged, so the best result so far is never lost. Every other place is
        filled by picking three networks at random, taking the best of the three as the parent, and adding a small random
        number, of size σ, to each of its weights. Then the new population plays, and the cycle repeats.
      </p>
      <p>
        Nothing in this needs a gradient, or even a score that changes smoothly. The score can come from a whole game,
        be noisy, or depend on a single win at the end. And every network plays on its own, so a population spreads
        easily over many processors.
      </p>

      <EvoFigure />

      <p>
        The figure has networks with just two weights, so each one is a point and its fitness is the height of the
        ground. The population starts in the bottom left corner, next to a low hill of height 6; a higher hill of height
        10 sits further away. With small mutations the population climbs the nearest hill and stays there: in 20 runs of
        60 generations, none with σ of 0.15 or less reached the high hill. With σ = 0.2, 9 of the 20 did, and with 0.3
        all of them. Large mutations have a price, though: the population scatters around the top,
        so its average stays far below its best. In the figure's first run with σ = 0.3 the best network reaches 10.00
        and the average only 6.02; with σ = 0.1 they are 6.01 and 5.64.
      </p>
      <p>
        Real networks have thousands or millions of weights, not two. Random changes in that many directions waste most
        of their effort, which is why gradients usually win for large networks. Neuroevolution stays useful for small
        networks, for scores that give no gradient, and for searching over things a gradient can't reach, such as the
        shape of the network itself.
      </p>

      <h2>In the lab</h2>
      <p>
        Choose Neuroevolution in <a href="#/play/games">Games</a>. Population and Generations are on the first screen; the
        elites, the mutation size σ and the games per individual are under More settings. Progress shows the score per
        generation and a Population chart with one bar per network, best first, where the green bars are the elites.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La neuroevolución entrena redes sin gradientes. Prueba muchas, se queda con las que mejor juegan, y llena la
        siguiente ronda con copias cambiadas un poco al azar.
      </p>

      <h2>Una generación</h2>
      <p>
        Cada red de la población juega unos cuantos juegos, y su puntaje promedio es su aptitud. Las mejores, la élite,
        pasan a la siguiente generación sin cambios, así que nunca se pierde el mejor resultado hasta ahora. Cada lugar
        restante se llena eligiendo tres redes al azar, tomando la mejor de las tres como madre, y sumando a cada uno de
        sus pesos un número aleatorio pequeño, de tamaño σ. Luego la nueva población juega, y el ciclo se repite.
      </p>
      <p>
        Nada de esto necesita un gradiente, ni siquiera un puntaje que cambie con suavidad. El puntaje puede venir de un
        juego entero, tener ruido, o depender de un solo triunfo al final. Y cada red juega por su cuenta, así que una
        población se reparte fácilmente entre muchos procesadores.
      </p>

      <EvoFigure />

      <p>
        La figura tiene redes de solo dos pesos, así que cada una es un punto y su aptitud es la altura del terreno. La
        población empieza en la esquina inferior izquierda, junto a una colina baja de altura 6; una colina más alta, de
        10, está más lejos. Con mutaciones chicas la población sube la colina más cercana y ahí se queda: en 20 corridas
        de 60 generaciones, ninguna con σ de 0.15 o menos llegó a la colina alta. Con σ = 0.2 llegaron 9 de las 20, y con
        0.3 todas. Pero las mutaciones grandes tienen un precio: la población se dispersa alrededor
        de la cima, así que su promedio queda muy abajo de su mejor red. En la primera corrida de la figura con σ = 0.3 la
        mejor red llega a 10.00 y el promedio solo a 6.02; con σ = 0.1 son 6.01 y 5.64.
      </p>
      <p>
        Las redes reales tienen miles o millones de pesos, no dos. Los cambios al azar en tantas direcciones desperdician
        casi todo su esfuerzo, y por eso los gradientes suelen ganar en redes grandes. La neuroevolución sigue siendo útil
        para redes chicas, para puntajes que no dan gradiente, y para buscar cosas que un gradiente no alcanza, como la
        forma misma de la red.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Elige Neuroevolution en <a href="#/play/games">Games</a>. Population y Generations están en la primera pantalla;
        la élite, el tamaño de mutación σ y los juegos por individuo están en More settings. Progress muestra el puntaje
        por generación y una gráfica Population con una barra por red, de mejor a peor, donde las barras verdes son la
        élite.
      </p>
    </>
  )
}

const POP = 30, ELITES = 3, GENS = 60

function EvoFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [sigma, setSigma] = useState(0.1)
  const [seed, setSeed] = useState(1)
  const [state, setState] = useState(() => ({ pop: startPop(POP, 1), gen: 0, r: mulberry32(1) }))
  const [running, setRunning] = useState(false)
  useEffect(() => { setState({ pop: startPop(POP, seed), gen: 0, r: mulberry32(seed) }); setRunning(false) }, [seed, sigma])
  const next = () => setState((s) => (s.gen >= GENS ? s : { ...s, pop: generation(s.pop, ELITES, sigma, s.r), gen: s.gen + 1 }))
  useEffect(() => {
    if (!running) return
    if (state.gen >= GENS) { setRunning(false); return }
    const id = setTimeout(next, 120)
    return () => clearTimeout(id)
  }, [running, state.gen]) // eslint-disable-line react-hooks/exhaustive-deps

  const fit = state.pop.map(([x, y]) => fitness(x, y))
  const order = fit.map((_, i) => i).sort((a, b) => fit[b] - fit[a])
  const elite = new Set(order.slice(0, ELITES))
  const land = useMemo(() => {
    const cells: [number, number, number][] = []
    for (let px = PLANE.box.x0; px < PLANE.box.x1; px += 8) for (let py = PLANE.box.y0; py < PLANE.box.y1; py += 8) {
      const x = -1.5 + ((px + 4 - PLANE.box.x0) / (PLANE.box.x1 - PLANE.box.x0)) * 3, y = 1 - ((py + 4 - PLANE.box.y0) / (PLANE.box.y1 - PLANE.box.y0)) * 2
      cells.push([px, py, fitness(x, y)])
    }
    return cells
  }, [])
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    for (const [px, py, f] of land) { ctx.fillStyle = rgb(t.series[0], (f / 10) * 0.6); ctx.fillRect(px, py, 8, 8) }
    frame(ctx, t)
    ctx.font = '13px system-ui, sans-serif'; ctx.fillStyle = t.text; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
    ctx.fillText('6', sx(-0.7), sy(-0.3)); ctx.fillText('10', sx(0.3), sy(0.3))
    state.pop.forEach((p: Ind, i) => dot(ctx, sx(p[0]), sy(p[1]), elite.has(i) ? 6 : 4, rgb(t.series[1]), elite.has(i) ? t.text : t.panel))
  }
  const mean = fit.reduce((a, b) => a + b, 0) / fit.length

  return (
    <Figure wide caption={t_(
      'Each dot is a network with two weights, placed by their values on a landscape where stronger blue means a higher score. The numbers mark the tops of the two hills. The larger dots with a ring are the elites.',
      'Cada punto es una red con dos pesos, colocada según sus valores sobre un terreno donde un azul más intenso es un puntaje más alto. Los números marcan las cimas de las dos colinas. Los puntos más grandes con anillo son la élite.')}>
      <div className="lfig-controls">
        <LogSlider label={t_('Mutation size σ', 'Tamaño de mutación σ')} value={sigma} lo={0.02} hi={0.4} onChange={setSigma} digits={2} />
        <button className="primary" onClick={() => setRunning((r) => !r)} disabled={state.gen >= GENS}>{running ? t_('Pause', 'Pausa') : t_('Evolve', 'Evolucionar')}</button>
        <button onClick={next} disabled={running || state.gen >= GENS}>{t_('One generation', 'Una generación')}</button>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('New start', 'Nuevo inicio')}</button>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[state, lang]} label={t_('Population on the landscape', 'Población sobre el terreno')} />
      <Readout items={[
        [t_('Generation', 'Generación'), `${state.gen} / ${GENS}`],
        [t_('Best score', 'Mejor puntaje'), fit[order[0]].toFixed(2)],
        [t_('Average score', 'Puntaje promedio'), mean.toFixed(2)],
      ]} />
    </Figure>
  )
}
