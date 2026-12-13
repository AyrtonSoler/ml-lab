import { useMemo, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Rnn() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Eq = () => (
  <math display="block">
    <msub><mi>h</mi><mi>t</mi></msub><mo>=</mo><mi>tanh</mi><mo>(</mo>
    <mi>W</mi><msub><mi>h</mi><mrow><mi>t</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>+</mo>
    <mi>U</mi><msub><mi>x</mi><mi>t</mi></msub><mo>+</mo><mi>b</mi><mo>)</mo>
    <mspace width="2em" />
    <msub><mi>y</mi><mi>t</mi></msub><mo>=</mo><mi>V</mi><msub><mi>h</mi><mi>t</mi></msub>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Text, speech, prices and sensor readings arrive as sequences, where the order matters and the length varies. A
        recurrent network reads a sequence one step at a time and carries a memory from each step to the next.
      </p>

      <h2>One step at a time</h2>
      <p>
        At each step the network combines the new input <i>x</i><sub>t</sub> with its memory from the step before,
        called the hidden state <i>h</i><sub>t−1</sub>, and produces a new hidden state. An output, such as a guess of
        the next character, is read from that state:
      </p>
      <Eq />
      <p>
        The same weights <i>W</i>, <i>U</i> and <i>V</i> are used at every step, the way a convolution uses the same
        filter at every position. That lets one network handle sequences of any length. Drawn out over time, a recurrent
        network is a very deep network with one layer per step, all sharing their weights.
      </p>

      <RnnFigure />

      <p>
        The figure has a network with a single memory unit and one weight, <i>w</i>, for the memory. The solid line is
        the memory. With <i>w</i> = 0.5 the pulse is forgotten within a few steps; near 1 it fades slowly. Above 1 the
        memory holds, because tanh caps it before it can grow.
      </p>
      <p>
        The dashed line asks a different question: how much the memory at each step would change if the first pulse
        changed a little. That number is also the size of the gradient that training sends back from that step to the
        first pulse. Each step multiplies it by <i>w</i> and by the slope of tanh. It lasts longest around <i>w</i> = 1, about 20
        steps before it falls below 0.1. Below 1 it shrinks at every step. Above 1, where the memory holds, it falls
        even faster: at 1.5 it is below 0.1 after 5 steps, because tanh sits near its limit, where its slope is almost
        zero. Holding a value and passing a gradient back are different things. This is the vanishing gradient problem
        again, this time across steps instead of layers.
      </p>

      <h2>Training</h2>
      <p>
        Training unrolls the network over the sequence and runs backpropagation through all the steps, which is called
        backpropagation through time. Gradients can explode as well as vanish, so they are usually clipped to a maximum
        size. Long texts are cut into windows of, say, a hundred characters, and the gradient is not carried across
        windows.
      </p>
      <p>
        Simple recurrent networks struggle to link events more than ten or twenty steps apart, which is why LSTM and GRU
        cells replaced them. They also have to read in order, one step after another, so they can't use a GPU as well
        as a transformer, which looks at all positions at once.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/seq">Sequences</a> trains an RNN, an LSTM, a GRU or a transformer on text (predicting the
        next character), on a time series (predicting the next value) or on images read row by row. During a run, the
        Inside the network tab shows the network's memory as it reads: one row per memory neuron, one column per step of
        the input. Gradient clipping is on by default.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        El texto, la voz, los precios y las lecturas de sensores llegan como secuencias, donde el orden importa y la
        longitud cambia. Una red recurrente lee una secuencia un paso a la vez y lleva una memoria de cada paso al
        siguiente.
      </p>

      <h2>Un paso a la vez</h2>
      <p>
        En cada paso la red combina la nueva entrada <i>x</i><sub>t</sub> con su memoria del paso anterior, llamada
        estado oculto <i>h</i><sub>t−1</sub>, y produce un nuevo estado oculto. Una salida, como una apuesta por el
        siguiente carácter, se lee de ese estado:
      </p>
      <Eq />
      <p>
        Los mismos pesos <i>W</i>, <i>U</i> y <i>V</i> se usan en cada paso, igual que una convolución usa el mismo
        filtro en cada posición. Eso permite que una sola red maneje secuencias de cualquier longitud. Desplegada en el
        tiempo, una red recurrente es una red muy profunda con una capa por paso, todas compartiendo sus pesos.
      </p>

      <RnnFigure />

      <p>
        La figura tiene una red con una sola unidad de memoria y un peso, <i>w</i>, para la memoria. La línea sólida es
        la memoria. Con <i>w</i> = 0.5 el pulso se olvida en unos pocos pasos; cerca de 1 se desvanece despacio. Arriba
        de 1 la memoria se sostiene, porque tanh la limita antes de que pueda crecer.
      </p>
      <p>
        La línea punteada hace otra pregunta: cuánto cambiaría la memoria en cada paso si el primer pulso cambiara un
        poco. Ese número también es el tamaño del gradiente que el entrenamiento manda de regreso desde ese paso hasta el
        primer pulso. Cada paso lo multiplica por <i>w</i> y por la pendiente de tanh. Dura más alrededor de <i>w</i> = 1, unos 20
        pasos antes de bajar de 0.1. Abajo de 1 se encoge en cada paso. Arriba de 1, donde la memoria se sostiene, cae
        todavía más rápido: con 1.5 baja de 0.1 después de 5 pasos, porque tanh está cerca de su límite, donde su
        pendiente es casi cero. Sostener un valor y pasar un gradiente de regreso son cosas distintas. Es otra vez el
        problema de los gradientes que se desvanecen, esta vez entre pasos en vez de entre capas.
      </p>

      <h2>Entrenamiento</h2>
      <p>
        El entrenamiento despliega la red sobre la secuencia y corre la retropropagación por todos los pasos, lo que se
        llama retropropagación a través del tiempo. Los gradientes pueden explotar además de desvanecerse, así que
        normalmente se recortan a un tamaño máximo. Los textos largos se cortan en ventanas de, digamos, cien
        caracteres, y el gradiente no pasa de una ventana a otra.
      </p>
      <p>
        Las redes recurrentes simples batallan para relacionar eventos a más de diez o veinte pasos de distancia, y por
        eso las celdas LSTM y GRU las reemplazaron. Además tienen que leer en orden, un paso tras otro, así que no
        aprovechan una GPU tan bien como un transformer, que mira todas las posiciones a la vez.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/seq">Sequences</a> entrena una RNN, una LSTM, una GRU o un transformer con texto
        (prediciendo el siguiente carácter), con una serie de tiempo (prediciendo el siguiente valor) o con imágenes
        leídas fila por fila. Durante una corrida, la pestaña Inside the network muestra la memoria de la red mientras
        lee: una fila por neurona de memoria, una columna por paso de la entrada. El recorte del gradiente está activado
        por defecto.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: a single memory unit */

const T = 40, PULSE = 0.5
const BOX = { x0: 56, x1: 640, y0: 60, y1: 250 }

function run(w: number, pulses: Set<number>) {
  const first = Math.min(...pulses)
  const h: number[] = [], eff: (number | null)[] = []
  let prev = 0, e = 0
  for (let t = 0; t < T; t++) {
    const x = pulses.has(t) ? PULSE : 0
    const cur = Math.tanh(w * prev + x)
    const slope = 1 - cur * cur
    if (t === first) e = slope; else if (t > first) e *= w * slope
    h.push(cur); eff.push(t >= first ? e : null)
    prev = cur
  }
  return { h, eff, first }
}

function RnnFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [w, setW] = useState(0.9)
  const [pulses, setPulses] = useState<Set<number>>(new Set([3]))
  const { h, eff, first } = useMemo(() => run(w, pulses.size ? pulses : new Set([3])), [w, pulses])
  const colors = [col('c1'), col('c2')]

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX, [-0.5, T - 0.5], [0, 1], t_('step', 'paso'), t_('value', 'valor'))
    // input strip above the plot
    const bw = (sx(1) - sx(0)) * 0.7
    ctx.font = '13px system-ui, sans-serif'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'
    ctx.fillStyle = t.muted; ctx.fillText(t_('input', 'entrada'), BOX.x0 - 8, 30)
    for (let s = 0; s < T; s++) {
      ctx.fillStyle = pulses.has(s) ? t.text : rgb(t.series[0], 0.15)
      const hgt = pulses.has(s) ? 30 : 6
      ctx.fillRect(sx(s) - bw / 2, 44 - hgt, bw, hgt)
    }
    ctx.lineWidth = 2
    ctx.strokeStyle = colors[0]; ctx.beginPath(); h.forEach((v, s) => (s ? ctx.lineTo(sx(s), sy(v)) : ctx.moveTo(sx(s), sy(v)))); ctx.stroke()
    ctx.strokeStyle = colors[1]; ctx.setLineDash([6, 4]); ctx.beginPath()
    let started = false
    eff.forEach((v, s) => { if (v === null) return; if (started) ctx.lineTo(sx(s), sy(v)); else { ctx.moveTo(sx(s), sy(v)); started = true } })
    ctx.stroke(); ctx.setLineDash([])
  }
  const onPointer = (px: number, py: number, kind: string) => {
    if (kind !== 'down' || py > 50) return
    const s = Math.round(((px - BOX.x0) / (BOX.x1 - BOX.x0)) * T - 0.5)
    if (s < 0 || s >= T) return
    setPulses((p) => { const n = new Set(p); if (n.has(s)) { if (n.size > 1) n.delete(s) } else n.add(s); return n })
  }
  const below = eff.findIndex((v, s) => v !== null && s > first && v < 0.1)

  return (
    <Figure wide caption={t_(
      'Top: the input, zero except for the pulses; click the strip to add or remove one. Solid line: the memory h at each step. Dashed line: how much the memory at each step depends on the first pulse, which is also the gradient training would send back to it.',
      'Arriba: la entrada, cero excepto en los pulsos; haz clic en la franja para agregar o quitar uno. Línea sólida: la memoria h en cada paso. Línea punteada: cuánto depende la memoria en cada paso del primer pulso, que también es el gradiente que el entrenamiento le mandaría de regreso.')}>
      <div className="lfig-controls">
        <Slider label={t_('Memory weight w', 'Peso de la memoria w')} value={w} min={0} max={1.5} step={0.05} onChange={setW} show={(v) => v.toFixed(2)} />
        <button onClick={() => setPulses(new Set([3]))}>{t_('One pulse', 'Un pulso')}</button>
      </div>
      <Plot w={660} h={290} draw={draw} deps={[h, eff, pulses, lang]} label={t_('Memory of a single recurrent unit', 'Memoria de una sola unidad recurrente')} onPointer={onPointer} />
      <div className="lfig-legend">
        <span><i style={{ background: colors[0] }} />{t_('Memory h', 'Memoria h')}</span>
        <span><i style={{ background: colors[1] }} />{t_('Effect of the first pulse', 'Efecto del primer pulso')}</span>
      </div>
      <Readout items={[
        [t_('Memory at step 20', 'Memoria en el paso 20'), h[20].toFixed(3)],
        [t_('Effect of the first pulse at step 20', 'Efecto del primer pulso en el paso 20'), (eff[20] ?? 0).toExponential(1)],
        [t_('Effect falls below 0.1 after', 'El efecto baja de 0.1 después de'), below < 0 ? '–' : t_(`${below - first} steps`, `${below - first} pasos`)],
      ]} />
    </Figure>
  )
}
