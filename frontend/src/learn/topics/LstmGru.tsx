import { useMemo, useState } from 'react'
import { col, rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes } from '../figure'
import { tr, useLearnLang } from '../lang'

export function LstmGru() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Eq = () => (
  <math display="block">
    <msub><mi>c</mi><mi>t</mi></msub><mo>=</mo><msub><mi>f</mi><mi>t</mi></msub><mo>⊙</mo><msub><mi>c</mi><mrow><mi>t</mi><mo>−</mo><mn>1</mn></mrow></msub>
    <mo>+</mo><msub><mi>i</mi><mi>t</mi></msub><mo>⊙</mo><msub><mi>g</mi><mi>t</mi></msub>
    <mspace width="2em" />
    <msub><mi>h</mi><mi>t</mi></msub><mo>=</mo><msub><mi>o</mi><mi>t</mi></msub><mo>⊙</mo><mi>tanh</mi><mo>(</mo><msub><mi>c</mi><mi>t</mi></msub><mo>)</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        LSTM and GRU cells are recurrent units built to keep information for hundreds of steps. They do it with gates:
        small switches that decide, at every step, what to write into memory, what to keep and what to let out.
      </p>

      <h2>The cell and its gates</h2>
      <p>
        An LSTM, short for long short-term memory, has a second memory besides the hidden state: the cell state
        <i> c</i>. Each step updates it like this:
      </p>
      <Eq />
      <p>
        The three gates are numbers between 0 and 1, one per memory unit, each computed by a sigmoid from the current
        input and the previous hidden state with its own weights. The <b>forget gate</b> <i>f</i> decides how much of
        the old cell to keep. The <b>input gate</b> <i>i</i> decides how much of the new candidate <i>g</i> to write.
        The <b>output gate</b> <i>o</i> decides how much of the cell to show as the hidden state.
      </p>
      <p>
        The important part is how the cell changes: it is multiplied by <i>f</i> and something is added to it. It does
        not go through a weight matrix and a tanh at every step, as the memory of a simple RNN does. With the forget
        gate at 1 and the input gate at 0, the value passes from one step to the next unchanged, and so does its
        gradient.
      </p>

      <LstmFigure />

      <p>
        The gates in the figure are set by hand, to show what they can do. With the forget gate at 1 between events,
        the cell keeps 0.8 exactly from step 4 until it is replaced at step 18, while the memory of a simple RNN, fed
        the same values, shrinks at every step. Lower the forget gate to 0.9 and the cell fades too. In a trained LSTM
        nobody sets the gates: they come from the input through learned weights, and the network learns when to open
        and close them.
      </p>

      <h2>GRU</h2>
      <p>
        The GRU, or gated recurrent unit, is a simpler design. It has no separate cell and no output gate. An
        <b> update gate</b> decides how much of the memory to replace with a new candidate, which plays the role of the
        LSTM's forget and input gates together, and a <b>reset gate</b> decides how much of the old memory goes into
        that candidate. It has three sets of weights instead of four, so about a quarter fewer parameters, and on most
        tasks it does about as well as an LSTM. Trying both is cheap.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/seq">Sequences</a> offers LSTM and GRU as architectures. In the Inside the network tab,
        below the memory map, a chart shows how open each gate is at every step of the input, averaged over the neurons
        of the first layer: input, forget and output for an LSTM, reset and update for a GRU.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Las celdas LSTM y GRU son unidades recurrentes hechas para conservar información durante cientos de pasos. Lo
        logran con compuertas: interruptores chicos que deciden, en cada paso, qué escribir en la memoria, qué conservar
        y qué dejar salir.
      </p>

      <h2>La celda y sus compuertas</h2>
      <p>
        Una LSTM, siglas de long short-term memory (memoria larga de corto plazo), tiene una segunda memoria además del
        estado oculto: el estado de celda <i>c</i>. Cada paso lo actualiza así:
      </p>
      <Eq />
      <p>
        Las tres compuertas son números entre 0 y 1, uno por unidad de memoria, cada uno calculado con una sigmoide a
        partir de la entrada actual y el estado oculto anterior, con sus propios pesos. La <b>compuerta de olvido</b>
        {' '}<i>f</i> decide cuánto de la celda vieja conservar. La <b>compuerta de entrada</b> <i>i</i> decide cuánto del
        nuevo candidato <i>g</i> escribir. La <b>compuerta de salida</b> <i>o</i> decide cuánto de la celda mostrar como
        estado oculto.
      </p>
      <p>
        Lo importante es cómo cambia la celda: se multiplica por <i>f</i> y se le suma algo. No pasa por una matriz de
        pesos y una tanh en cada paso, como la memoria de una RNN simple. Con la compuerta de olvido en 1 y la de entrada
        en 0, el valor pasa de un paso al siguiente sin cambios, y su gradiente también.
      </p>

      <LstmFigure />

      <p>
        Las compuertas de la figura están puestas a mano, para mostrar lo que pueden hacer. Con la compuerta de olvido en
        1 entre eventos, la celda conserva exactamente 0.8 desde el paso 4 hasta que se reemplaza en el paso 18, mientras
        que la memoria de una RNN simple, alimentada con los mismos valores, se encoge en cada paso. Baja la compuerta de
        olvido a 0.9 y la celda también se desvanece. En una LSTM entrenada nadie pone las compuertas: salen de la
        entrada a través de pesos aprendidos, y la red aprende cuándo abrirlas y cerrarlas.
      </p>

      <h2>GRU</h2>
      <p>
        La GRU, o unidad recurrente con compuertas, es un diseño más simple. No tiene celda aparte ni compuerta de
        salida. Una <b>compuerta de actualización</b> decide cuánto de la memoria reemplazar con un nuevo candidato, lo
        que hace el papel de las compuertas de olvido y de entrada de la LSTM juntas, y una <b>compuerta de reinicio</b>
        {' '}decide cuánto de la memoria vieja entra en ese candidato. Tiene tres juegos de pesos en vez de cuatro, así que
        cerca de una cuarta parte menos de parámetros, y en la mayoría de las tareas funciona más o menos igual que una
        LSTM. Probar las dos es barato.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/seq">Sequences</a> ofrece LSTM y GRU como arquitecturas. En la pestaña Inside the network,
        debajo del mapa de memoria, una gráfica muestra qué tan abierta está cada compuerta en cada paso de la entrada,
        promediada sobre las neuronas de la primera capa: entrada, olvido y salida para una LSTM, reinicio y
        actualización para una GRU.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: hand-set gates on a short stream of events */

const T = 40
type Ev = { kind: 'write'; v: number } | { kind: 'read' } | { kind: 'clear' }
const EVENTS: Record<number, Ev> = { 4: { kind: 'write', v: 0.8 }, 12: { kind: 'read' }, 18: { kind: 'write', v: -0.6 }, 26: { kind: 'read' }, 30: { kind: 'clear' }, 36: { kind: 'read' } }
const W = 660, LABEL = 96, GROW = 20

function simulate(fBase: number) {
  const gates = { i: [] as number[], f: [] as number[], o: [] as number[] }
  const cell: number[] = [], rnn: number[] = []
  let c = 0, h = 0
  for (let t = 0; t < T; t++) {
    const e = EVENTS[t]
    const write = e?.kind === 'write', clear = e?.kind === 'clear', read = e?.kind === 'read'
    const f = write || clear ? 0 : fBase, i = write ? 1 : 0, o = read ? 1 : 0
    c = f * c + i * (write ? e.v : 0)
    h = Math.tanh(0.9 * h + (write ? e.v : 0))
    gates.i.push(i); gates.f.push(f); gates.o.push(o); cell.push(c); rnn.push(h)
  }
  return { gates, cell, rnn }
}

function LstmFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [fBase, setF] = useState(1)
  const { gates, cell, rnn } = useMemo(() => simulate(fBase), [fBase])
  const colors = [col('c1'), col('c2')]
  const top = 8, lineTop = top + 4 * GROW + 18
  const BOX = { x0: LABEL, x1: W - 12, y0: lineTop, y1: lineTop + 170 }
  const H = BOX.y1 + 44

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const cw = (BOX.x1 - BOX.x0) / T
    ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle'
    const rows: [string, number[] | null][] = [[t_('events', 'eventos'), null], [t_('input gate', 'entrada'), gates.i], [t_('forget gate', 'olvido'), gates.f], [t_('output gate', 'salida'), gates.o]]
    rows.forEach(([name, vals], r) => {
      const y = top + r * GROW
      ctx.fillStyle = t.muted; ctx.textAlign = 'right'; ctx.fillText(name, LABEL - 8, y + GROW / 2)
      for (let s = 0; s < T; s++) {
        const x = BOX.x0 + s * cw
        if (vals) { ctx.fillStyle = rgb(t.series[0], 0.08 + 0.85 * vals[s]); ctx.fillRect(x + 1, y + 2, cw - 2, GROW - 4) }
        else {
          const e = EVENTS[s]
          if (!e) continue
          ctx.fillStyle = t.text; ctx.textAlign = 'center'
          ctx.fillText(e.kind === 'write' ? `W ${e.v}` : e.kind === 'read' ? 'R' : 'C', x + cw / 2, y + GROW / 2)
        }
      }
    })
    const { sx, sy } = axes(ctx, t, BOX, [-0.5, T - 0.5], [-1, 1], t_('step', 'paso'), t_('memory', 'memoria'))
    ctx.lineWidth = 2
    const line = (v: number[], c: string, dash: number[]) => {
      ctx.strokeStyle = c; ctx.setLineDash(dash); ctx.beginPath()
      v.forEach((y, s) => (s ? ctx.lineTo(sx(s), sy(y)) : ctx.moveTo(sx(s), sy(y)))); ctx.stroke(); ctx.setLineDash([])
    }
    line(rnn, colors[1], [6, 4]); line(cell, colors[0], [])
  }
  const read = (s: number) => `${cell[s].toFixed(2)}, ${rnn[s].toFixed(2)}`

  return (
    <Figure wide caption={t_(
      'A stream of 40 steps with three kinds of events: W writes a value, R reads the memory, C clears it. The strips show the LSTM gates, more intense where open. Below, the LSTM cell and, for comparison, the memory of a simple RNN given the same values.',
      'Una secuencia de 40 pasos con tres tipos de evento: W escribe un valor, R lee la memoria, C la borra. Las franjas muestran las compuertas de la LSTM, más intensas donde están abiertas. Abajo, la celda de la LSTM y, para comparar, la memoria de una RNN simple que recibe los mismos valores.')}>
      <div className="lfig-controls">
        <Slider label={t_('Forget gate between events', 'Compuerta de olvido entre eventos')} value={fBase} min={0.8} max={1} step={0.01} onChange={setF} show={(v) => v.toFixed(2)} />
      </div>
      <Plot w={W} h={H} draw={draw} deps={[cell, rnn, lang]} label={t_('LSTM gates and memory', 'Compuertas y memoria de una LSTM')} />
      <div className="lfig-legend">
        <span><i style={{ background: colors[0] }} />{t_('LSTM cell', 'Celda de la LSTM')}</span>
        <span><i style={{ background: colors[1] }} />{t_('Simple RNN memory', 'Memoria de una RNN simple')}</span>
      </div>
      <Readout items={[
        [t_('Read at step 12: LSTM, RNN', 'Lectura en el paso 12: LSTM, RNN'), read(12)],
        [t_('Read at step 26', 'Lectura en el paso 26'), read(26)],
        [t_('Read at step 36, after clearing', 'Lectura en el paso 36, después de borrar'), read(36)],
      ]} />
    </Figure>
  )
}
