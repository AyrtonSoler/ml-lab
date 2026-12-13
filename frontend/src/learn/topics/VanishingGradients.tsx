import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, axes } from '../figure'
import { tr, useLearnLang } from '../lang'
import { deepStats, type ActName } from '../nn'

export function VanishingGradients() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Init = ({ he }: { he: boolean }) => (
  <math display="block">
    <mi>w</mi><mo>∼</mo><mi mathvariant="script">N</mi><mo>(</mo><mn>0</mn><mo>,</mo>
    <mfrac><mn>{he ? 2 : 1}</mn><msub><mi>n</mi><mtext>in</mtext></msub></mfrac><mo>)</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        In a deep network the learning signal for the first layers has to pass back through every layer above them. If
        each layer shrinks it a little, almost nothing arrives; if each one grows it, training blows up.
      </p>

      <h2>A product of many factors</h2>
      <p>
        Backpropagation multiplies the gradient, at every layer on the way back, by that layer's weights and by the
        slope of its activation. Multiply a number by 0.5 twelve times and it becomes 0.0002; multiply it by 1.5 twelve
        times and it becomes 130. The first layers of the network either barely learn or receive huge, unstable updates.
        These are the <em>vanishing</em> and <em>exploding</em> gradient problems, and for years they were the main
        reason deep networks were hard to train.
      </p>
      <p>
        Two things set the factor. The activation: the sigmoid's slope is at most 0.25, so it shrinks the gradient at
        every layer no matter what. And the size of the random starting weights: too small and both the outputs and the
        gradients fade layer after layer, too large and they grow.
      </p>

      <VgFigure />

      <h2>Starting at the right size</h2>
      <p>
        The fix for the weights is to choose their starting scale so that the spread of the values stays the same from
        layer to layer. For a layer with <i>n</i><sub>in</sub> inputs, Xavier (or Glorot) initialization, made for tanh,
        draws the weights with variance 1/<i>n</i><sub>in</sub>:
      </p>
      <Init he={false} />
      <p>
        ReLU sets half of its inputs to zero, which halves the variance at every layer, so He initialization doubles it to
        compensate:
      </p>
      <Init he />
      <p>
        In the figure, ReLU at scale 1 (Xavier) fades gradually, at √2 ≈ 1.41 (He) it stays level through every layer,
        and at 2 it explodes. Tanh stays close to level
        with scales from 1 to about 1.4. The sigmoid vanishes at every scale, which is why it is no
        longer used inside deep networks.
      </p>

      <h2>Other fixes</h2>
      <ul>
        <li><b>ReLU and its relatives</b> have a slope of 1 for positive inputs instead of a shrinking one.</li>
        <li><b>Normalization layers</b>, such as batch normalization, rescale the values at every layer while training,
          so a bad starting scale cannot compound.</li>
        <li><b>Residual connections</b> add each block's input to its output. The gradient gets a path around the block
          that multiplies by 1, so it reaches early layers even in networks with hundreds of layers.</li>
        <li><b>Gradient clipping</b> caps the size of the gradient, a simple guard against explosions, common in recurrent
          networks.</li>
      </ul>

      <h2>In the lab</h2>
      <p>
        The Inside the network tab in <a href="#/experiment/nets">Neural networks</a> has a Gradient flow chart with the
        size of the gradient in every layer on a log scale, the real version of the right-hand plot here. The lab also
        offers batch normalization and residual blocks as layers, and “Clip the gradient norm” as a training setting.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        En una red profunda la señal de aprendizaje para las primeras capas tiene que regresar por todas las capas de
        arriba. Si cada capa la encoge un poco, casi no llega nada; si cada una la agranda, el entrenamiento explota.
      </p>

      <h2>Un producto de muchos factores</h2>
      <p>
        La retropropagación multiplica el gradiente, en cada capa del camino de regreso, por los pesos de esa capa y por
        la pendiente de su activación. Multiplica un número por 0.5 doce veces y queda en 0.0002; multiplícalo por 1.5
        doce veces y queda en 130. Las primeras capas de la red casi no aprenden, o reciben actualizaciones enormes e
        inestables. Esos son los problemas de los gradientes que se <em>desvanecen</em> y que <em>explotan</em>, y por
        años fueron la razón principal de que las redes profundas fueran difíciles de entrenar.
      </p>
      <p>
        Dos cosas definen el factor. La activación: la pendiente de la sigmoide es como mucho 0.25, así que encoge el
        gradiente en cada capa pase lo que pase. Y el tamaño de los pesos iniciales al azar: muy chicos y tanto las
        salidas como los gradientes se apagan capa tras capa, muy grandes y crecen.
      </p>

      <VgFigure />

      <h2>Empezar con el tamaño correcto</h2>
      <p>
        La solución para los pesos es elegir su escala inicial de forma que la dispersión de los valores se mantenga igual
        de una capa a otra. Para una capa con <i>n</i><sub>in</sub> entradas, la inicialización Xavier (o Glorot),
        pensada para tanh, saca los pesos con varianza 1/<i>n</i><sub>in</sub>:
      </p>
      <Init he={false} />
      <p>
        ReLU pone en cero la mitad de sus entradas, lo que reduce a la mitad la varianza en cada capa, así que la
        inicialización He la duplica para compensar:
      </p>
      <Init he />
      <p>
        En la figura, ReLU con escala 1 (Xavier) se apaga poco a poco, con √2 ≈ 1.41 (He) se mantiene pareja en todas
        las capas, y con 2 explota. Tanh se mantiene casi pareja con escalas de 1 a cerca de 1.4. La sigmoide se desvanece con cualquier
        escala, y por eso ya no se usa dentro de redes profundas.
      </p>

      <h2>Otras soluciones</h2>
      <ul>
        <li><b>ReLU y sus parientes</b> tienen pendiente 1 para entradas positivas en vez de una que encoge.</li>
        <li><b>Las capas de normalización</b>, como la normalización por lotes, reescalan los valores en cada capa
          mientras se entrena, así que una mala escala inicial no se puede acumular.</li>
        <li><b>Las conexiones residuales</b> suman la entrada de cada bloque a su salida. El gradiente tiene un camino
          alrededor del bloque que multiplica por 1, así que llega a las primeras capas incluso en redes con cientos de
          capas.</li>
        <li><b>El recorte del gradiente</b> (gradient clipping) limita su tamaño, una protección simple contra las
          explosiones, común en redes recurrentes.</li>
      </ul>

      <h2>En el laboratorio</h2>
      <p>
        La pestaña Inside the network en <a href="#/experiment/nets">Neural networks</a> tiene una gráfica Gradient flow
        con el tamaño del gradiente en cada capa en escala logarítmica, la versión real de la gráfica derecha de aquí. El
        laboratorio también ofrece normalización por lotes y bloques residuales como capas, y “Clip the gradient norm”
        como ajuste de entrenamiento.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const BOXL = { x0: 50, x1: 312, y0: 12, y1: 236 }
const BOXR = { x0: 56, x1: 312, y0: 12, y1: 236 }
const ACTS: [ActName, string, string][] = [['sigmoid', 'Sigmoid', 'Sigmoide'], ['tanh', 'Tanh', 'Tanh'], ['relu', 'ReLU', 'ReLU']]

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' }
/** 0.89 stays 0.89, 0.00002 becomes 2 × 10⁻⁵ */
function sci(v: number) {
  if (v >= 0.1 && v < 100) return v.toFixed(2)
  let e = Math.floor(Math.log10(v)), m = Math.round(v / 10 ** e)
  if (m === 10) { m = 1; e++ }
  return `${m === 1 ? '' : `${m} × `}10${String(e).split('').map((c) => SUP[c]).join('')}`
}

function VgFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [act, setAct] = useState<ActName>('relu')
  const [scale, setScale] = useState(1)
  const [depth, setDepth] = useState(12)
  const stats = useMemo(() => deepStats(depth, 48, act, scale, false), [act, scale, depth])

  const bars = (ctx: CanvasRenderingContext2D, t: Theme, box: typeof BOXL, vals: number[], yr: [number, number], color: string, yLabel: string) => {
    const { sx, sy } = axes(ctx, t, box, [0.5, depth + 0.5], yr, t_('layer', 'capa'), yLabel)
    const w = Math.max(2, (sx(1) - sx(0)) * 0.7)
    vals.forEach((v, i) => {
      const y = sy(Math.max(yr[0], Math.min(yr[1], v)))
      ctx.fillStyle = color; ctx.fillRect(sx(i + 1) - w / 2, y, w, sy(yr[0]) - y)
    })
  }
  const drawStd = (ctx: CanvasRenderingContext2D, t: Theme) => bars(ctx, t, BOXL, stats.map((s) => s.std), [0, 2], rgb(t.series[0]), t_('spread of the outputs', 'dispersión de las salidas'))
  const drawGrad = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const logs = stats.map((s) => Math.log10(Math.max(1e-12, s.grad)))
    bars(ctx, t, BOXR, logs, [-12, 2], rgb(t.series[1]), t_('gradient, power of 10', 'gradiente, potencia de 10'))
  }

  const ratio = stats[0].grad / stats[depth - 1].grad
  const fmtRatio = sci(ratio)
  const named = Math.abs(scale - 1) < 0.03 ? ' (Xavier)' : Math.abs(scale - 1.41) < 0.03 ? ' (He)' : ''
  return (
    <Figure wide caption={t_(
      'A deep network with 48 units per layer and random weights. Left: how spread out each layer\'s outputs are, for a batch of random inputs (bars taller than 2 are cut off). Right: how large the gradient is when it reaches each layer on the way back from the top, on a log scale: −4 means 10⁻⁴, and each step up is ten times larger.',
      'Una red profunda con 48 unidades por capa y pesos al azar. Izquierda: qué tan dispersas están las salidas de cada capa, para un lote de entradas al azar (las barras más altas que 2 se cortan). Derecha: qué tan grande es el gradiente cuando llega a cada capa en el camino de regreso desde arriba, en escala logarítmica: −4 significa 10⁻⁴, y cada paso hacia arriba es diez veces mayor.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Activation', 'Activación')}>
          {ACTS.map(([a, en, es]) => <button key={a} className={act === a ? 'on' : ''} onClick={() => setAct(a)}>{t_(en, es)}</button>)}
        </div>
        <Slider label={t_('Starting weight scale', 'Escala de los pesos iniciales')} value={scale} min={0.5} max={2.5} step={0.01} onChange={setScale} show={(v) => `${v.toFixed(2)}${named}`} />
      </div>
      <div className="lfig-controls">
        <Slider label={t_('Layers', 'Capas')} value={depth} min={4} max={24} step={1} onChange={setDepth} />
        <button onClick={() => setScale(1)}>Xavier</button>
        <button onClick={() => setScale(1.41)}>He</button>
      </div>
      <div className="lfig-row">
        <Plot w={324} h={270} draw={drawStd} deps={[stats, lang]} label={t_('Spread of each layer\'s outputs', 'Dispersión de las salidas de cada capa')} />
        <Plot w={324} h={270} draw={drawGrad} deps={[stats, lang]} label={t_('Size of the gradient reaching each layer', 'Tamaño del gradiente que llega a cada capa')} />
      </div>
      <Readout items={[
        [t_('Gradient at layer 1 divided by the gradient at the top', 'Gradiente en la capa 1 entre el gradiente de arriba'), fmtRatio],
        [t_('Spread of the top layer', 'Dispersión de la última capa'), stats[depth - 1].std.toFixed(2)],
      ]} />
    </Figure>
  )
}
