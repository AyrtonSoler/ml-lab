import { useEffect, useMemo, useRef, useState } from 'react'
import { col, type Theme } from '../../theme'
import { Figure, Plot, Readout, axes } from '../figure'
import { tr, useLearnLang } from '../lang'
import { DeepNet } from '../nn'
import { PLANE, drawPoints, drawRegions, frame, makeData } from '../plane'

export function Residual() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Eq = () => (
  <math display="block">
    <msub><mi>h</mi><mtext>out</mtext></msub><mo>=</mo><msub><mi>h</mi><mtext>in</mtext></msub><mo>+</mo>
    <mi>F</mi><mo>(</mo><msub><mi>h</mi><mtext>in</mtext></msub><mo>)</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Stacking more layers should never make a network worse: the extra layers could just pass their input through
        unchanged. In practice, before 2015, very deep networks trained worse than shallower ones, even on their own
        training data. Residual connections fixed that, and networks went from about 20 layers to more than 100.
      </p>

      <h2>Add the input back</h2>
      <p>
        A residual block computes something, <i>F</i>, from its input, usually two convolutions or dense layers, and then
        adds the input back to the result:
      </p>
      <Eq />
      <p>
        The block no longer has to produce the whole output, only a change to its input. If the best thing a block can
        do is nothing, it only has to learn <i>F</i> = 0, and small weights do that. A plain layer would have to learn
        the identity exactly, which is much harder.
      </p>
      <p>
        The addition also helps backpropagation. The gradient that reaches the end of a block passes back to its start
        through two paths: through <i>F</i>, where it gets multiplied by weights and activation slopes, and straight
        along the shortcut, unchanged. Even if the path through <i>F</i> shrinks it, the shortcut carries it to the
        earliest layers.
      </p>

      <ResFigure />

      <p>
        The figure trains two networks of the same size on the spiral, with 12 units in every block. In the plain one
        each block replaces its input; in the residual one each block adds to it. With 2 blocks both learn the spiral.
        With 10, the plain network gets there slowly and unsteadily. With 20 or 30 it does not learn at all and stays
        near 50%, a coin flip, while the residual network reaches 100% in well under 100 steps. The readout shows why: with 20 blocks, on the first step, the gradient that reaches the first block is about 50 times larger in the residual network.
      </p>

      <h2>Where they are used</h2>
      <p>
        ResNets, the image networks that introduced the idea, stack dozens of blocks of two 3 × 3 convolutions with batch
        normalization. When a block changes the number of channels or the size of the map, the shortcut gets a 1 × 1
        convolution so the two sides can still be added. Transformers use the same trick around every attention and
        feed-forward layer, which is part of why they can be so deep.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> has a Residual block that wraps a few inner layers and adds its
        input to their output, with a 1 × 1 convolution on the shortcut when the shapes differ. The Mini-ResNet
        template stacks three of them. Train it next to a plain network of similar depth and compare the Gradient flow
        charts.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Apilar más capas nunca debería empeorar una red: las capas extra podrían simplemente dejar pasar su entrada sin
        cambios. En la práctica, antes de 2015, las redes muy profundas entrenaban peor que las menos profundas, incluso
        con sus propios datos de entrenamiento. Las conexiones residuales lo arreglaron, y las redes pasaron de unas 20
        capas a más de 100.
      </p>

      <h2>Sumar de vuelta la entrada</h2>
      <p>
        Un bloque residual calcula algo, <i>F</i>, a partir de su entrada, normalmente dos convoluciones o capas densas, y
        luego le suma la entrada al resultado:
      </p>
      <Eq />
      <p>
        El bloque ya no tiene que producir toda la salida, solo un cambio sobre su entrada. Si lo mejor que puede hacer
        un bloque es nada, solo tiene que aprender <i>F</i> = 0, y eso se logra con pesos chicos. Una capa simple tendría
        que aprender la identidad exacta, lo cual es mucho más difícil.
      </p>
      <p>
        La suma también ayuda a la retropropagación. El gradiente que llega al final de un bloque regresa a su inicio
        por dos caminos: por <i>F</i>, donde se multiplica por pesos y pendientes de activación, y directo por el atajo,
        sin cambios. Aunque el camino por <i>F</i> lo encoja, el atajo lo lleva hasta las primeras capas.
      </p>

      <ResFigure />

      <p>
        La figura entrena dos redes del mismo tamaño con la espiral, con 12 unidades en cada bloque. En la simple cada
        bloque reemplaza su entrada; en la residual cada bloque le suma algo. Con 2 bloques las dos aprenden la espiral.
        Con 10, la red simple llega despacio y de forma inestable. Con 20 o 30 no aprende nada y se queda cerca de 50%,
        como lanzar una moneda, mientras que la residual llega a 100% en mucho menos de 100 pasos. La lectura muestra por qué: con 20 bloques, en el primer paso, el gradiente que llega al primer bloque es unas 50 veces más grande en la red residual.
      </p>

      <h2>Dónde se usan</h2>
      <p>
        Las ResNets, las redes de imágenes que introdujeron la idea, apilan decenas de bloques de dos convoluciones de
        3 × 3 con normalización por lotes. Cuando un bloque cambia el número de canales o el tamaño del mapa, el atajo
        lleva una convolución de 1 × 1 para que los dos lados se puedan seguir sumando. Los transformers usan el mismo
        truco alrededor de cada capa de atención y de cada capa densa, y es parte de por qué pueden ser tan profundos.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> tiene un Residual block que envuelve algunas capas internas y
        suma su entrada a la salida de ellas, con una convolución de 1 × 1 en el atajo cuando las formas no coinciden. La
        plantilla Mini-ResNet apila tres. Entrénala junto a una red simple de profundidad parecida y compara las
        gráficas Gradient flow.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const DEPTHS = [2, 10, 20, 30]
const STEPS = 200
const LBOX = { x0: 56, x1: 640, y0: 12, y1: 180 }

function ResFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [depth, setDepth] = useState(20)
  const pts = useMemo(() => makeData('spiral', 150, 7, 1), [])
  const nets = useRef<[DeepNet, DeepNet]>([new DeepNet(depth, 12, false, 'tanh', 3), new DeepNet(depth, 12, true, 'tanh', 3)])
  const hist = useRef<[number[], number[]]>([[], []])
  const firstGrad = useRef<[number, number]>([0, 0])
  const [running, setRunning] = useState(false)
  const [, setTick] = useState(0)
  const reset = () => {
    nets.current = [new DeepNet(depth, 12, false, 'tanh', 3), new DeepNet(depth, 12, true, 'tanh', 3)]
    hist.current = [[], []]; firstGrad.current = [0, 0]; setTick((t) => t + 1)
  }
  useEffect(() => { reset(); setRunning(false) }, [depth]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!running) return
    const id = setInterval(() => {
      for (let k = 0; k < 4 && hist.current[0].length < STEPS; k++) {
        nets.current.forEach((n, i) => {
          hist.current[i].push(n.step(pts, 0.01))
          if (hist.current[i].length === 1) firstGrad.current[i] = n.firstGrad
        })
      }
      if (hist.current[0].length >= STEPS) setRunning(false)
      setTick((t) => t + 1)
    }, 30)
    return () => clearInterval(id)
  }, [running, pts])

  const [plain, res] = nets.current
  const steps = hist.current[0].length
  const colors = [col('c3'), col('c4')]
  const region = (net: DeepNet) => (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, (x, y) => net.predict([x, y]), 10)
    drawPoints(ctx, t, pts, false, 4)
    frame(ctx, t)
  }
  const drawLoss = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, LBOX, [0, STEPS], [0, 0.8], t_('training step', 'paso de entrenamiento'), t_('loss', 'pérdida'))
    hist.current.forEach((h, i) => {
      ctx.beginPath(); h.forEach((v, s) => (s ? ctx.lineTo(sx(s + 1), sy(Math.min(0.8, v))) : ctx.moveTo(sx(1), sy(Math.min(0.8, v)))))
      ctx.strokeStyle = colors[i]; ctx.lineWidth = 2; ctx.stroke()
    })
  }
  const pct = (v: number) => `${Math.round(v * 100)}%`
  const g = (v: number) => (steps ? v.toExponential(0) : '–')

  return (
    <Figure wide caption={t_(
      'Two networks with the same number of blocks and weights, trained side by side on the spiral. The backgrounds show what each one predicts. Below, the training loss of both; 0.69 is what guessing gets.',
      'Dos redes con el mismo número de bloques y de pesos, entrenadas lado a lado con la espiral. Los fondos muestran lo que predice cada una. Abajo, la pérdida de entrenamiento de las dos; 0.69 es lo que se obtiene adivinando.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Blocks', 'Bloques')}>
          {DEPTHS.map((d) => <button key={d} className={depth === d ? 'on' : ''} onClick={() => setDepth(d)}>{t_(`${d} blocks`, `${d} bloques`)}</button>)}
        </div>
        <button className="primary" onClick={() => { if (steps >= STEPS) reset(); setRunning((r) => !r) }}>{running ? t_('Pause', 'Pausa') : t_('Train both', 'Entrenar las dos')}</button>
        <button onClick={() => { setRunning(false); reset() }}>{t_('Start over', 'Empezar de nuevo')}</button>
      </div>
      <div className="lfig-row">
        <div>
          <p className="lfig-sub">{t_('Plain', 'Simple')}</p>
          <Plot w={PLANE.w} h={PLANE.h} draw={region(plain)} deps={[steps, plain, lang]} label={t_('Plain network', 'Red simple')} />
        </div>
        <div>
          <p className="lfig-sub">{t_('Residual', 'Residual')}</p>
          <Plot w={PLANE.w} h={PLANE.h} draw={region(res)} deps={[steps, res, lang]} label={t_('Residual network', 'Red residual')} />
        </div>
      </div>
      <Plot w={660} h={220} draw={drawLoss} deps={[steps, depth, lang]} label={t_('Training loss of both networks', 'Pérdida de entrenamiento de las dos redes')} />
      <div className="lfig-legend">
        <span><i style={{ background: colors[0] }} />{t_('Plain', 'Simple')}</span>
        <span><i style={{ background: colors[1] }} />{t_('Residual', 'Residual')}</span>
      </div>
      <Readout items={[
        [t_('Steps', 'Pasos'), `${steps} / ${STEPS}`],
        [t_('Accuracy: plain, residual', 'Exactitud: simple, residual'), `${pct(plain.accuracy(pts))}, ${pct(res.accuracy(pts))}`],
        [t_('Gradient at the first block on the first step: plain, residual', 'Gradiente en el primer bloque en el primer paso: simple, residual'), `${g(firstGrad.current[0])}, ${g(firstGrad.current[1])}`],
      ]} />
    </Figure>
  )
}
