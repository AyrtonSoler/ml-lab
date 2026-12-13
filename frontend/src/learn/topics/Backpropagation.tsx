import { useState } from 'react'
import { rgb, useTheme } from '../../theme'
import { Figure, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Backpropagation() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Chain = () => (
  <math display="block">
    <mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><msub><mi>w</mi><mn>1</mn></msub></mrow></mfrac><mo>=</mo>
    <mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><mover><mi>y</mi><mo>^</mo></mover></mrow></mfrac><mo>·</mo>
    <mfrac><mrow><mo>∂</mo><mover><mi>y</mi><mo>^</mo></mover></mrow><mrow><mo>∂</mo><mi>h</mi></mrow></mfrac><mo>·</mo>
    <mfrac><mrow><mo>∂</mo><mi>h</mi></mrow><mrow><mo>∂</mo><msub><mi>z</mi><mn>1</mn></msub></mrow></mfrac><mo>·</mo>
    <mfrac><mrow><mo>∂</mo><msub><mi>z</mi><mn>1</mn></msub></mrow><mrow><mo>∂</mo><msub><mi>w</mi><mn>1</mn></msub></mrow></mfrac>
    <mo>=</mo><mo>(</mo><mover><mi>y</mi><mo>^</mo></mover><mo>−</mo><mi>y</mi><mo>)</mo><mo>·</mo><msub><mi>w</mi><mn>2</mn></msub><mo>·</mo>
    <mo>(</mo><mn>1</mn><mo>−</mo><msup><mi>h</mi><mn>2</mn></msup><mo>)</mo><mo>·</mo><mi>x</mi>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Training needs the gradient of the loss with respect to every weight in the network, often millions of them.
        Backpropagation computes all of them in one pass backward through the network, at about the cost of one more
        forward pass.
      </p>

      <h2>The chain rule, one step at a time</h2>
      <p>
        A network is a chain of simple operations: multiply and add, apply an activation, multiply and add again,
        compare with the target. Each operation knows its own local derivative, how much its output moves when its
        input moves a little. The chain rule says the effect of a weight deep inside the chain is the product of the
        local derivatives along the way. For the tiny network in the figure, with <i>h</i> = tanh(<i>z</i>₁):
      </p>
      <Chain />
      <p>
        Backpropagation computes these products from the end. It starts at the loss, where ∂<i>L</i>/∂<i>L</i> = 1, and
        walks back one operation at a time, multiplying by each local derivative. Every gradient on the way is reused
        for everything further back, so nothing is computed twice. That reuse is what makes it cheap.
      </p>

      <BackpropFigure />

      <p>
        Read the figure from left to right for the forward pass, the values in bold, and from right to left for the
        backward pass, the gradients in orange. Each orange number is the one to its right times one local derivative.
        The gradient of a weight is the gradient arriving at its node times the value the weight multiplied, which is
        why the forward values have to be kept until the backward pass is done.
      </p>
      <p>
        Press <b>Take a step</b> a few times. Each weight moves against its gradient, and the loss drops. The last line of
        the readout checks the method: nudge <i>w</i>₁ up and down by a tiny amount, measure how the loss changes, and
        the slope matches the backpropagated gradient.
      </p>

      <h2>In real networks</h2>
      <p>
        Real layers work on vectors and matrices, and a value used in several places collects the gradients from all of
        them, added together. Nobody writes this by hand anymore: frameworks such as PyTorch record the operations during
        the forward pass and run the backward pass automatically. Keeping every intermediate value for the backward pass
        is also why training needs much more memory than just running a model.
      </p>
      <p>
        The products along the chain explain a classic problem too. If many of the local derivatives are smaller than 1,
        the product shrinks toward zero by the time it reaches the first layers, which then barely learn. That is the
        topic of vanishing gradients.
      </p>

      <h2>In the lab</h2>
      <p>
        During a run in <a href="#/experiment/nets">Neural networks</a>, the Inside the network tab shows the gradients
        that backpropagation produced: a histogram of the gradients for the selected layer, and a Gradient flow chart
        with the size of the gradient in every layer.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Entrenar necesita el gradiente de la pérdida respecto a cada peso de la red, muchas veces millones de ellos. La
        retropropagación los calcula todos en una sola pasada hacia atrás por la red, con un costo parecido al de una
        pasada más hacia adelante.
      </p>

      <h2>La regla de la cadena, un paso a la vez</h2>
      <p>
        Una red es una cadena de operaciones simples: multiplicar y sumar, aplicar una activación, multiplicar y sumar
        otra vez, comparar con el objetivo. Cada operación conoce su derivada local, cuánto se mueve su salida cuando su
        entrada se mueve un poco. La regla de la cadena dice que el efecto de un peso dentro de la cadena es el producto
        de las derivadas locales en el camino. Para la red pequeña de la figura, con <i>h</i> = tanh(<i>z</i>₁):
      </p>
      <Chain />
      <p>
        La retropropagación calcula esos productos desde el final. Empieza en la pérdida, donde ∂<i>L</i>/∂<i>L</i> = 1,
        y camina hacia atrás una operación a la vez, multiplicando por cada derivada local. Cada gradiente en el camino se
        reutiliza para todo lo que está más atrás, así que nada se calcula dos veces. Esa reutilización es lo que la hace
        barata.
      </p>

      <BackpropFigure />

      <p>
        Lee la figura de izquierda a derecha para la pasada hacia adelante, los valores en negritas, y de derecha a
        izquierda para la pasada hacia atrás, los gradientes en naranja. Cada número naranja es el que está a su derecha
        por una derivada local. El gradiente de un peso es el gradiente que llega a su nodo por el valor que ese peso
        multiplicó, y por eso hay que guardar los valores de la pasada hacia adelante hasta terminar la de regreso.
      </p>
      <p>
        Presiona <b>Dar un paso</b> varias veces. Cada peso se mueve en contra de su gradiente, y la pérdida baja. La
        última línea de la lectura comprueba el método: mueve <i>w</i>₁ un poquito hacia arriba y hacia abajo, mide cómo
        cambia la pérdida, y la pendiente coincide con el gradiente retropropagado.
      </p>

      <h2>En redes reales</h2>
      <p>
        Las capas reales trabajan con vectores y matrices, y un valor que se usa en varios lugares junta los gradientes de
        todos ellos, sumados. Ya nadie escribe esto a mano: frameworks como PyTorch registran las operaciones durante la
        pasada hacia adelante y corren la pasada hacia atrás solos. Guardar cada valor intermedio para la pasada de
        regreso también es la razón por la que entrenar necesita mucha más memoria que solo usar un modelo.
      </p>
      <p>
        Los productos a lo largo de la cadena también explican un problema clásico. Si muchas de las derivadas locales
        son menores que 1, el producto se encoge hacia cero para cuando llega a las primeras capas, que entonces casi no
        aprenden. Ese es el tema de los gradientes que se desvanecen.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Durante una corrida en <a href="#/experiment/nets">Neural networks</a>, la pestaña Inside the network muestra
        los gradientes que produjo la retropropagación: un histograma de los gradientes de la capa elegida, y una gráfica
        Gradient flow con el tamaño del gradiente en cada capa.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: a two-weight network, forward and backward */

type W4 = { w1: number; b1: number; w2: number; b2: number }
const START: W4 = { w1: 0.8, b1: -0.2, w2: -0.6, b2: 0.1 }

function run(p: W4, x: number, y: number) {
  const z1 = p.w1 * x + p.b1, h = Math.tanh(z1), yh = p.w2 * h + p.b2, L = 0.5 * (yh - y) ** 2
  const dyh = yh - y, dh = dyh * p.w2, dz1 = dh * (1 - h * h)
  return { z1, h, yh, L, dyh, dh, dz1, g: { w1: dz1 * x, b1: dz1, w2: dyh * h, b2: dyh } }
}

function BackpropFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const T = useTheme()
  const [x, setX] = useState(1.5)
  const [y, setY] = useState(0.8)
  const [p, setP] = useState<W4>(START)
  const [steps, setSteps] = useState(0)
  const r = run(p, x, y)
  const eps = 1e-4
  const numeric = (run({ ...p, w1: p.w1 + eps }, x, y).L - run({ ...p, w1: p.w1 - eps }, x, y).L) / (2 * eps)

  const step = () => {
    const lr = 0.2
    setP((q) => { const g = run(q, x, y).g; return { w1: q.w1 - lr * g.w1, b1: q.b1 - lr * g.b1, w2: q.w2 - lr * g.w2, b2: q.b2 - lr * g.b2 } })
    setSteps((s) => s + 1)
  }

  const f = (v: number) => (Math.abs(v) < 0.0005 ? '0.000' : v.toFixed(3))
  const grad = rgb(T.series[1])
  // node: label, value, gradient, x position
  const nodes: [string, number, number, number][] = [
    ['x', x, NaN, 36], ['z₁', r.z1, r.dz1, 168], ['h', r.h, r.dh, 300], ['ŷ', r.yh, r.dyh, 432], ['L', r.L, 1, 560],
  ]
  const params: [string, number, number, number][] = [
    ['w₁', p.w1, r.g.w1, 116], ['b₁', p.b1, r.g.b1, 220], ['w₂', p.w2, r.g.w2, 380], ['b₂', p.b2, r.g.b2, 484],
  ]
  const ops = [[102, 'w₁·x + b₁'], [234, 'tanh'], [366, 'w₂·h + b₂'], [496, '½(ŷ − y)²']] as const

  return (
    <Figure caption={t_(
      'A network with one input, one hidden unit and one output, trained on a single example. Bold numbers are values from the forward pass; orange numbers are gradients of the loss from the backward pass. The four weights at the top get their gradients from the nodes they feed.',
      'Una red con una entrada, una unidad oculta y una salida, entrenada con un solo ejemplo. Los números en negritas son los valores de la pasada hacia adelante; los naranjas son los gradientes de la pérdida de la pasada hacia atrás. Los cuatro pesos de arriba reciben sus gradientes de los nodos a los que alimentan.')}>
      <div className="lfig-controls">
        <Slider label={t_('Input x', 'Entrada x')} value={x} min={-2} max={2} step={0.1} onChange={(v) => setX(v)} show={(v) => v.toFixed(1)} />
        <Slider label={t_('Target y', 'Objetivo y')} value={y} min={-1} max={1} step={0.1} onChange={(v) => setY(v)} show={(v) => v.toFixed(1)} />
      </div>
      <div className="lfig-controls">
        <button className="primary" onClick={step}>{t_('Take a step', 'Dar un paso')}</button>
        <button onClick={() => { setP(START); setSteps(0) }}>{t_('Reset the weights', 'Reiniciar los pesos')}</button>
      </div>
      <svg className="bp-svg" viewBox="0 0 600 236" role="img" aria-label={t_('Computation graph with values and gradients', 'Grafo de cómputo con valores y gradientes')}>
        {nodes.slice(0, -1).map(([, , , nx], i) => (
          <line key={i} x1={nx + 30} y1={150} x2={nodes[i + 1][3] - 30} y2={150} stroke={T.muted} strokeWidth="1.5" markerEnd="url(#bp-arrow)" />
        ))}
        {params.map(([, , , px], i) => (
          <line key={i} x1={px} y1={62} x2={i < 2 ? 168 : 432} y2={124} stroke={T.muted} strokeWidth="1" strokeDasharray="3 3" />
        ))}
        <defs><marker id="bp-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill={T.muted} /></marker></defs>
        {ops.map(([ox, label]) => <text key={label} x={ox} y={141} textAnchor="middle" fill={T.muted} fontSize="14">{label}</text>)}
        {nodes.map(([label, v, g, nx]) => (
          <g key={label}>
            <rect x={nx - 30} y={126} width="60" height="48" rx="8" fill={T.panel} stroke={T.text} strokeWidth="1.5" />
            <text x={nx} y={146} textAnchor="middle" fill={T.muted} fontSize="14">{label}</text>
            <text x={nx} y={166} textAnchor="middle" fill={T.text} fontSize="15" fontWeight="600">{f(v)}</text>
            {Number.isFinite(g) && <text x={nx} y={197} textAnchor="middle" fill={grad} fontSize="14">∂L = {f(g)}</text>}
          </g>
        ))}
        {params.map(([label, v, g, px]) => (
          <g key={label}>
            <text x={px} y={22} textAnchor="middle" fill={T.muted} fontSize="14">{label} = <tspan fill={T.text} fontWeight="600">{v.toFixed(2)}</tspan></text>
            <text x={px} y={42} textAnchor="middle" fill={grad} fontSize="14">{f(g)}</text>
          </g>
        ))}
        <text x={560} y={224} textAnchor="middle" fill={T.muted} fontSize="14">y = {y.toFixed(1)}</text>
      </svg>
      <Readout items={[
        [t_('Loss', 'Pérdida'), r.L.toFixed(4)],
        [t_('Steps taken', 'Pasos dados'), String(steps)],
        [t_('Gradient of w₁ by backpropagation', 'Gradiente de w₁ por retropropagación'), r.g.w1.toFixed(5)],
        [t_('By nudging w₁ ± 0.0001', 'Moviendo w₁ ± 0.0001'), numeric.toFixed(5)],
      ]} />
    </Figure>
  )
}
