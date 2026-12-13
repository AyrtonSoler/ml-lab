import { useEffect, useMemo, useRef, useState } from 'react'
import { rgb, useTheme, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, accuracy, drawPoints, drawRegions, frame, makeData, sx, sy, type Shape } from '../plane'

export function Neuron() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Eq = () => (
  <math display="block">
    <mi>z</mi><mo>=</mo><msub><mi>w</mi><mn>1</mn></msub><msub><mi>x</mi><mn>1</mn></msub><mo>+</mo>
    <msub><mi>w</mi><mn>2</mn></msub><msub><mi>x</mi><mn>2</mn></msub><mo>+</mo><mo>⋯</mo><mo>+</mo><mi>b</mi>
    <mspace width="2em" />
    <mtext>output</mtext><mo>=</mo><mi>f</mi><mo>(</mo><mi>z</mi><mo>)</mo>
  </math>
)
const EqEs = () => (
  <math display="block">
    <mi>z</mi><mo>=</mo><msub><mi>w</mi><mn>1</mn></msub><msub><mi>x</mi><mn>1</mn></msub><mo>+</mo>
    <msub><mi>w</mi><mn>2</mn></msub><msub><mi>x</mi><mn>2</mn></msub><mo>+</mo><mo>⋯</mo><mo>+</mo><mi>b</mi>
    <mspace width="2em" />
    <mtext>salida</mtext><mo>=</mo><mi>f</mi><mo>(</mo><mi>z</mi><mo>)</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        A neural network is built from one small piece repeated many times: the artificial neuron. On its own it does
        very little, which is exactly why it is worth understanding before stacking thousands of them.
      </p>

      <h2>What one neuron computes</h2>
      <p>
        A neuron takes some numbers as input, multiplies each by a <em>weight</em>, adds them up together with a
        <em> bias</em>, and passes the total through an <em>activation function</em> <i>f</i>:
      </p>
      <Eq />
      <p>
        The weights say how much each input matters and in which direction; the bias shifts the result up or down. The
        activation bends the output. With the sigmoid, which squeezes any number into the range 0 to 1, a single neuron
        is exactly the logistic regression from an earlier topic.
      </p>

      <NeuronFigure />

      <h2>A neuron draws one line</h2>
      <p>
        With two inputs, the points where <i>z</i> = 0 form a straight line, and the output is above one half on one
        side and below on the other. Changing the weights turns the line; changing the bias slides it. The size of the
        weights sets how sharp the change is across the line. Training finds the weights and bias that put the line
        where the classes divide, by gradient descent on the loss.
      </p>
      <p>
        That is also the limit. Switch the figure to the four squares, where opposite corners share a class. No single
        line separates them, and no setting of the sliders, or amount of training, gets past about 75%. This problem
        (it is called XOR) was a famous argument against neural networks in 1969. The answer is to combine several
        neurons in layers, which is the subject of the next topics.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/play/2d">2D network</a> in Playground draws a small network as it trains, with each weight as a line
        whose color shows its sign and whose strength shows its size, and each neuron lit by how active it is. Set the
        hidden layers to a single layer of 2 and train on the spirals to see how little a few neurons can do.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una red neuronal está hecha de una pieza chica repetida muchas veces: la neurona artificial. Por sí sola hace muy
        poco, y justo por eso vale la pena entenderla antes de apilar miles de ellas.
      </p>

      <h2>Lo que calcula una neurona</h2>
      <p>
        Una neurona recibe algunos números de entrada, multiplica cada uno por un <em>peso</em>, los suma junto con un
        <em> sesgo</em> (bias) y pasa el total por una <em>función de activación</em> <i>f</i>:
      </p>
      <EqEs />
      <p>
        Los pesos dicen cuánto importa cada entrada y en qué dirección; el sesgo mueve el resultado hacia arriba o hacia
        abajo. La activación dobla la salida. Con la sigmoide, que aprieta cualquier número al rango de 0 a 1, una sola
        neurona es exactamente la regresión logística de un tema anterior.
      </p>

      <NeuronFigure />

      <h2>Una neurona traza una recta</h2>
      <p>
        Con dos entradas, los puntos donde <i>z</i> = 0 forman una línea recta, y la salida queda arriba de un medio de
        un lado y abajo del otro. Cambiar los pesos gira la línea; cambiar el sesgo la desliza. El tamaño de los pesos
        define qué tan brusco es el cambio al cruzar la línea. El entrenamiento encuentra los pesos y el sesgo que ponen
        la línea donde se dividen las clases, con descenso de gradiente sobre la pérdida.
      </p>
      <p>
        Ese también es su límite. Cambia la figura a los cuatro cuadrantes, donde las esquinas opuestas comparten clase.
        Ninguna línea recta los separa, y ningún ajuste de los controles, ni ningún entrenamiento, pasa de cerca de 75%.
        Este problema (se llama XOR) fue un argumento famoso contra las redes neuronales en 1969. La respuesta es
        combinar varias neuronas en capas, que es el tema de los siguientes temas.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/play/2d">2D network</a> en Playground dibuja una red chica mientras entrena, con cada peso como una
        línea cuyo color muestra su signo y cuya intensidad muestra su tamaño, y cada neurona iluminada según qué tan
        activa está. Pon una sola capa oculta de 2 y entrena con las espirales para ver lo poco que logran unas cuantas
        neuronas.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const sig = (z: number) => 1 / (1 + Math.exp(-z))

function NeuronDiagram({ w1, w2, b, x, out }: { w1: number; w2: number; b: number; x: [number, number]; out: number }) {
  const T = useTheme()
  const edge = (w: number) => ({ stroke: rgb(T.series[w >= 0 ? 0 : 1]), strokeWidth: 1 + Math.min(6, Math.abs(w) * 1.2) })
  return (
    <svg className="neuron-svg" viewBox="0 0 420 120" role="img" aria-label="x1 and x2 feed one neuron">
      <line x1="62" y1="30" x2="200" y2="60" {...edge(w1)} />
      <line x1="62" y1="90" x2="200" y2="60" {...edge(w2)} />
      <line x1="240" y1="60" x2="330" y2="60" stroke={T.text} strokeWidth="2" />
      <circle cx="44" cy="30" r="18" fill={T.panel} stroke={T.muted} />
      <circle cx="44" cy="90" r="18" fill={T.panel} stroke={T.muted} />
      <circle cx="220" cy="60" r="24" fill={T.panel} stroke={T.text} strokeWidth="2" />
      <text x="44" y="35" textAnchor="middle" fill={T.text} fontSize="13">x₁</text>
      <text x="44" y="95" textAnchor="middle" fill={T.text} fontSize="13">x₂</text>
      <text x="220" y="65" textAnchor="middle" fill={T.text} fontSize="14">σ</text>
      <text x="128" y="34" textAnchor="middle" fill={T.muted} fontSize="13">w₁ = {w1.toFixed(1)}</text>
      <text x="128" y="100" textAnchor="middle" fill={T.muted} fontSize="13">w₂ = {w2.toFixed(1)}</text>
      <text x="220" y="104" textAnchor="middle" fill={T.muted} fontSize="13">b = {b.toFixed(1)}</text>
      <text x="44" y="61" textAnchor="middle" fill={T.muted} fontSize="12">{x[0].toFixed(2)}, {x[1].toFixed(2)}</text>
      <text x="336" y="65" fill={T.text} fontSize="14">{out.toFixed(3)}</text>
    </svg>
  )
}

function NeuronFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('blobs')
  const [w, setW] = useState({ w1: 1, w2: 3, b: 0 })
  const [q, setQ] = useState<[number, number]>([0.5, 0.3])
  const [training, setTraining] = useState(false)
  const cur = useRef(w)
  cur.current = w

  const pts = useMemo(() => {
    if (shape === 'xor') return makeData('xor', 120, 5)
    return makeData('blobs', 180, 4, 1.1).filter((p) => p.c !== 2).map((p) => ({ ...p, y: p.y + (p.c ? 0.25 : -0.1) }))
  }, [shape])

  useEffect(() => {
    if (!training) return
    let n = 0
    const id = setInterval(() => {
      let { w1, w2, b } = cur.current
      for (let k = 0; k < 10; k++) {
        let g1 = 0, g2 = 0, gb = 0
        for (const p of pts) { const e = sig(w1 * p.x + w2 * p.y + b) - p.c; g1 += e * p.x; g2 += e * p.y; gb += e }
        w1 -= (1.5 * g1) / pts.length; w2 -= (1.5 * g2) / pts.length; b -= (1.5 * gb) / pts.length
      }
      const clip = (v: number) => Math.max(-8, Math.min(8, v))
      setW({ w1: clip(w1), w2: clip(w2), b: clip(b) })
      if (++n >= 60) setTraining(false)
    }, 30)
    return () => clearInterval(id)
  }, [training, pts])

  const predict = (x: number, y: number) => { const o = sig(w.w1 * x + w.w2 * y + w.b); return [1 - o, o] }
  const acc = accuracy(predict, pts)
  const z = w.w1 * q[0] + w.w2 * q[1] + w.b

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, predict, 5)
    drawPoints(ctx, t, pts, false, 4)
    // the line z = 0
    const { x0, x1, y0, y1 } = PLANE.box
    ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, x1 - x0, y1 - y0); ctx.clip()
    ctx.beginPath()
    if (Math.abs(w.w2) > 1e-6) {
      const yAt = (x: number) => -(w.w1 * x + w.b) / w.w2
      ctx.moveTo(x0, sy(yAt(sx.inv(x0)))); ctx.lineTo(x1, sy(yAt(sx.inv(x1))))
    } else if (Math.abs(w.w1) > 1e-6) { const xv = -w.b / w.w1; ctx.moveTo(sx(xv), y0); ctx.lineTo(sx(xv), y1) }
    ctx.strokeStyle = t.text; ctx.lineWidth = 2; ctx.stroke()
    ctx.beginPath(); ctx.moveTo(sx(q[0]) - 7, sy(q[1])); ctx.lineTo(sx(q[0]) + 7, sy(q[1])); ctx.moveTo(sx(q[0]), sy(q[1]) - 7); ctx.lineTo(sx(q[0]), sy(q[1]) + 7)
    ctx.lineWidth = 2.5; ctx.stroke()
    ctx.restore()
    frame(ctx, t)
  }

  const set = (k: 'w1' | 'w2' | 'b') => (v: number) => { setTraining(false); setW((o) => ({ ...o, [k]: v })) }
  return (
    <Figure caption={t_(
      'One neuron with a sigmoid. Its inputs are the two coordinates of a point. The background is its output, orange near 1 and blue near 0, and the line is where the output is exactly one half. In the diagram, blue weights are positive and orange ones negative, thicker when larger. Click the plane to move the cross and see the output there.',
      'Una neurona con sigmoide. Sus entradas son las dos coordenadas de un punto. El fondo es su salida, naranja cerca de 1 y azul cerca de 0, y la línea es donde la salida es exactamente un medio. En el diagrama, los pesos azules son positivos y los naranjas negativos, más gruesos entre más grandes. Haz clic en el plano para mover la cruz y ver la salida ahí.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={shape === 'blobs' ? 'on' : ''} onClick={() => setShape('blobs')}>{t_('Two groups', 'Dos grupos')}</button>
          <button className={shape === 'xor' ? 'on' : ''} onClick={() => setShape('xor')}>{t_('Four squares', 'Cuatro cuadrantes')}</button>
        </div>
        <button className="primary" onClick={() => setTraining((v) => !v)}>{training ? t_('Pause', 'Pausa') : t_('Train', 'Entrenar')}</button>
      </div>
      <div className="lfig-controls">
        <Slider label="w₁" value={w.w1} min={-8} max={8} step={0.1} onChange={set('w1')} show={(v) => v.toFixed(1)} />
        <Slider label="w₂" value={w.w2} min={-8} max={8} step={0.1} onChange={set('w2')} show={(v) => v.toFixed(1)} />
        <Slider label="b" value={w.b} min={-8} max={8} step={0.1} onChange={set('b')} show={(v) => v.toFixed(1)} />
      </div>
      <NeuronDiagram w1={w.w1} w2={w.w2} b={w.b} x={q} out={sig(z)} />
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[w, q, pts, lang]} label={t_('The output of one neuron over the plane', 'La salida de una neurona sobre el plano')}
        onPointer={(px, py, kind) => { if (kind !== 'up') setQ([sx.inv(px), sy.inv(py)]) }} />
      <Readout items={[
        [t_('z at the cross', 'z en la cruz'), z.toFixed(2)],
        [t_('Output at the cross', 'Salida en la cruz'), sig(z).toFixed(3)],
        [t_('Accuracy', 'Exactitud'), `${Math.round(acc * 100)}%`],
      ]} />
    </Figure>
  )
}
