import { useMemo, useState } from 'react'
import { type Theme } from '../../theme'
import { Figure, Plot, Readout } from '../figure'
import { tr, useLearnLang } from '../lang'
import { Net, accuracyNet, useTrainer, type ActName } from '../nn'
import { PLANE, drawPoints, drawRegions, frame, makeData, sx, sy, type Shape } from '../plane'

export function Layers() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        One neuron draws one line. Put several side by side and you get a layer; feed one layer into another and the
        lines combine into curves, rings and spirals.
      </p>

      <h2>A layer</h2>
      <p>
        A layer is a group of neurons that all receive the same inputs, each with its own weights. A layer of 16 units
        on two inputs draws 16 different lines across the plane, and its output is 16 numbers that say how far each
        point sits on each side of each line. The layer has turned the original coordinates into new features.
      </p>
      <p>
        The next layer does the same thing to those 16 numbers. Since its inputs are already bent by the first layer's
        activations, its own lines, drawn in that new space, turn into curves when you look back at the plane. That is
        the core idea of deep learning: every layer builds features out of the features below it, and the last layer
        only has to draw a simple boundary in a space where the classes have become easy to split.
      </p>

      <LayersFigure />

      <h2>Width and depth</h2>
      <p>
        In the figure, start with no hidden layer on the spiral: a single line, stuck around 70%. One layer of 4 units
        can only combine four lines and does not do much better. With 16 units it carves out the spiral within a few
        hundred steps. Two layers of 8 solve it too, in a different way: the second layer draws its boundaries on the
        features the first one built, not on the raw coordinates.
      </p>
      <p>
        In theory, one hidden layer with enough units can approximate any reasonable function. In practice, depth is far
        more economical: shapes that would need an enormous single layer are built from a few modest ones. Depth has
        costs too. Deeper networks are harder to train, because the learning signal has to pass back through every
        layer, which is the subject of the topics on backpropagation and vanishing gradients.
      </p>
      <p>
        The number of weights grows with the product of neighboring layer sizes. A dense layer from 64 to 64 units has
        64 × 64 weights plus 64 biases, 4,160 numbers to learn. More weights mean more capacity, and also more risk of
        overfitting a small dataset.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/play/2d">2D network</a> takes the hidden layers as a list, such as “16, 16”, and trains on spirals or
        your own 2D points. In <a href="#/experiment/nets">Neural networks</a> you stack layers in the Layers section,
        which shows the total number of parameters as you edit. During a run, the Inside the network tab draws every
        layer with its output shape, and hovering a layer shows how many parameters it holds.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una neurona traza una recta. Pon varias lado a lado y tienes una capa; conecta una capa a otra y las rectas se
        combinan en curvas, anillos y espirales.
      </p>

      <h2>Una capa</h2>
      <p>
        Una capa es un grupo de neuronas que reciben todas las mismas entradas, cada una con sus propios pesos. Una capa
        de 16 unidades con dos entradas traza 16 rectas distintas sobre el plano, y su salida son 16 números que dicen
        qué tan lejos está cada punto de cada lado de cada recta. La capa convirtió las coordenadas originales en
        variables nuevas.
      </p>
      <p>
        La siguiente capa hace lo mismo con esos 16 números. Como sus entradas ya vienen dobladas por las activaciones de
        la primera capa, sus propias rectas, trazadas en ese espacio nuevo, se vuelven curvas cuando las ves de regreso
        en el plano. Esa es la idea central del aprendizaje profundo: cada capa construye variables a partir de las
        variables de abajo, y la última capa solo tiene que trazar una frontera simple en un espacio donde las clases ya
        se separan fácilmente.
      </p>

      <LayersFigure />

      <h2>Ancho y profundidad</h2>
      <p>
        En la figura, empieza sin capa oculta con la espiral: una sola recta, atorada alrededor de 70%. Una capa de 4
        unidades solo puede combinar cuatro rectas y no mejora mucho. Con 16 unidades recorta la espiral en unos cuantos
        cientos de pasos. Dos capas de 8 también la resuelven, de otra forma: la segunda capa traza sus fronteras sobre
        las variables que construyó la primera, no sobre las coordenadas originales.
      </p>
      <p>
        En teoría, una sola capa oculta con suficientes unidades puede aproximar cualquier función razonable. En la
        práctica, la profundidad es mucho más económica: formas que necesitarían una capa enorme se construyen con unas
        pocas capas modestas. La profundidad también tiene costos. Las redes más profundas son más difíciles de entrenar,
        porque la señal de aprendizaje tiene que regresar por cada capa, que es el tema de la retropropagación y de los
        gradientes que se desvanecen.
      </p>
      <p>
        El número de pesos crece con el producto de los tamaños de capas vecinas. Una capa densa de 64 a 64 unidades
        tiene 64 × 64 pesos más 64 sesgos, 4,160 números por aprender. Más pesos significan más capacidad, y también más
        riesgo de sobreajustar un conjunto chico.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/play/2d">2D network</a> recibe las capas ocultas como una lista, como “16, 16”, y entrena con
        espirales o con tus propios puntos 2D. En <a href="#/experiment/nets">Neural networks</a> apilas capas en la
        sección Layers, que muestra el total de parámetros mientras editas. Durante una corrida, la pestaña Inside the
        network dibuja cada capa con la forma de su salida, y al pasar el puntero sobre una capa muestra cuántos
        parámetros tiene.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const ARCHS: [string, number[], string, string][] = [
  ['none', [], 'No hidden layer', 'Sin capa oculta'],
  ['4', [4], '1 layer of 4', '1 capa de 4'],
  ['16', [16], '1 layer of 16', '1 capa de 16'],
  ['8-8', [8, 8], '2 layers of 8', '2 capas de 8'],
]

function LayersFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('spiral')
  const [arch, setArch] = useState('16')
  const [act, setAct] = useState<ActName>('tanh')
  const hidden = ARCHS.find((a) => a[0] === arch)![1]
  const pts = useMemo(() => makeData(shape, 200, 9, 1), [shape])
  const tr_ = useTrainer(() => new Net([2, ...hidden, 2], act, 5), pts, { lr: 0.03, optimizer: 'adam' }, [shape, arch, act], 6, 3000)
  const net = tr_.net
  const acc = accuracyNet(net, pts)

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, (x, y) => net.predict([x, y]), 6)
    drawPoints(ctx, t, pts, false, 3.5)
    frame(ctx, t)
  }
  const drawUnit = (j: number) => (ctx: CanvasRenderingContext2D, t: Theme) => {
    // sampled into a small image and scaled up smoothly, so there are no seams between cells
    const W = 120, H = 80, cw = 30, ch = 20
    const img = new ImageData(cw, ch)
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      const px = PLANE.box.x0 + ((x + 0.5) / cw) * (PLANE.box.x1 - PLANE.box.x0), py = PLANE.box.y0 + ((y + 0.5) / ch) * (PLANE.box.y1 - PLANE.box.y0)
      const v = net.unit([sx.inv(px), sy.inv(py)], 0, j), c = t.series[v >= 0 ? 1 : 0], o = (y * cw + x) * 4
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = Math.round(255 * Math.min(1, Math.abs(v)) * 0.8)
    }
    const off = document.createElement('canvas'); off.width = cw; off.height = ch
    off.getContext('2d')!.putImageData(img, 0, 0)
    ctx.fillStyle = t.canvas; ctx.fillRect(0, 0, W, H)
    ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, W, H)
    ctx.strokeStyle = t.border; ctx.lineWidth = 1; ctx.strokeRect(0.5, 0.5, W - 1, H - 1)
  }
  const shown = Math.min(hidden[0] ?? 0, 8)

  return (
    <Figure caption={t_(
      'A network trained in your browser. The background is the class it predicts. Below, the first hidden layer, one small map per unit (up to 8): orange where the unit is positive, blue where it is negative. Each one is a soft line; the layers above combine them.',
      'Una red entrenada en tu navegador. El fondo es la clase que predice. Abajo, la primera capa oculta, un mapa chico por unidad (hasta 8): naranja donde la unidad es positiva y azul donde es negativa. Cada uno es una recta suave; las capas de arriba las combinan.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Hidden layers', 'Capas ocultas')}>
          {ARCHS.map(([k, , en, es]) => <button key={k} className={arch === k ? 'on' : ''} onClick={() => setArch(k)}>{t_(en, es)}</button>)}
        </div>
      </div>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={shape === 'spiral' ? 'on' : ''} onClick={() => setShape('spiral')}>{t_('Spiral', 'Espiral')}</button>
          <button className={shape === 'circles' ? 'on' : ''} onClick={() => setShape('circles')}>{t_('Two rings', 'Dos anillos')}</button>
          <button className={shape === 'xor' ? 'on' : ''} onClick={() => setShape('xor')}>{t_('Four squares', 'Cuatro cuadrantes')}</button>
        </div>
        <div className="seg" role="group" aria-label={t_('Activation', 'Activación')}>
          <button className={act === 'tanh' ? 'on' : ''} onClick={() => setAct('tanh')}>tanh</button>
          <button className={act === 'relu' ? 'on' : ''} onClick={() => setAct('relu')}>ReLU</button>
        </div>
        <button className="primary" onClick={() => tr_.setRunning((r) => !r)}>{tr_.running ? t_('Pause', 'Pausa') : t_('Train', 'Entrenar')}</button>
        <button onClick={() => { tr_.setRunning(false); tr_.reset() }}>{t_('Start over', 'Empezar de nuevo')}</button>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[tr_.step, net, lang]} label={t_('Decision regions of a small network', 'Regiones de decisión de una red chica')} />
      {shown > 0 && (
        <div className="unit-maps">
          {Array.from({ length: shown }, (_, j) => (
            <Plot key={`${arch}-${act}-${j}`} w={120} h={80} className="unit-map" draw={drawUnit(j)} deps={[tr_.step, net]} label={t_(`Unit ${j + 1} of the first layer`, `Unidad ${j + 1} de la primera capa`)} />
          ))}
        </div>
      )}
      <Readout items={[
        [t_('Weights and biases', 'Pesos y sesgos'), String(net.params)],
        [t_('Training steps', 'Pasos de entrenamiento'), String(tr_.step)],
        [t_('Loss', 'Pérdida'), Number.isFinite(tr_.loss) ? tr_.loss.toFixed(3) : '–'],
        [t_('Accuracy', 'Exactitud'), `${Math.round(acc * 100)}%`],
      ]} />
    </Figure>
  )
}
