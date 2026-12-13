import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Convolution() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Eq = () => (
  <math display="block">
    <msub><mi>y</mi><mrow><mi>i</mi><mo>,</mo><mi>j</mi></mrow></msub><mo>=</mo>
    <munder><mo>∑</mo><mrow><mi>u</mi><mo>,</mo><mi>v</mi></mrow></munder>
    <msub><mi>w</mi><mrow><mi>u</mi><mo>,</mo><mi>v</mi></mrow></msub><mo>·</mo>
    <msub><mi>x</mi><mrow><mi>i</mi><mo>+</mo><mi>u</mi><mo>,</mo><mi>j</mi><mo>+</mo><mi>v</mi></mrow></msub><mo>+</mo><mi>b</mi>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        A small color photo of 224 × 224 pixels is 150,528 numbers. A dense layer would connect every one of them to
        every unit, and it would have to learn to spot an edge separately at every position in the image. A
        convolutional layer learns one small filter and slides it over the whole image instead.
      </p>

      <h2>A filter sliding over the image</h2>
      <p>
        A filter is a small grid of weights, often 3 × 3. Place it over a patch of the image, multiply each pixel by the
        weight on top of it, and add up the nine products plus a bias. That sum is one pixel of the output. Slide the
        filter one step and repeat, over every position:
      </p>
      <Eq />
      <p>
        The output is another image, called a <em>feature map</em>, that is bright wherever the patch looked like the
        pattern in the filter.
      </p>

      <ConvFigure />

      <p>
        The vertical edges filter has negative weights on its left column and positive ones on its right. On a flat
        area they cancel out and the output is zero. Where the image gets brighter from left to right the output is
        strongly positive, and where it gets darker it is strongly negative. Hover over either image to see which nine
        pixels make one output value.
      </p>

      <h2>Filters are learned</h2>
      <p>
        Nobody designs the filters of a CNN by hand: their weights are trained by backpropagation like any other. Still,
        the first layer of a trained image network ends up with filters very much like these, edge detectors at
        different angles and color blobs. Later layers apply their filters to those feature maps, so they respond to
        combinations: corners and textures, then parts such as eyes or wheels, and near the end whole objects.
      </p>
      <p>
        A layer has many filters, 32 or 64 for example, and each one produces its own feature map. Each filter also
        covers all the channels of its input: a 3 × 3 filter on a color image has 3 × 3 × 3 = 27 weights, and on a
        layer with 32 maps it has 288.
      </p>
      <p>
        Two ideas make this work. <b>Locality</b>: each output looks only at a small neighborhood, because nearby pixels
        are what form edges and shapes. <b>Weight sharing</b>: the same filter is used at every position, so a pattern
        learned in one corner is recognized everywhere, and the layer needs very few weights. The vertical edges
        filter in the figure is 9 weights and a bias, whether the image has 256 pixels or a million.
      </p>

      <h2>Stride and padding</h2>
      <p>
        The <b>stride</b> is how far the filter moves at each step. With a stride of 2 it skips every other position, and
        the output is half as wide and half as tall. <b>Padding</b> decides what happens at the border. With
        “same”, the image gets a frame of zeros so the filter can be centered on edge pixels too and the output keeps
        the input's size. With “valid” there is no frame, and a 3 × 3 filter shrinks a 16 × 16 image to 14 × 14.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> has a Convolution layer with the number of filters, the kernel
        size from 1 to 11, the stride from 1 to 4, the padding (same or valid) and an activation. The LeNet-5 (MNIST)
        and Small CNN (CIFAR) templates are good starting points. During a run on images, the Inside the network tab
        shows the first convolution's filters as they change, and What the layer outputs shows the feature maps of any
        layer for one validation image.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una foto a color chica de 224 × 224 pixeles son 150,528 números. Una capa densa conectaría cada uno con cada
        unidad, y tendría que aprender a reconocer un borde por separado en cada posición de la imagen. Una capa
        convolucional aprende un filtro chico y lo desliza por toda la imagen.
      </p>

      <h2>Un filtro que se desliza por la imagen</h2>
      <p>
        Un filtro es una cuadrícula chica de pesos, muchas veces de 3 × 3. Colócalo sobre un pedazo de la imagen,
        multiplica cada pixel por el peso que tiene encima y suma los nueve productos más un sesgo. Esa suma es un pixel
        de la salida. Desliza el filtro un paso y repite, en cada posición:
      </p>
      <Eq />
      <p>
        La salida es otra imagen, llamada <em>mapa de características</em> (feature map), que brilla donde el pedazo se
        parecía al patrón del filtro.
      </p>

      <ConvFigure />

      <p>
        El filtro de bordes verticales tiene pesos negativos en su columna izquierda y positivos en la derecha. En una
        zona pareja se cancelan y la salida es cero. Donde la imagen se aclara de izquierda a derecha la salida es muy
        positiva, y donde se oscurece es muy negativa. Pasa el puntero sobre cualquiera de las dos imágenes para ver qué
        nueve pixeles forman un valor de la salida.
      </p>

      <h2>Los filtros se aprenden</h2>
      <p>
        Nadie diseña a mano los filtros de una CNN: sus pesos se entrenan con retropropagación como cualquier otro. Aun
        así, la primera capa de una red de imágenes entrenada termina con filtros muy parecidos a estos, detectores de
        bordes en distintos ángulos y manchas de color. Las capas siguientes aplican sus filtros sobre esos mapas, así
        que responden a combinaciones: esquinas y texturas, luego partes como ojos o ruedas, y cerca del final objetos
        completos.
      </p>
      <p>
        Una capa tiene muchos filtros, 32 o 64 por ejemplo, y cada uno produce su propio mapa. Cada filtro además cubre
        todos los canales de su entrada: un filtro de 3 × 3 sobre una imagen a color tiene 3 × 3 × 3 = 27 pesos, y sobre
        una capa con 32 mapas tiene 288.
      </p>
      <p>
        Dos ideas hacen que funcione. <b>Localidad</b>: cada salida mira solo un vecindario chico, porque los pixeles
        cercanos son los que forman bordes y formas. <b>Pesos compartidos</b>: el mismo filtro se usa en cada posición,
        así que un patrón aprendido en una esquina se reconoce en todas partes, y la capa necesita muy pocos pesos. El
        filtro de bordes verticales de la figura son 9 pesos y un sesgo, tenga la imagen 256 pixeles o un millón.
      </p>

      <h2>Stride y padding</h2>
      <p>
        El <b>stride</b> (paso) es cuánto se mueve el filtro cada vez. Con un paso de 2 se salta una posición sí y una
        no, y la salida queda de la mitad de ancho y de alto. El <b>padding</b> (relleno) decide qué pasa en el borde.
        Con “same”, la imagen recibe un marco de ceros para que el filtro también se pueda centrar en los pixeles del
        borde y la salida conserve el tamaño de la entrada. Con “valid” no hay marco, y un filtro de 3 × 3 reduce una
        imagen de 16 × 16 a 14 × 14.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> tiene una capa Convolution con el número de filtros, el tamaño
        del kernel de 1 a 11, el stride de 1 a 4, el padding (same o valid) y una activación. Las plantillas LeNet-5
        (MNIST) y Small CNN (CIFAR) son buenos puntos de partida. Durante una corrida con imágenes, la pestaña Inside the
        network muestra los filtros de la primera convolución mientras cambian, y What the layer outputs muestra los
        mapas de cualquier capa para una imagen de validación.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const N = 16
/** A "7" with a crossbar, drawn with soft strokes: it has horizontal, diagonal and short vertical edges. */
const IMAGE = (() => {
  const img = new Float64Array(N * N)
  const stroke = (x0: number, y0: number, x1: number, y1: number) => {
    for (let t = 0; t <= 60; t++) {
      const cx = x0 + ((x1 - x0) * t) / 60, cy = y0 + ((y1 - y0) * t) / 60
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const v = Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 0.55 ** 2))
        img[y * N + x] = Math.max(img[y * N + x], v)
      }
    }
  }
  stroke(3, 3, 12, 3); stroke(12, 3, 6, 13); stroke(6, 8, 12, 8)
  return img
})()

type KName = 'vertical' | 'horizontal' | 'blur' | 'sharpen'
const KERNELS: Record<KName, { k: number[]; en: string; es: string }> = {
  vertical: { k: [-1, 0, 1, -2, 0, 2, -1, 0, 1], en: 'Vertical edges', es: 'Bordes verticales' },
  horizontal: { k: [-1, -2, -1, 0, 0, 0, 1, 2, 1], en: 'Horizontal edges', es: 'Bordes horizontales' },
  blur: { k: [1, 1, 1, 1, 1, 1, 1, 1, 1].map((v) => v / 9), en: 'Blur', es: 'Desenfoque' },
  sharpen: { k: [0, -1, 0, -1, 5, -1, 0, -1, 0], en: 'Sharpen', es: 'Enfoque' },
}

function convolve(k: number[], stride: number, same: boolean) {
  const pad = same ? 1 : 0
  const out = same ? Math.ceil(N / stride) : Math.floor((N - 3) / stride) + 1
  const y = new Float64Array(out * out)
  for (let i = 0; i < out; i++) for (let j = 0; j < out; j++) {
    let s = 0
    for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) {
      const r = i * stride + u - pad, c = j * stride + v - pad
      if (r >= 0 && r < N && c >= 0 && c < N) s += k[u * 3 + v] * IMAGE[r * N + c]
    }
    y[i * out + j] = s
  }
  return { out, y, pad }
}

const S = 324, M = 12 // canvas size and margin

function ConvFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [kn, setKn] = useState<KName>('vertical')
  const [stride, setStride] = useState(1)
  const [same, setSame] = useState(true)
  const [at, setAt] = useState<[number, number] | null>(null) // output row, column
  const k = KERNELS[kn].k
  const { out, y, pad } = useMemo(() => convolve(k, stride, same), [k, stride, same])
  const maxAbs = Math.max(...Array.from(y, Math.abs), 1e-9)
  const cur = at && at[0] < out && at[1] < out ? at : null

  const cellIn = (S - 2 * M) / N, cellOut = (S - 2 * M) / out
  const drawIn = (ctx: CanvasRenderingContext2D, t: Theme) => {
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      ctx.fillStyle = t.canvas; ctx.fillRect(M + c * cellIn, M + r * cellIn, cellIn, cellIn)
      ctx.globalAlpha = IMAGE[r * N + c]; ctx.fillStyle = t.text
      ctx.fillRect(M + c * cellIn, M + r * cellIn, cellIn, cellIn); ctx.globalAlpha = 1
    }
    ctx.strokeStyle = t.border; ctx.lineWidth = 1; ctx.strokeRect(M - 0.5, M - 0.5, S - 2 * M + 1, S - 2 * M + 1)
    if (cur) {
      const r0 = cur[0] * stride - pad, c0 = cur[1] * stride - pad
      ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 2.5
      ctx.strokeRect(M + c0 * cellIn, M + r0 * cellIn, 3 * cellIn, 3 * cellIn)
    }
  }
  const drawOut = (ctx: CanvasRenderingContext2D, t: Theme) => {
    for (let r = 0; r < out; r++) for (let c = 0; c < out; c++) {
      const v = y[r * out + c] / maxAbs
      ctx.fillStyle = t.canvas; ctx.fillRect(M + c * cellOut, M + r * cellOut, cellOut, cellOut)
      ctx.fillStyle = rgb(v >= 0 ? t.series[1] : t.series[0], Math.min(1, Math.abs(v)))
      ctx.fillRect(M + c * cellOut, M + r * cellOut, cellOut, cellOut)
    }
    ctx.strokeStyle = t.border; ctx.lineWidth = 1; ctx.strokeRect(M - 0.5, M - 0.5, S - 2 * M + 1, S - 2 * M + 1)
    if (cur) { ctx.strokeStyle = t.text; ctx.lineWidth = 2.5; ctx.strokeRect(M + cur[1] * cellOut, M + cur[0] * cellOut, cellOut, cellOut) }
  }
  const pickIn = (px: number, py: number) => {
    const c = Math.floor((px - M) / cellIn), r = Math.floor((py - M) / cellIn)
    if (r < 0 || c < 0 || r >= N || c >= N) return setAt(null)
    setAt([Math.max(0, Math.min(out - 1, Math.round((r + pad - 1) / stride))), Math.max(0, Math.min(out - 1, Math.round((c + pad - 1) / stride)))])
  }
  const pickOut = (px: number, py: number) => {
    const c = Math.floor((px - M) / cellOut), r = Math.floor((py - M) / cellOut)
    setAt(r < 0 || c < 0 || r >= out || c >= out ? null : [r, c])
  }

  const fmtK = (v: number) => (Number.isInteger(v) ? String(v) : '1/9')
  return (
    <Figure wide caption={t_(
      'Left: a 16 × 16 image. Right: the filter applied at every position, orange where the result is positive and blue where it is negative, stronger for larger values. Hover over either side to see one window and the value it makes.',
      'Izquierda: una imagen de 16 × 16. Derecha: el filtro aplicado en cada posición, naranja donde el resultado es positivo y azul donde es negativo, más intenso para valores más grandes. Pasa el puntero sobre cualquier lado para ver una ventana y el valor que produce.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Filter', 'Filtro')}>
          {(Object.keys(KERNELS) as KName[]).map((n) => <button key={n} className={kn === n ? 'on' : ''} onClick={() => setKn(n)}>{t_(KERNELS[n].en, KERNELS[n].es)}</button>)}
        </div>
        <div className="kernel" aria-label={t_('Filter weights', 'Pesos del filtro')}>
          {k.map((v, i) => <span key={i}>{fmtK(v)}</span>)}
        </div>
      </div>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label="Stride">
          <button className={stride === 1 ? 'on' : ''} onClick={() => setStride(1)}>{t_('Stride 1', 'Stride 1')}</button>
          <button className={stride === 2 ? 'on' : ''} onClick={() => setStride(2)}>{t_('Stride 2', 'Stride 2')}</button>
        </div>
        <div className="seg" role="group" aria-label="Padding">
          <button className={same ? 'on' : ''} onClick={() => setSame(true)}>{t_('Padding: same', 'Padding: same')}</button>
          <button className={!same ? 'on' : ''} onClick={() => setSame(false)}>{t_('Padding: valid', 'Padding: valid')}</button>
        </div>
      </div>
      <div className="lfig-row">
        <Plot w={S} h={S} draw={drawIn} deps={[cur, stride, pad]} label={t_('Input image', 'Imagen de entrada')}
          onPointer={(px, py) => pickIn(px, py)} onLeave={() => setAt(null)} />
        <Plot w={S} h={S} draw={drawOut} deps={[y, cur, out]} label={t_('Feature map', 'Mapa de características')}
          onPointer={(px, py) => pickOut(px, py)} onLeave={() => setAt(null)} />
      </div>
      <Readout items={[
        [t_('Output size', 'Tamaño de la salida'), `${out} × ${out}`],
        [t_('Weights in the filter', 'Pesos del filtro'), t_('9 and a bias', '9 y un sesgo')],
        [t_('Value under the pointer', 'Valor bajo el puntero'), cur ? y[cur[0] * out + cur[1]].toFixed(2) : '–'],
      ]} />
    </Figure>
  )
}
