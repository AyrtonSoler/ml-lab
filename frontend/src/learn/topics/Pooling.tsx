import { useMemo, useState } from 'react'
import { rgb, useTheme, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Pooling() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        After a few convolutions, image networks usually make their feature maps smaller. Pooling does that cheaply,
        and as the maps shrink, each unit above them sees a larger part of the image.
      </p>

      <h2>Max and average pooling</h2>
      <p>
        Pooling splits a feature map into windows, usually 2 × 2, and keeps one number per window: the largest
        (<em>max pooling</em>) or the mean (<em>average pooling</em>). The map ends up half as wide and half as tall,
        with a quarter of the values, and there are no weights to learn.
      </p>

      <PoolFigure />

      <p>
        Max pooling keeps the answer to “did this filter fire anywhere in this window?” and drops the exact position.
        That makes the network a little less sensitive to an object moving by a pixel or two, and it cuts the
        computation for every layer that follows.
      </p>
      <p>
        Two variations are common. A convolution with a stride of 2 shrinks the map too, but with learned weights, and
        many modern networks use it instead of pooling. <em>Global pooling</em> averages each whole feature map down to
        a single number. It usually sits at the end of the network, just before the classifier, and lets the same
        network accept images of different sizes.
      </p>

      <h2>The receptive field</h2>
      <p>
        The <em>receptive field</em> of a unit is the patch of the input image that can affect its value. A unit of a
        3 × 3 convolution sees 3 × 3 pixels. Put a second 3 × 3 convolution on top, and each of its units sees 3 × 3
        units below, which together cover 5 × 5 pixels. A third gives 7 × 7. With convolutions alone, the field grows by
        just 2 pixels per layer.
      </p>
      <p>
        Pooling changes that. After a 2 × 2 pooling, neighboring units are 2 pixels apart in the original image, so the
        next 3 × 3 convolution adds 4 pixels to the field instead of 2. After a second pooling it adds 8. This is how a
        network of a dozen layers ends up with units in its last layers that see the whole image.
      </p>

      <FieldFigure />

      <p>
        The figure shows one row of pixels, with the layers stacked above it. Hover over a unit and the cells it depends
        on light up in every layer below; in a real image the field is a square of the same width. With 3 convolutions
        alone the top unit sees 7 pixels; with a pooling after each one it sees 22.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> has a Pooling layer (max or average, with windows from 2 to 4)
        and a Global pooling layer (average or max). The Layers card in Inside the network lists the shape of each
        layer, so you can follow the maps as they get smaller and the number of channels grows.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Después de unas cuantas convoluciones, las redes de imágenes suelen hacer más chicos sus mapas de
        características. El pooling lo hace de forma barata, y conforme los mapas se encogen, cada unidad de arriba ve
        una parte más grande de la imagen.
      </p>

      <h2>Max pooling y average pooling</h2>
      <p>
        El pooling divide un mapa en ventanas, normalmente de 2 × 2, y se queda con un número por ventana: el más grande
        (<em>max pooling</em>) o el promedio (<em>average pooling</em>). El mapa queda de la mitad de ancho y de alto,
        con la cuarta parte de los valores, y no hay pesos que aprender.
      </p>

      <PoolFigure />

      <p>
        El max pooling conserva la respuesta a “¿se activó este filtro en algún lugar de esta ventana?” y descarta la
        posición exacta. Eso hace a la red un poco menos sensible a que un objeto se mueva uno o dos pixeles, y reduce
        el cálculo de todas las capas que siguen.
      </p>
      <p>
        Hay dos variantes comunes. Una convolución con stride de 2 también encoge el mapa, pero con pesos aprendidos, y
        muchas redes modernas la usan en vez del pooling. El <em>pooling global</em> promedia cada mapa completo hasta
        un solo número. Normalmente va al final de la red, justo antes del clasificador, y permite que la misma red
        acepte imágenes de distintos tamaños.
      </p>

      <h2>El campo receptivo</h2>
      <p>
        El <em>campo receptivo</em> de una unidad es el pedazo de la imagen de entrada que puede afectar su valor. Una
        unidad de una convolución de 3 × 3 ve 3 × 3 pixeles. Pon una segunda convolución de 3 × 3 encima, y cada una de
        sus unidades ve 3 × 3 unidades de abajo, que juntas cubren 5 × 5 pixeles. Una tercera da 7 × 7. Solo con
        convoluciones, el campo crece apenas 2 pixeles por capa.
      </p>
      <p>
        El pooling cambia eso. Después de un pooling de 2 × 2, las unidades vecinas están a 2 pixeles de distancia en la
        imagen original, así que la siguiente convolución de 3 × 3 suma 4 pixeles al campo en vez de 2. Después de un
        segundo pooling suma 8. Así es como una red de una docena de capas termina con unidades en sus últimas capas
        que ven la imagen completa.
      </p>

      <FieldFigure />

      <p>
        La figura muestra una fila de pixeles, con las capas apiladas encima. Pasa el puntero sobre una unidad y se
        iluminan las celdas de las que depende en cada capa de abajo; en una imagen real el campo es un cuadrado del
        mismo ancho. Con 3 convoluciones solas la unidad de arriba ve 7 pixeles; con un pooling después de cada una ve
        22.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> tiene una capa Pooling (max o promedio, con ventanas de 2 a 4) y
        una capa Global pooling (promedio o max). La tarjeta Layers en Inside the network muestra la forma de cada capa,
        así que puedes seguir los mapas mientras se hacen más chicos y crece el número de canales.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure 1: pooling a 4 × 4 map */

const MAP = [1, 3, 0, 2, 5, 6, 1, 0, 0, 2, 7, 4, 1, 0, 3, 8]

function PoolFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const T = useTheme()
  const [mode, setMode] = useState<'max' | 'avg'>('max')
  const [hot, setHot] = useState<number | null>(null)
  const win = (w: number) => { const r = Math.floor(w / 2) * 2, c = (w % 2) * 2; return [r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c, (r + 1) * 4 + c + 1] }
  const pooled = [0, 1, 2, 3].map((w) => { const v = win(w).map((i) => MAP[i]); return mode === 'max' ? Math.max(...v) : v.reduce((a, b) => a + b, 0) / 4 })
  const C = 44, X0 = 10, X1 = 290, Y0 = 34
  const winColor = (w: number) => rgb(T.series[w], 0.22)
  const cellIn = (i: number) => { const r = Math.floor(i / 4), c = i % 4; return { x: X0 + c * C, y: Y0 + r * C, w: Math.floor(r / 2) * 2 + Math.floor(c / 2) } }

  return (
    <Figure caption={t_(
      'A 4 × 4 feature map pooled with 2 × 2 windows into a 2 × 2 map. Each color is one window. Hover over a window to highlight it.',
      'Un mapa de 4 × 4 reducido con ventanas de 2 × 2 a un mapa de 2 × 2. Cada color es una ventana. Pasa el puntero sobre una ventana para resaltarla.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Pooling', 'Pooling')}>
          <button className={mode === 'max' ? 'on' : ''} onClick={() => setMode('max')}>{t_('Max', 'Máximo')}</button>
          <button className={mode === 'avg' ? 'on' : ''} onClick={() => setMode('avg')}>{t_('Average', 'Promedio')}</button>
        </div>
      </div>
      <svg className="pool-svg" viewBox="0 0 400 220" role="img" aria-label={t_('Pooling a 4 × 4 map', 'Pooling de un mapa de 4 × 4')}>
        <text x={X0 + 2 * C} y={20} textAnchor="middle" fill={T.muted} fontSize="14">{t_('Feature map', 'Mapa')}</text>
        <text x={X1 + C} y={20} textAnchor="middle" fill={T.muted} fontSize="14">{t_('After pooling', 'Después del pooling')}</text>
        {MAP.map((v, i) => {
          const { x, y, w } = cellIn(i)
          const isMax = mode === 'max' && v === pooled[w] && win(w).find((k) => MAP[k] === v) === i
          return (
            <g key={i} onPointerEnter={() => setHot(w)} onPointerLeave={() => setHot(null)}>
              <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx="4" fill={winColor(w)} stroke={hot === w ? T.text : 'none'} strokeWidth="2" />
              <text x={x + C / 2} y={y + C / 2 + 5} textAnchor="middle" fill={T.text} fontSize="15" fontWeight={isMax ? 700 : 400}>{v}</text>
            </g>
          )
        })}
        <text x={(X0 + 4 * C + X1) / 2} y={Y0 + 2 * C + 6} textAnchor="middle" fill={T.muted} fontSize="22">→</text>
        {pooled.map((v, w) => {
          const x = X1 + (w % 2) * C, y = Y0 + C + Math.floor(w / 2) * C - C / 2
          return (
            <g key={w} onPointerEnter={() => setHot(w)} onPointerLeave={() => setHot(null)}>
              <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx="4" fill={winColor(w)} stroke={hot === w ? T.text : 'none'} strokeWidth="2" />
              <text x={x + C / 2} y={y + C / 2 + 5} textAnchor="middle" fill={T.text} fontSize="15" fontWeight="700">{Number.isInteger(v) ? v : v.toFixed(2)}</text>
            </g>
          )
        })}
      </svg>
    </Figure>
  )
}

/* ------------------------------------------------------------ figure 2: receptive field in one dimension */

const W = 660, LABEL = 112, WIDTH = 32, ROW = 24
type Layer = { kind: 'input' | 'conv' | 'pool'; n: number; step: number }

function stack(convs: number, pool: boolean): Layer[] {
  const ls: Layer[] = [{ kind: 'input', n: WIDTH, step: 1 }]
  for (let i = 0; i < convs; i++) {
    const top = ls[ls.length - 1]
    ls.push({ kind: 'conv', n: top.n, step: top.step })
    if (pool && top.n >= 2) ls.push({ kind: 'pool', n: Math.floor(top.n / 2), step: top.step * 2 })
  }
  return ls
}

/** The cells of every layer that feed cell `j` of the top layer, as [from, to] ranges, top first. */
function field(ls: Layer[], j: number): [number, number][] {
  const out: [number, number][] = [[j, j]]
  for (let l = ls.length - 1; l > 0; l--) {
    const [a, b] = out[out.length - 1], below = ls[l - 1]
    const r: [number, number] = ls[l].kind === 'conv' ? [a - 1, b + 1] : [2 * a, 2 * b + 1]
    out.push([Math.max(0, r[0]), Math.min(below.n - 1, r[1])])
  }
  return out
}

function FieldFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [convs, setConvs] = useState(3)
  const [pool, setPool] = useState(false)
  const ls = useMemo(() => stack(convs, pool), [convs, pool])
  const top = ls[ls.length - 1]
  const [pick, setPick] = useState<[number, number] | null>(null) // layer index, cell
  const H = ls.length * ROW + 16
  const cw = (W - LABEL - 8) / WIDTH
  const rowY = (l: number) => H - 8 - (l + 1) * ROW
  const sel: [number, number] = pick && pick[0] < ls.length && pick[1] < ls[pick[0]].n ? pick : [ls.length - 1, Math.floor((top.n - 1) / 2)]
  const ranges = useMemo(() => field(ls.slice(0, sel[0] + 1), sel[1]), [ls, sel])
  // the "true" field ignoring the image border, in input pixels
  const fieldSize = useMemo(() => {
    let r = 1, j = 1
    for (const l of ls.slice(1, sel[0] + 1)) { if (l.kind === 'conv') r += 2 * j; else { r += j; j *= 2 } }
    return r
  }, [ls, sel])

  const name = (l: Layer) => (l.kind === 'input' ? t_('pixels', 'pixeles') : l.kind === 'conv' ? t_('conv 3 × 3', 'conv 3 × 3') : t_('pool 2', 'pool 2'))
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle'
    ls.forEach((l, li) => {
      const y = rowY(li), w = cw * l.step
      ctx.fillStyle = t.muted; ctx.textAlign = 'right'; ctx.fillText(name(l), LABEL - 10, y + ROW / 2 - 1)
      const k = sel[0] - li, rg = k >= 0 ? ranges[k] : null
      for (let c = 0; c < l.n; c++) {
        const x = LABEL + c * w
        const on = rg && c >= rg[0] && c <= rg[1], me = li === sel[0] && c === sel[1]
        ctx.fillStyle = me ? t.text : on ? rgb(t.series[1], 0.85) : rgb(t.series[0], 0.18)
        ctx.fillRect(x + 1, y + 2, w - 2, ROW - 5)
      }
    })
  }
  const onPointer = (px: number, py: number) => {
    const li = Math.floor((H - 8 - py) / ROW) - 0, L = Math.min(ls.length - 1, Math.max(0, li))
    const c = Math.floor((px - LABEL) / (cw * ls[L].step))
    if (c >= 0 && c < ls[L].n && L > 0) setPick([L, c])
  }

  return (
    <Figure wide caption={t_(
      'One row of 32 pixels at the bottom, with each layer above it. Cells get wider where pooling has halved the number of units. Hover over a unit: the orange cells are the ones its value depends on.',
      'Una fila de 32 pixeles abajo, con cada capa encima. Las celdas se hacen más anchas donde el pooling redujo a la mitad el número de unidades. Pasa el puntero sobre una unidad: las celdas naranjas son las que afectan su valor.')}>
      <div className="lfig-controls">
        <Slider label={t_('3 × 3 convolutions', 'Convoluciones de 3 × 3')} value={convs} min={1} max={5} step={1} onChange={(v) => { setConvs(v); setPick(null) }} />
        <label className="check"><input type="checkbox" checked={pool} onChange={(e) => { setPool(e.target.checked); setPick(null) }} />
          {t_('2 × 2 pooling after each convolution', 'Pooling de 2 × 2 después de cada convolución')}</label>
      </div>
      <Plot w={W} h={H} draw={draw} deps={[ls, sel, ranges, lang]} label={t_('Receptive field of a unit', 'Campo receptivo de una unidad')}
        onPointer={(px, py) => onPointer(px, py)} />
      <Readout items={[
        [t_('Units in the top layer', 'Unidades en la capa de arriba'), String(top.n)],
        [t_('Pixels the selected unit sees', 'Pixeles que ve la unidad elegida'), fieldSize > WIDTH ? t_(`${fieldSize}, more than the whole row`, `${fieldSize}, más que toda la fila`) : String(fieldSize)],
      ]} />
    </Figure>
  )
}
