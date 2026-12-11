import { useEffect, useMemo, useState } from 'react'
import { rgb, useTheme, type Theme } from '../../theme'
import { Figure, Plot, axes, dot, fmt, scale } from '../figure'
import { tr, useLearnLang } from '../lang'

/* ------------------------------------------------------------------ the text */

export function GradientDescent() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        Training a model means finding numbers. A straight line has two of them, a slope and an intercept. A small
        neural network has thousands. Linear models and every neural network in this lab find their numbers with
        gradient descent, and the idea behind it is short: check which direction makes the error smaller, take a small step that way, and
        repeat.
      </p>

      <h2>One number</h2>
      <p>
        Start with a model that has a single number, <i>w</i>. For each value of <i>w</i> the model makes some error
        on the training data. That error is the <em>loss</em>, and plotting it against <i>w</i> gives a curve. The
        best <i>w</i> sits at the bottom.
      </p>
      <p>
        The model can't see the whole curve. Computing the loss everywhere would mean trying every possible <i>w</i>.
        What it can compute cheaply is the slope at the point where it stands. A positive slope means the loss rises
        to the right, so <i>w</i> should move left. A negative slope means the opposite. That gives the update rule:
      </p>
      <UpdateRule />
      <p>
        <i>η</i> (eta) is the learning rate. It scales the slope into a step. On steep parts of the curve the steps
        are long, and near the bottom the slope flattens, so the steps get shorter without anyone telling them to.
      </p>

      <DescentFigure />

      <h2>The learning rate</h2>
      <p>
        You will change the learning rate more than any other setting, so try a few values on the bowl above.
      </p>
      <ul>
        <li>Around 0.1 the steps are tiny and the point creeps toward the bottom.</li>
        <li>At 2 it lands on the bottom in one step. Only a perfect bowl like this one allows that.</li>
        <li>Between 2 and 4 it overshoots, lands on the far side and bounces back and forth, a little less each
          time.</li>
        <li>Above 4 every bounce is bigger than the last and <i>w</i> runs off the plot. A loss curve that shoots up
          and ends in NaN is this, seen from outside.</li>
      </ul>
      <p>
        Real loss curves are not bowls, and nobody can work out the best rate in advance. The usual approach is to
        try values a factor of 3 to 10 apart, such as 0.001, 0.003 and 0.01, and keep the one where the training loss
        falls fastest without jumping around.
      </p>

      <h2>More than one valley</h2>
      <p>
        Switch the figure to <b>Two valleys</b> and start on the right half. Gradient descent settles in the right
        valley even though the left one is deeper. It only knows the slope where it stands, so it has no way to find
        out that a better valley exists.
      </p>
      <p>
        For large neural networks this matters less than it sounds. Their loss has millions of dimensions, and in
        practice the low points that training reaches tend to work about equally well. For small models it does
        matter, which is why two runs that differ only in their random seed can end with different results.
      </p>

      <h2>Two numbers: fitting a line</h2>
      <p>
        With two numbers the curve becomes a surface. Here the model is a line, <i>ŷ</i> = <i>wx</i> + <i>b</i>, and
        the loss is the mean squared error over the points:
      </p>
      <MseLoss />
      <p>
        The slope now has two parts. Each one says how fast the loss changes when you nudge only that number and
        hold the other still:
      </p>
      <Partials />
      <p>
        Together the two parts form the <em>gradient</em>, an arrow that points uphill. Each step moves both numbers
        a little in the opposite direction, using the same rule as before.
      </p>

      <LineFitFigure />

      <p>
        The valley on the right is long and narrow. Along its floor the loss barely changes, so the steps there are
        short and progress is slow. Across it the walls are steep. Raise the learning rate and the path starts to
        zigzag from wall to wall; raise it further and it flies off, even though it was still crawling along the
        floor. A rounder valley would allow a bigger rate in every direction. Scaling the inputs so each feature
        covers a similar range is the usual way to get one.
      </p>

      <h2>A few points at a time</h2>
      <p>
        The gradient above uses every training point, so each step costs a full pass over the data. With 60,000
        images that is slow. <em>Mini-batch</em> gradient descent estimates the gradient from a small random batch,
        often 32 to 256 examples, and takes a step after each batch.
      </p>
      <p>
        The estimate is noisy, so the path wobbles. Set the figure to 4 points per step to see it. The trade is
        usually worth it: you get far more steps for the same amount of computing. Near the bottom the noise keeps
        the numbers moving around a small area instead of settling on one point, and lowering the learning rate late
        in training shrinks that area.
      </p>
      <p>
        This method is called stochastic gradient descent, or SGD. Strictly the name means a batch of one example,
        but people use it for any batch size.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/classic">Classic ML</a>, linear regression with the solver set to <code>gd</code> runs
        this exact algorithm on your data and plots the loss after every epoch. Neural networks use the same update.
        They differ in how the gradient is computed, which is the subject of Backpropagation, and in optimizers such
        as Adam that pick a different step size for each number.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Entrenar un modelo es encontrar números. Una recta tiene dos: la pendiente y la ordenada al origen. Una red
        neuronal chica tiene miles. Los modelos lineales y todas las redes neuronales de este laboratorio encuentran sus
        números con descenso de gradiente, y la idea es corta: ver en qué dirección baja el error, dar un paso pequeño
        hacia allá y repetir.
      </p>

      <h2>Un solo número</h2>
      <p>
        Empieza con un modelo que tiene un solo número, <i>w</i>. Para cada valor de <i>w</i>, el modelo se equivoca un
        poco con los datos de entrenamiento. Ese error es la <em>pérdida</em> (loss), y si la graficas contra <i>w</i>
        obtienes una curva. El mejor <i>w</i> está en el fondo.
      </p>
      <p>
        El modelo no puede ver la curva completa. Calcular la pérdida en todos lados sería probar cada <i>w</i> posible.
        Lo que sí puede calcular rápido es la pendiente en el punto donde está. Si la pendiente es positiva, la pérdida
        sube hacia la derecha, así que <i>w</i> debe moverse a la izquierda. Si es negativa, al revés. De ahí sale la
        regla de actualización:
      </p>
      <UpdateRule />
      <p>
        <i>η</i> (eta) es la tasa de aprendizaje, o learning rate. Convierte la pendiente en un paso. En las partes
        empinadas de la curva los pasos son largos, y cerca del fondo la pendiente se aplana, así que los pasos se acortan
        solos.
      </p>

      <DescentFigure />

      <h2>La tasa de aprendizaje</h2>
      <p>
        Es el ajuste que más vas a mover, así que prueba varios valores en el tazón de arriba.
      </p>
      <ul>
        <li>Cerca de 0.1 los pasos son diminutos y el punto avanza despacio hacia el fondo.</li>
        <li>En 2 llega al fondo de un solo paso. Eso solo pasa en un tazón perfecto como este.</li>
        <li>Entre 2 y 4 se pasa de largo, cae del otro lado y rebota de un lado a otro, cada vez un poco menos.</li>
        <li>Arriba de 4 cada rebote es más grande que el anterior y <i>w</i> se sale de la gráfica. Una curva de pérdida
          que se dispara y termina en NaN es esto, visto desde afuera.</li>
      </ul>
      <p>
        Las curvas de pérdida reales no son tazones, y nadie puede calcular la mejor tasa de antemano. Lo normal es probar
        valores separados por un factor de 3 a 10, como 0.001, 0.003 y 0.01, y quedarte con el que baja la pérdida de
        entrenamiento más rápido sin brincar.
      </p>

      <h2>Más de un valle</h2>
      <p>
        Cambia la figura a <b>Dos valles</b> y empieza en la mitad derecha. El descenso de gradiente se queda en el valle
        de la derecha aunque el de la izquierda es más profundo. Solo conoce la pendiente donde está parado, así que no
        tiene forma de saber que existe un valle mejor.
      </p>
      <p>
        En redes neuronales grandes esto importa menos de lo que parece. Su pérdida tiene millones de dimensiones, y en
        la práctica los puntos bajos a los que llega el entrenamiento suelen funcionar casi igual de bien. En modelos
        chicos sí importa, y por eso dos corridas que solo cambian la semilla aleatoria pueden terminar con resultados
        distintos.
      </p>

      <h2>Dos números: ajustar una recta</h2>
      <p>
        Con dos números la curva se vuelve una superficie. Aquí el modelo es una recta, <i>ŷ</i> = <i>wx</i> + <i>b</i>,
        y la pérdida es el error cuadrático medio sobre los puntos:
      </p>
      <MseLoss />
      <p>
        Ahora la pendiente tiene dos partes. Cada una dice qué tan rápido cambia la pérdida si mueves solo ese número y
        dejas el otro quieto:
      </p>
      <Partials />
      <p>
        Juntas, las dos partes forman el <em>gradiente</em>, una flecha que apunta cuesta arriba. Cada paso mueve los dos
        números un poco en la dirección contraria, con la misma regla de antes.
      </p>

      <LineFitFigure />

      <p>
        El valle de la derecha es largo y angosto. A lo largo del fondo la pérdida casi no cambia, así que ahí los pasos
        son cortos y se avanza lento. De pared a pared, en cambio, es muy empinado. Sube la tasa de aprendizaje y el
        camino empieza a zigzaguear entre las paredes; súbela más y se sale, aunque a lo largo del fondo seguía avanzando
        a paso de tortuga. Un valle más redondo permitiría una tasa mayor en todas direcciones. La forma usual de
        conseguirlo es escalar las entradas para que cada variable cubra un rango parecido.
      </p>

      <h2>Unos cuantos puntos a la vez</h2>
      <p>
        El gradiente de arriba usa todos los puntos de entrenamiento, así que cada paso cuesta una pasada completa por los
        datos. Con 60,000 imágenes eso es lento. El descenso de gradiente por <em>mini-lotes</em> (mini-batch) estima el
        gradiente con un lote pequeño al azar, normalmente de 32 a 256 ejemplos, y da un paso después de cada lote.
      </p>
      <p>
        La estimación tiene ruido, así que el camino tiembla. Pon la figura en 4 puntos por paso para verlo. Casi siempre
        vale la pena: con el mismo cómputo das muchos más pasos. Cerca del fondo, el ruido hace que los números se muevan
        dentro de una zona pequeña en vez de quedarse en un punto, y bajar la tasa de aprendizaje al final del
        entrenamiento achica esa zona.
      </p>
      <p>
        A este método se le llama descenso de gradiente estocástico, o SGD. En sentido estricto el nombre se refiere a
        lotes de un solo ejemplo, pero se usa para cualquier tamaño de lote.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/classic">Classic ML</a>, la regresión lineal con el solver en <code>gd</code> corre
        exactamente este algoritmo sobre tus datos y grafica la pérdida después de cada época. Las redes neuronales usan
        la misma actualización. Lo que cambia es cómo se calcula el gradiente, que es el tema de Retropropagación, y los
        optimizadores como Adam, que eligen un tamaño de paso distinto para cada número.
      </p>
    </>
  )
}

/* ---------------------------------------------------------------- equations (both languages) */

const UpdateRule = () => (
  <math display="block">
    <mi>w</mi><mo>←</mo><mi>w</mi><mo>−</mo><mi>η</mi>
    <mfrac><mrow><mi>d</mi><mi>L</mi></mrow><mrow><mi>d</mi><mi>w</mi></mrow></mfrac>
  </math>
)
const MseLoss = () => (
  <math display="block">
    <mi>L</mi><mo>(</mo><mi>w</mi><mo>,</mo><mi>b</mi><mo>)</mo><mo>=</mo>
    <mfrac><mn>1</mn><mi>n</mi></mfrac>
    <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>
    <msup><mrow><mo>(</mo><mi>w</mi><msub><mi>x</mi><mi>i</mi></msub><mo>+</mo><mi>b</mi><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup>
  </math>
)
const Partials = () => (
  <math display="block">
    <mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><mi>w</mi></mrow></mfrac><mo>=</mo>
    <mfrac><mn>2</mn><mi>n</mi></mfrac><mo>∑</mo>
    <mo>(</mo><mi>w</mi><msub><mi>x</mi><mi>i</mi></msub><mo>+</mo><mi>b</mi><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo>
    <msub><mi>x</mi><mi>i</mi></msub>
    <mspace width="2em" />
    <mfrac><mrow><mo>∂</mo><mi>L</mi></mrow><mrow><mo>∂</mo><mi>b</mi></mrow></mfrac><mo>=</mo>
    <mfrac><mn>2</mn><mi>n</mi></mfrac><mo>∑</mo>
    <mo>(</mo><mi>w</mi><msub><mi>x</mi><mi>i</mi></msub><mo>+</mo><mi>b</mi><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo>
  </math>
)

/* ------------------------------------------------------------ figure 1: 1-D */

type Shape = 'bowl' | 'two'
const SHAPES: Record<Shape, { f: (w: number) => number; df: (w: number) => number; start: number }> = {
  bowl: { f: (w) => 0.25 * (w - 1) ** 2 + 0.3, df: (w) => 0.5 * (w - 1), start: -2.6 },
  two: { f: (w) => 0.08 * w ** 4 - 0.6 * w ** 2 + 0.25 * w + 2, df: (w) => 0.32 * w ** 3 - 1.2 * w + 0.25, start: 2.9 },
}
const W_RANGE: [number, number] = [-3.2, 3.2]
const L_RANGE: [number, number] = [0, 5]
const BOX1 = { x0: 52, x1: 624, y0: 14, y1: 250 }

/** A log-scale slider: position 0..1000 maps to [lo, hi]. */
function LogSlider({ label, value, lo, hi, onChange, digits = 3 }: {
  label: string; value: number; lo: number; hi: number; onChange: (v: number) => void; digits?: number
}) {
  const pos = Math.round((Math.log(value / lo) / Math.log(hi / lo)) * 1000)
  return (
    <label className="lfig-slider">
      <span>{label}</span>
      <input type="range" min={0} max={1000} value={pos}
        onChange={(e) => onChange(+(lo * (hi / lo) ** (Number(e.target.value) / 1000)).toPrecision(2))} />
      <output>{value.toFixed(digits).replace(/0+$/, '').replace(/\.$/, '')}</output>
    </label>
  )
}

function DescentFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('bowl')
  const [lr, setLr] = useState(0.5)
  const [path, setPath] = useState<number[]>([SHAPES.bowl.start])
  const [running, setRunning] = useState(false)
  const { f, df } = SHAPES[shape]
  const w = path[path.length - 1]
  const gone = !Number.isFinite(w) || Math.abs(w) > 40

  const step = () => setPath((p) => {
    const cur = p[p.length - 1]
    if (!Number.isFinite(cur) || Math.abs(cur) > 40) return p
    return [...p, cur - lr * SHAPES[shape].df(cur)]
  })

  useEffect(() => {
    if (!running) return
    const id = setInterval(step, 320)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, lr, shape])

  // Stop on its own once it has settled or left.
  useEffect(() => {
    if (!running) return
    const n = path.length
    if (gone || n > 150 || (n > 1 && Math.abs(path[n - 1] - path[n - 2]) < 1e-4)) setRunning(false)
  }, [path, running, gone])

  const restart = (w0: number) => { setRunning(false); setPath([w0]) }
  const pickShape = (s: Shape) => { setShape(s); setLr(s === 'bowl' ? 0.5 : 0.1); setRunning(false); setPath([SHAPES[s].start]) }

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX1, W_RANGE, L_RANGE, 'w', t_('loss', 'pérdida'))
    ctx.save()
    ctx.beginPath(); ctx.rect(BOX1.x0, BOX1.y0, BOX1.x1 - BOX1.x0, BOX1.y1 - BOX1.y0); ctx.clip()
    // the curve
    ctx.beginPath()
    for (let i = 0; i <= 300; i++) {
      const x = W_RANGE[0] + ((W_RANGE[1] - W_RANGE[0]) * i) / 300
      if (i === 0) ctx.moveTo(sx(x), sy(f(x))); else ctx.lineTo(sx(x), sy(f(x)))
    }
    ctx.strokeStyle = t.text; ctx.lineWidth = 2; ctx.stroke()
    // the steps so far
    const pts = path.filter((v) => Number.isFinite(v) && Math.abs(v) < 40)
    const c = t.series[1]
    ctx.beginPath()
    pts.forEach((v, i) => (i === 0 ? ctx.moveTo(sx(v), sy(f(v))) : ctx.lineTo(sx(v), sy(f(v)))))
    ctx.strokeStyle = rgb(c, 0.55); ctx.lineWidth = 1.5; ctx.stroke()
    pts.slice(0, -1).forEach((v) => dot(ctx, sx(v), sy(f(v)), 3.5, rgb(c, 0.55)))
    if (!gone) {
      // the slope at the current point
      const s = df(w), half = 1.3
      ctx.setLineDash([5, 4])
      ctx.beginPath(); ctx.moveTo(sx(w - half), sy(f(w) - s * half)); ctx.lineTo(sx(w + half), sy(f(w) + s * half))
      ctx.strokeStyle = rgb(t.series[0]); ctx.lineWidth = 1.75; ctx.stroke()
      ctx.setLineDash([])
      // where the next step lands, on the w axis
      const next = w - lr * s
      if (Math.abs(next - w) > 0.02) {
        const y = BOX1.y1 - 10
        ctx.beginPath(); ctx.moveTo(sx(w), y); ctx.lineTo(sx(next), y)
        ctx.strokeStyle = rgb(c, 0.9); ctx.lineWidth = 2; ctx.stroke()
        const dir = Math.sign(next - w)
        ctx.beginPath(); ctx.moveTo(sx(next), y); ctx.lineTo(sx(next) - dir * 7, y - 4); ctx.lineTo(sx(next) - dir * 7, y + 4)
        ctx.closePath(); ctx.fillStyle = rgb(c, 0.9); ctx.fill()
      }
      dot(ctx, sx(w), sy(f(w)), 7, rgb(c), t.panel)
    }
    ctx.restore()
  }

  const sx = scale(W_RANGE[0], W_RANGE[1], BOX1.x0, BOX1.x1)
  return (
    <Figure caption={lang === 'es'
      ? <>Haz clic en la gráfica para elegir dónde empezar y luego presiona <b>Paso</b> unas cuantas veces. La línea
        punteada es la pendiente en el punto actual, y la flecha de abajo muestra dónde va a caer el siguiente paso.</>
      : <>Click the plot to choose where to start, then press <b>Step</b> a few times. The dashed line is
        the slope at the current point, and the arrow on the bottom shows where the next step will land.</>}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Loss shape', 'Forma de la pérdida')}>
          <button className={shape === 'bowl' ? 'on' : ''} onClick={() => pickShape('bowl')}>{t_('Bowl', 'Tazón')}</button>
          <button className={shape === 'two' ? 'on' : ''} onClick={() => pickShape('two')}>{t_('Two valleys', 'Dos valles')}</button>
        </div>
        <LogSlider label={t_('Learning rate η', 'Tasa de aprendizaje η')} value={lr} lo={0.02} hi={4.6} onChange={setLr} />
      </div>
      <Plot w={640} h={286} draw={draw} deps={[path, shape, lr, lang]} label={t_('A loss curve and the steps gradient descent takes on it', 'Una curva de pérdida y los pasos que da el descenso de gradiente sobre ella')}
        onPointer={(x, _y, kind) => {
          if (kind === 'down' && x >= BOX1.x0 && x <= BOX1.x1) restart(+sx.inv(x).toFixed(2))
        }} />
      <div className="lfig-controls">
        <button className="ghost" onClick={step} disabled={running || gone}>{t_('Step', 'Paso')}</button>
        <button onClick={() => setRunning((r) => !r)} disabled={gone}>{running ? t_('Pause', 'Pausa') : t_('Run', 'Correr')}</button>
        <button className="ghost" onClick={() => restart(path[0])}>{t_('Reset', 'Reiniciar')}</button>
        <span className="stat-line">
          {gone
            ? t_('Each step was bigger than the last, and w left the plot. Lower the learning rate and press Reset.',
              'Cada paso fue más grande que el anterior y w se salió de la gráfica. Baja la tasa de aprendizaje y presiona Reiniciar.')
            : <>{t_('step', 'paso')} {path.length - 1} · w = {fmt(w)} · {t_('slope', 'pendiente')} = {fmt(df(w))} · {t_('loss', 'pérdida')} = {fmt(f(w), 3)}</>}
        </span>
      </div>
    </Figure>
  )
}

/* ---------------------------------------------------- figure 2: fit a line */

function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const DATA = (() => {
  const r = mulberry32(7)
  const pts: [number, number][] = []
  for (let i = 0; i < 24; i++) {
    const x = 0.2 + r() * 4.6
    const noise = (r() + r() + r() - 1.5) * 0.9
    pts.push([x, 0.6 * x + 1.2 + noise])
  }
  return pts
})()

function mse(w: number, b: number, idx?: number[]) {
  const set = idx ? idx.map((i) => DATA[i]) : DATA
  let s = 0
  for (const [x, y] of set) s += (w * x + b - y) ** 2
  return s / set.length
}
function grad(w: number, b: number, idx?: number[]): [number, number] {
  const set = idx ? idx.map((i) => DATA[i]) : DATA
  let gw = 0, gb = 0
  for (const [x, y] of set) { const e = w * x + b - y; gw += e * x; gb += e }
  return [(2 * gw) / set.length, (2 * gb) / set.length]
}
const BEST = (() => {
  const n = DATA.length
  const mx = DATA.reduce((s, p) => s + p[0], 0) / n, my = DATA.reduce((s, p) => s + p[1], 0) / n
  let sxy = 0, sxx = 0
  for (const [x, y] of DATA) { sxy += (x - mx) * (y - my); sxx += (x - mx) ** 2 }
  const w = sxy / sxx
  return [w, my - w * mx] as const
})()

const WR: [number, number] = [-1, 2.2]
const BR: [number, number] = [-2, 4.5]
const XR: [number, number] = [0, 5]
const YR: [number, number] = [-1, 6]
const BOX2 = { x0: 46, x1: 312, y0: 12, y1: 236 }
const START: [number, number] = [-0.6, 3.8]

/** The loss over the (w, b) plane as a small image in bands of equal loss, stronger color where it is lower. */
function useLossImage(t: Theme) {
  return useMemo(() => {
    const nx = 214, ny = 150
    const cv = document.createElement('canvas'); cv.width = nx; cv.height = ny
    const ctx = cv.getContext('2d')!
    const img = ctx.createImageData(nx, ny)
    const vals: number[] = []
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const w = WR[0] + ((i + 0.5) / nx) * (WR[1] - WR[0])
      const b = BR[1] - ((j + 0.5) / ny) * (BR[1] - BR[0])
      vals.push(Math.log(mse(w, b)))
    }
    const lo = Math.min(...vals), hi = Math.max(...vals)
    const [r, g, bl] = t.series[0]
    vals.forEach((v, k) => {
      // 9 bands on a log scale, so the shape of the valley reads like contour lines
      const s = Math.floor((1 - (v - lo) / (hi - lo)) * 9) / 9
      img.data[k * 4] = r; img.data[k * 4 + 1] = g; img.data[k * 4 + 2] = bl
      img.data[k * 4 + 3] = Math.round(255 * (0.03 + 0.75 * s ** 1.5))
    })
    ctx.putImageData(img, 0, 0)
    return cv
  }, [t])
}

function LineFitFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [lr, setLr] = useState(0.03)
  const [batch, setBatch] = useState<0 | 4>(0)
  const [path, setPath] = useState<[number, number][]>([START])
  const [running, setRunning] = useState(false)
  const [w, b] = path[path.length - 1]
  const gone = !Number.isFinite(w + b) || Math.abs(w) > 1e3 || Math.abs(b) > 1e3

  const step = () => setPath((p) => {
    const [cw, cb] = p[p.length - 1]
    if (!Number.isFinite(cw + cb) || Math.abs(cw) > 1e3 || Math.abs(cb) > 1e3) return p
    const idx = batch ? Array.from({ length: batch }, () => Math.floor(Math.random() * DATA.length)) : undefined
    const [gw, gb] = grad(cw, cb, idx)
    return [...p, [cw - lr * gw, cb - lr * gb]]
  })

  useEffect(() => {
    if (!running) return
    const id = setInterval(step, 60)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, lr, batch])

  useEffect(() => {
    if (!running) return
    const n = path.length
    if (gone || n > 600) { setRunning(false); return }
    if (!batch && n > 1) {
      const [gw, gb] = grad(w, b)
      if (Math.hypot(gw, gb) < 2e-3) setRunning(false)
    }
  }, [path, running, gone, batch, w, b])

  const restart = (p: [number, number]) => { setRunning(false); setPath([p]) }

  const drawData = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { sx, sy } = axes(ctx, t, BOX2, XR, YR, 'x', 'y')
    for (const [x, y] of DATA) dot(ctx, sx(x), sy(y), 4, t.muted)
    if (gone) return
    ctx.save()
    ctx.beginPath(); ctx.rect(BOX2.x0, BOX2.y0, BOX2.x1 - BOX2.x0, BOX2.y1 - BOX2.y0); ctx.clip()
    ctx.beginPath(); ctx.moveTo(sx(XR[0]), sy(w * XR[0] + b)); ctx.lineTo(sx(XR[1]), sy(w * XR[1] + b))
    ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 2.5; ctx.stroke()
    ctx.restore()
  }

  return (
    <Figure wide caption={lang === 'es'
      ? <>A la izquierda, los puntos y la recta actual. A la derecha, la pérdida para cada par (<i>w</i>, <i>b</i>): entre
        más intenso el color, menor la pérdida. La cruz marca la mejor recta. Haz clic a la derecha para empezar desde otra recta.</>
      : <>Left, the points and the current line. Right, the loss for every pair (<i>w</i>, <i>b</i>):
        the stronger the color, the lower the loss. The cross marks the best line. Click on the right to start from another line.</>}>
      <div className="lfig-controls">
        <LogSlider label={t_('Learning rate η', 'Tasa de aprendizaje η')} value={lr} lo={0.003} hi={0.2} onChange={setLr} />
        <div className="seg" role="group" aria-label={t_('Points per step', 'Puntos por paso')}>
          <button className={batch === 0 ? 'on' : ''} onClick={() => setBatch(0)}>{t_('All points', 'Todos los puntos')}</button>
          <button className={batch === 4 ? 'on' : ''} onClick={() => setBatch(4)}>{t_('4 points per step', '4 puntos por paso')}</button>
        </div>
      </div>
      <div className="lfig-row">
        <Plot w={324} h={270} draw={drawData} deps={[w, b, gone]} label={t_('Data points and the line the model draws through them', 'Los puntos y la recta que el modelo traza entre ellos')} />
        <LossPlane path={path} gone={gone} onPick={restart} />
      </div>
      <div className="lfig-controls">
        <button className="ghost" onClick={step} disabled={running || gone}>{t_('Step', 'Paso')}</button>
        <button onClick={() => setRunning((r) => !r)} disabled={gone}>{running ? t_('Pause', 'Pausa') : t_('Run', 'Correr')}</button>
        <button className="ghost" onClick={() => restart(path[0])}>{t_('Reset', 'Reiniciar')}</button>
        <span className="stat-line">
          {gone
            ? t_('The steps grew until the numbers blew up. Lower the learning rate and press Reset.',
              'Los pasos crecieron hasta que los números se dispararon. Baja la tasa de aprendizaje y presiona Reiniciar.')
            : <>{t_('step', 'paso')} {path.length - 1} · w = {fmt(w)} · b = {fmt(b)} · {t_('loss', 'pérdida')} = {fmt(mse(w, b), 3)}</>}
        </span>
      </div>
    </Figure>
  )
}

function LossPlane({ path, gone, onPick }: { path: [number, number][]; gone: boolean; onPick: (p: [number, number]) => void }) {
  const lang = useLearnLang()
  const img = useLossImage(useTheme())
  const sx = scale(WR[0], WR[1], BOX2.x0, BOX2.x1), sy = scale(BR[0], BR[1], BOX2.y1, BOX2.y0)

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(img, BOX2.x0, BOX2.y0, BOX2.x1 - BOX2.x0, BOX2.y1 - BOX2.y0)
    axes(ctx, t, BOX2, WR, BR, tr(lang, 'w (slope)', 'w (pendiente)'), tr(lang, 'b (intercept)', 'b (ordenada)'))
    ctx.save()
    ctx.beginPath(); ctx.rect(BOX2.x0, BOX2.y0, BOX2.x1 - BOX2.x0, BOX2.y1 - BOX2.y0); ctx.clip()
    // the best (w, b)
    const bx = sx(BEST[0]), by = sy(BEST[1])
    ctx.strokeStyle = t.text; ctx.lineWidth = 2
    ctx.beginPath(); ctx.moveTo(bx - 6, by - 6); ctx.lineTo(bx + 6, by + 6); ctx.moveTo(bx + 6, by - 6); ctx.lineTo(bx - 6, by + 6); ctx.stroke()
    // the path
    const c = t.series[1]
    const pts = path.filter(([w, b]) => Number.isFinite(w + b) && Math.abs(w) < 1e3 && Math.abs(b) < 1e3)
    ctx.beginPath()
    pts.forEach(([w, b], i) => (i === 0 ? ctx.moveTo(sx(w), sy(b)) : ctx.lineTo(sx(w), sy(b))))
    ctx.strokeStyle = rgb(c, 0.85); ctx.lineWidth = 1.5; ctx.stroke()
    if (pts.length < 80) pts.slice(0, -1).forEach(([w, b]) => dot(ctx, sx(w), sy(b), 2.5, rgb(c, 0.85)))
    if (!gone) { const [w, b] = path[path.length - 1]; dot(ctx, sx(w), sy(b), 6, rgb(c), t.panel) }
    ctx.restore()
  }

  return (
    <Plot w={324} h={270} draw={draw} deps={[path, gone, img, lang]} label={tr(lang, 'The loss over every slope and intercept, with the path gradient descent takes', 'La pérdida para cada pendiente y ordenada, con el camino que sigue el descenso de gradiente')}
      onPointer={(x, y, kind) => {
        if (kind !== 'down' || x < BOX2.x0 || x > BOX2.x1 || y < BOX2.y0 || y > BOX2.y1) return
        onPick([+sx.inv(x).toFixed(2), +sy.inv(y).toFixed(2)])
      }} />
  )
}
