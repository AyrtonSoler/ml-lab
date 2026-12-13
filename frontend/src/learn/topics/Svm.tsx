import { useMemo, useRef, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, LogSlider, Plot, Readout, dot, gauss, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, drawRegions, frame, sx, sy, type P } from '../plane'

export function Svm() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Hinge = () => (
  <math display="block">
    <mfrac><mn>1</mn><mn>2</mn></mfrac><msup><mrow><mo>‖</mo><mi>w</mi><mo>‖</mo></mrow><mn>2</mn></msup><mo>+</mo>
    <mi>C</mi><munder><mo>∑</mo><mi>i</mi></munder><mi>max</mi><mo>(</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>−</mo>
    <msub><mi>y</mi><mi>i</mi></msub><mo>(</mo><mi>w</mi><mo>·</mo><msub><mi>x</mi><mi>i</mi></msub><mo>+</mo><mi>b</mi><mo>)</mo><mo>)</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        When two classes can be split by a straight line, there are usually many lines that do it. A support vector
        machine picks the one that stays as far as possible from the nearest points of both classes.
      </p>

      <h2>The widest street</h2>
      <p>
        Picture the boundary as the middle of a street, with the two classes on either side. The SVM makes the street as
        wide as it can without points standing in it. The width is called the <em>margin</em>. A wide margin means small
        changes in a point's features are unlikely to push it across the line, which tends to generalize well.
      </p>
      <p>
        Only the points on the edges of the street decide where it goes. They are the <em>support vectors</em>, and the
        model is fully described by them. Every other point could move, or disappear, without changing anything, as long
        as it stays off the street.
      </p>

      <SvmFigure />

      <h2>C: how strict the margin is</h2>
      <p>
        Real classes overlap, so some points have to be allowed inside the street or on the wrong side. Training
        balances two goals, a wide street and few points violating it:
      </p>
      <Hinge />
      <p>
        The first term is small when the street is wide (its width is 2/‖<i>w</i>‖). The second adds a cost for every
        point inside the street or across it, growing with how far in it is. This is called the hinge loss. <i>C</i>{' '}
        sets the balance. With a large <i>C</i>, violations are expensive, so the street narrows to fit the training
        points, which can overfit. With a small <i>C</i>, the street widens and lets more points in, which is smoother
        and can underfit. In the figure, lower <i>C</i> and watch more points become support vectors.
      </p>

      <h2>Curved boundaries: kernels</h2>
      <p>
        A straight street cannot separate two rings, one inside the other. The <em>kernel trick</em> lets the SVM work as
        if the points had been mapped into a space with more dimensions, where a flat boundary does separate them, without
        ever computing that space. The usual choice is the RBF kernel, which measures similarity by distance. Its setting
        <i> gamma</i> controls how far each point's influence reaches: a large gamma gives tight, wiggly boundaries
        around individual points, and a small one gives smooth, broad ones.
      </p>
      <p>
        SVMs need scaled features, since the margin is measured as a distance. Training with a kernel also gets slow on
        large datasets, because the cost grows faster than the number of rows. They shine on small and medium datasets
        with many features, such as text classification.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/classic">Classic ML</a> the SVM uses the RBF kernel by default and offers linear,
        polynomial and sigmoid kernels, with <i>C</i> and gamma. On large tables it trains on a sample of the rows to
        keep the time reasonable. <a href="#/play/boundaries">Boundaries</a> in Playground shows its curved regions next
        to other models.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Cuando dos clases se pueden separar con una recta, normalmente hay muchas rectas que lo hacen. Una máquina de
        soporte vectorial (SVM) elige la que queda lo más lejos posible de los puntos más cercanos de las dos clases.
      </p>

      <h2>La calle más ancha</h2>
      <p>
        Imagina la frontera como el centro de una calle, con cada clase a un lado. La SVM hace la calle tan ancha como
        puede sin que haya puntos parados en ella. Ese ancho se llama <em>margen</em>. Un margen ancho significa que es
        poco probable que un cambio chico en las variables de un punto lo pase al otro lado, y eso suele generalizar
        bien.
      </p>
      <p>
        Solo los puntos en las orillas de la calle deciden dónde queda. Son los <em>vectores de soporte</em>, y el modelo
        queda descrito por completo con ellos. Cualquier otro punto podría moverse, o desaparecer, sin cambiar nada,
        mientras no se meta a la calle.
      </p>

      <SvmFigure />

      <h2>C: qué tan estricto es el margen</h2>
      <p>
        Las clases reales se mezclan, así que hay que permitir algunos puntos dentro de la calle o del lado equivocado. El
        entrenamiento equilibra dos metas, una calle ancha y pocos puntos que la invadan:
      </p>
      <Hinge />
      <p>
        El primer término es chico cuando la calle es ancha (su ancho es 2/‖<i>w</i>‖). El segundo suma un costo por
        cada punto dentro de la calle o del otro lado, más grande entre más adentro esté. A esto se le llama pérdida
        bisagra (hinge loss). <i>C</i> define el equilibrio. Con un <i>C</i> grande, invadir sale caro, así que la calle
        se angosta para acomodar los puntos de entrenamiento, y eso puede sobreajustar. Con un <i>C</i> chico, la calle
        se ensancha y deja entrar más puntos, lo que es más suave y puede subajustar. En la figura, baja <i>C</i> y mira
        cómo más puntos se vuelven vectores de soporte.
      </p>

      <h2>Fronteras curvas: kernels</h2>
      <p>
        Una calle recta no puede separar dos anillos, uno dentro del otro. El <em>truco del kernel</em> deja que la SVM
        trabaje como si los puntos se hubieran llevado a un espacio con más dimensiones, donde una frontera plana sí los
        separa, sin calcular nunca ese espacio. La opción usual es el kernel RBF, que mide la similitud por la distancia.
        Su ajuste <i>gamma</i> controla hasta dónde llega la influencia de cada punto: un gamma grande da fronteras
        apretadas y onduladas alrededor de puntos sueltos, y uno chico da fronteras suaves y amplias.
      </p>
      <p>
        Las SVM necesitan variables escaladas, porque el margen se mide como una distancia. Entrenar con un kernel también
        se vuelve lento con muchos datos, porque el costo crece más rápido que el número de filas. Brillan con conjuntos
        chicos y medianos con muchas variables, como la clasificación de textos.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/classic">Classic ML</a> la SVM usa el kernel RBF por defecto y ofrece kernels lineal,
        polinómico y sigmoide, con <i>C</i> y gamma. Con tablas grandes entrena con una muestra de las filas para que el
        tiempo sea razonable. <a href="#/play/boundaries">Boundaries</a> en Playground muestra sus regiones curvas junto
        a otros modelos.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: a linear SVM you can push around */

const START: P[] = (() => {
  const r = mulberry32(31)
  const out: P[] = []
  for (let i = 0; i < 36; i++) {
    const c = i % 2
    out.push({ x: (c ? 0.62 : -0.62) + gauss(r) * 0.26, y: (c ? 0.22 : -0.22) + gauss(r) * 0.26, c })
  }
  return out
})()

/** Linear SVM by dual coordinate descent (Hsieh et al., 2008); the bias is learned as a weight on a constant feature. */
function fitSvm(pts: P[], C: number) {
  const X = pts.map((p) => [p.x, p.y, 1]), Y = pts.map((p) => (p.c ? 1 : -1))
  const a = pts.map(() => 0), w = [0, 0, 0]
  const Q = X.map((x) => x[0] * x[0] + x[1] * x[1] + 1)
  for (let ep = 0; ep < 600; ep++) {
    let moved = 0
    for (let i = 0; i < pts.length; i++) {
      const G = Y[i] * (w[0] * X[i][0] + w[1] * X[i][1] + w[2]) - 1
      const na = Math.min(Math.max(a[i] - G / Q[i], 0), C)
      const d = na - a[i]
      if (d !== 0) { for (let j = 0; j < 3; j++) w[j] += d * Y[i] * X[i][j]; a[i] = na; moved = Math.max(moved, Math.abs(d)) }
    }
    if (moved < 1e-7) break
  }
  return { w: [w[0], w[1]] as [number, number], b: w[2], sv: a.map((v) => v > 1e-6) }
}

function SvmFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [pts, setPts] = useState<P[]>(START)
  const [C, setC] = useState(10)
  const drag = useRef<number | null>(null)
  const m = useMemo(() => fitSvm(pts, C), [pts, C])
  const norm = Math.hypot(m.w[0], m.w[1])
  const f = (x: number, y: number) => m.w[0] * x + m.w[1] * y + m.b
  const wrong = pts.filter((p) => (f(p.x, p.y) > 0 ? 1 : 0) !== p.c).length
  const inside = pts.filter((p) => Math.abs(f(p.x, p.y)) < 0.98).length

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { x0, x1, y0, y1 } = PLANE.box
    drawRegions(ctx, t, (x, y) => { const v = Math.max(-1, Math.min(1, f(x, y))); return [0.5 - v / 2, 0.5 + v / 2] }, 4)
    // the street: f = -1, 0, +1
    const line = (level: number, dash: number[], width: number) => {
      ctx.setLineDash(dash); ctx.strokeStyle = t.text; ctx.lineWidth = width
      ctx.beginPath()
      if (Math.abs(m.w[1]) > Math.abs(m.w[0])) {
        const yAt = (x: number) => (level - m.b - m.w[0] * x) / m.w[1]
        ctx.moveTo(x0, sy(yAt(sx.inv(x0)))); ctx.lineTo(x1, sy(yAt(sx.inv(x1))))
      } else {
        const xAt = (y: number) => (level - m.b - m.w[1] * y) / m.w[0]
        ctx.moveTo(sx(xAt(sy.inv(y0))), y0); ctx.lineTo(sx(xAt(sy.inv(y1))), y1)
      }
      ctx.stroke(); ctx.setLineDash([])
    }
    ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, x1 - x0, y1 - y0); ctx.clip()
    if (norm > 1e-6) { line(-1, [6, 5], 1.25); line(1, [6, 5], 1.25); line(0, [], 2.25) }
    pts.forEach((p, i) => {
      if (m.sv[i]) { ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 10, 0, Math.PI * 2); ctx.strokeStyle = t.text; ctx.lineWidth = 1.75; ctx.stroke() }
      dot(ctx, sx(p.x), sy(p.y), 5, rgb(t.series[p.c]), t.panel)
    })
    ctx.restore()
    frame(ctx, t)
  }

  return (
    <Figure caption={t_(
      'The solid line is the boundary and the dashed lines are the edges of the street. Circled points are the support vectors. Drag points around: moving a support vector moves the street, while moving any other point changes nothing until it enters the street.',
      'La línea continua es la frontera y las punteadas son las orillas de la calle. Los puntos encerrados en un círculo son los vectores de soporte. Arrastra puntos: mover un vector de soporte mueve la calle, y mover cualquier otro punto no cambia nada hasta que entra a la calle.')}>
      <div className="lfig-controls">
        <LogSlider label="C" value={C} lo={0.01} hi={100} onChange={setC} digits={2} />
        <button onClick={() => setPts(START)}>{t_('Reset the points', 'Volver a los puntos iniciales')}</button>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[m, lang]} label={t_('A linear support vector machine with its margin', 'Una máquina de soporte vectorial lineal con su margen')}
        onPointer={(px, py, kind) => {
          if (kind === 'down') {
            let best = -1, d = 14
            pts.forEach((p, i) => { const e = Math.hypot(sx(p.x) - px, sy(p.y) - py); if (e < d) { d = e; best = i } })
            drag.current = best >= 0 ? best : null
          } else if (kind === 'move' && drag.current !== null) {
            const i = drag.current
            const x = Math.max(-1.45, Math.min(1.45, sx.inv(px))), y = Math.max(-0.95, Math.min(0.95, sy.inv(py)))
            setPts((ps) => ps.map((p, k) => (k === i ? { ...p, x, y } : p)))
          } else if (kind === 'up') drag.current = null
        }} />
      <Readout items={[
        [t_('Street width', 'Ancho de la calle'), norm > 1e-6 ? (2 / norm).toFixed(2) : '∞'],
        [t_('Support vectors', 'Vectores de soporte'), String(m.sv.filter(Boolean).length)],
        [t_('Points inside the street', 'Puntos dentro de la calle'), String(inside)],
        [t_('On the wrong side', 'Del lado equivocado'), String(wrong)],
      ]} />
    </Figure>
  )
}
