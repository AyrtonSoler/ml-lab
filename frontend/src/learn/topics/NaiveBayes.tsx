import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, gauss, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, accuracy, drawPoints, drawRegions, frame, makeData, nClasses, pct, sx, sy, type P } from '../plane'

export function NaiveBayes() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Bayes = () => (
  <math display="block">
    <mi>P</mi><mo>(</mo><mtext>class</mtext><mo>∣</mo><mi>x</mi><mo>)</mo><mo>∝</mo>
    <mi>P</mi><mo>(</mo><mtext>class</mtext><mo>)</mo><mo>×</mo>
    <mi>P</mi><mo>(</mo><msub><mi>x</mi><mn>1</mn></msub><mo>∣</mo><mtext>class</mtext><mo>)</mo><mo>×</mo>
    <mi>P</mi><mo>(</mo><msub><mi>x</mi><mn>2</mn></msub><mo>∣</mo><mtext>class</mtext><mo>)</mo><mo>×</mo><mo>⋯</mo>
  </math>
)
const BayesEs = () => (
  <math display="block">
    <mi>P</mi><mo>(</mo><mtext>clase</mtext><mo>∣</mo><mi>x</mi><mo>)</mo><mo>∝</mo>
    <mi>P</mi><mo>(</mo><mtext>clase</mtext><mo>)</mo><mo>×</mo>
    <mi>P</mi><mo>(</mo><msub><mi>x</mi><mn>1</mn></msub><mo>∣</mo><mtext>clase</mtext><mo>)</mo><mo>×</mo>
    <mi>P</mi><mo>(</mo><msub><mi>x</mi><mn>2</mn></msub><mo>∣</mo><mtext>clase</mtext><mo>)</mo><mo>×</mo><mo>⋯</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Naive Bayes learns what each class usually looks like, one feature at a time, and then asks which class makes a
        new example most likely. It trains in a single pass over the data and is hard to beat when data is scarce.
      </p>

      <h2>Turning the question around</h2>
      <p>
        We want the probability of each class given the features. Bayes' rule says that is proportional to how common
        the class is overall times how likely these features are for that class. The <em>naive</em> part is assuming
        that, within a class, the features are independent of each other, so the likelihood splits into one simple
        factor per feature:
      </p>
      <Bayes />
      <p>
        Take a spam filter. Say 30% of emails are spam, the word “winner” appears in 20% of spam and 1% of normal
        email. For an email containing “winner”, spam scores 0.3 × 0.20 = 0.06 and normal scores 0.7 × 0.01 = 0.007.
        Dividing by the total, 0.06 / 0.067, the email is spam with probability about 0.9. Each further word multiplies
        in one more factor.
      </p>

      <h2>Kinds of naive Bayes</h2>
      <p>
        The factors depend on the kind of feature. For numbers, <em>Gaussian</em> naive Bayes stores each class's mean
        and spread for every feature and uses a bell curve. For word counts, <em>multinomial</em> naive Bayes stores how
        often each word appears in each class. In both cases training is just counting and averaging, which is why it is
        so fast.
      </p>

      <NbFigure />

      <h2>When the assumption is wrong</h2>
      <p>
        Features are rarely independent. “Free” and “prize” tend to appear together in spam, and naive Bayes counts
        that evidence twice. The result is probabilities that are too extreme, often near 0 or 1. The ranking of the
        classes, though, is often still right, so the predicted class can be good even when the probabilities are not
        to be trusted. In the figure, switch to the tilted groups: each class is a diagonal streak, the model can only
        describe it with an upright oval, and the boundary still lands roughly in the right place.
      </p>
      <p>
        One practical detail: a word never seen in a class would give that class probability zero, whatever else the
        email says. Counts are therefore smoothed by adding a small amount to each one. The Gaussian version does the
        same by adding a little to every variance.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/classic">Classic ML</a> has Gaussian naive Bayes. It trains almost instantly, which makes
        it a useful first baseline: if a slower model cannot beat it, the extra complexity is not paying off.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Naive Bayes aprende cómo se ve normalmente cada clase, una variable a la vez, y luego pregunta qué clase hace más
        probable un ejemplo nuevo. Entrena en una sola pasada por los datos y es difícil de superar cuando hay pocos
        datos.
      </p>

      <h2>Darle la vuelta a la pregunta</h2>
      <p>
        Queremos la probabilidad de cada clase dadas las variables. La regla de Bayes dice que es proporcional a qué tan
        común es la clase en general por qué tan probables son esas variables en esa clase. Lo <em>ingenuo</em> (naive)
        es suponer que, dentro de una clase, las variables son independientes entre sí, así que la verosimilitud se
        separa en un factor simple por variable:
      </p>
      <BayesEs />
      <p>
        Piensa en un filtro de spam. Digamos que el 30% de los correos son spam, y la palabra “ganador” aparece en el 20%
        del spam y en el 1% del correo normal. Para un correo con “ganador”, spam da 0.3 × 0.20 = 0.06 y normal da
        0.7 × 0.01 = 0.007. Al dividir entre el total, 0.06 / 0.067, el correo es spam con probabilidad cercana a 0.9.
        Cada palabra extra multiplica un factor más.
      </p>

      <h2>Tipos de naive Bayes</h2>
      <p>
        Los factores dependen del tipo de variable. Para números, el naive Bayes <em>gaussiano</em> guarda la media y la
        dispersión de cada variable en cada clase y usa una campana. Para conteos de palabras, el naive Bayes
        <em> multinomial</em> guarda qué tan seguido aparece cada palabra en cada clase. En los dos casos entrenar es solo
        contar y promediar, y por eso es tan rápido.
      </p>

      <NbFigure />

      <h2>Cuando la suposición falla</h2>
      <p>
        Las variables casi nunca son independientes. “Gratis” y “premio” suelen aparecer juntas en el spam, y naive Bayes
        cuenta esa evidencia dos veces. El resultado son probabilidades demasiado extremas, muchas veces cerca de 0 o de
        1. Aun así, el orden de las clases suele ser correcto, así que la clase predicha puede ser buena aunque las
        probabilidades no sean confiables. En la figura, cambia a los grupos inclinados: cada clase es una franja
        diagonal, el modelo solo puede describirla con un óvalo derecho, y aun así la frontera queda más o menos en su
        lugar.
      </p>
      <p>
        Un detalle práctico: una palabra que nunca apareció en una clase le daría probabilidad cero a esa clase, diga lo
        que diga el resto del correo. Por eso los conteos se suavizan sumando un poco a cada uno. La versión gaussiana
        hace lo mismo sumando un poco a cada varianza.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/classic">Classic ML</a> tiene naive Bayes gaussiano. Entrena casi al instante, así que sirve
        como primera referencia: si un modelo más lento no lo supera, la complejidad extra no está valiendo la pena.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

type Kind = 'blobs' | 'tilted'

function tilted(n: number, seed: number): P[] {
  const r = mulberry32(seed), out: P[] = []
  for (let i = 0; i < n; i++) {
    const c = i % 2, u = gauss(r) * 0.42, v = gauss(r) * 0.09
    const cx = c ? 0.22 : -0.22, cy = c ? -0.22 : 0.22
    out.push({ x: cx + (u + v) * 0.707, y: cy + (u - v) * 0.707, c })
  }
  return out
}

type Fit = { prior: number[]; mx: number[]; my: number[]; vx: number[]; vy: number[] }

function fit(pts: P[], k: number): Fit {
  const f: Fit = { prior: [], mx: [], my: [], vx: [], vy: [] }
  for (let c = 0; c < k; c++) {
    const q = pts.filter((p) => p.c === c), n = q.length
    const mx = q.reduce((s, p) => s + p.x, 0) / n, my = q.reduce((s, p) => s + p.y, 0) / n
    f.prior.push(n / pts.length); f.mx.push(mx); f.my.push(my)
    f.vx.push(q.reduce((s, p) => s + (p.x - mx) ** 2, 0) / n + 1e-4)
    f.vy.push(q.reduce((s, p) => s + (p.y - my) ** 2, 0) / n + 1e-4)
  }
  return f
}

function posterior(f: Fit, x: number, y: number) {
  const lp = f.prior.map((pr, c) => Math.log(pr)
    - 0.5 * Math.log(f.vx[c]) - (x - f.mx[c]) ** 2 / (2 * f.vx[c])
    - 0.5 * Math.log(f.vy[c]) - (y - f.my[c]) ** 2 / (2 * f.vy[c]))
  const m = Math.max(...lp), e = lp.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}

function NbFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [kind, setKind] = useState<Kind>('blobs')
  const [q, setQ] = useState({ x: 0, y: 0 })
  const pts = useMemo(() => (kind === 'blobs' ? makeData('blobs', 150, 5, 1.2) : tilted(150, 6)), [kind])
  const k = nClasses(pts)
  const f = useMemo(() => fit(pts, k), [pts, k])
  const predict = useMemo(() => (x: number, y: number) => posterior(f, x, y), [f])
  const acc = useMemo(() => accuracy(predict, pts), [predict, pts])
  const atQ = predict(q.x, q.y)

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, predict, 5)
    drawPoints(ctx, t, pts, false, 4)
    const px = sx(1) - sx(0), py = sy(0) - sy(1)
    for (let c = 0; c < k; c++) {
      for (const m of [1, 2]) {
        ctx.beginPath()
        ctx.ellipse(sx(f.mx[c]), sy(f.my[c]), m * Math.sqrt(f.vx[c]) * px, m * Math.sqrt(f.vy[c]) * py, 0, 0, Math.PI * 2)
        ctx.strokeStyle = rgb(t.series[c]); ctx.lineWidth = m === 1 ? 2.25 : 1.25
        ctx.setLineDash(m === 1 ? [] : [5, 5]); ctx.stroke(); ctx.setLineDash([])
      }
    }
    ctx.beginPath(); ctx.moveTo(sx(q.x) - 7, sy(q.y)); ctx.lineTo(sx(q.x) + 7, sy(q.y)); ctx.moveTo(sx(q.x), sy(q.y) - 7); ctx.lineTo(sx(q.x), sy(q.y) + 7)
    ctx.strokeStyle = t.text; ctx.lineWidth = 2.5; ctx.stroke()
    frame(ctx, t)
  }

  const names = [t_('Blue', 'Azul'), t_('Orange', 'Naranja'), t_('Green', 'Verde')]
  return (
    <Figure caption={t_(
      'The ovals are what the model learned about each class: the mean of each feature and its spread, at one and two standard deviations. They can only be upright, because the features are treated as independent. The background is the class with the highest probability. Click anywhere to move the cross.',
      'Los óvalos son lo que el modelo aprendió de cada clase: la media de cada variable y su dispersión, a una y dos desviaciones estándar. Solo pueden estar derechos, porque las variables se tratan como independientes. El fondo es la clase con mayor probabilidad. Haz clic en cualquier lugar para mover la cruz.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={kind === 'blobs' ? 'on' : ''} onClick={() => setKind('blobs')}>{t_('Three groups', 'Tres grupos')}</button>
          <button className={kind === 'tilted' ? 'on' : ''} onClick={() => setKind('tilted')}>{t_('Tilted groups', 'Grupos inclinados')}</button>
        </div>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[f, q, lang]} label={t_('Gaussian naive Bayes on two features', 'Naive Bayes gaussiano con dos variables')}
        onPointer={(px, py, kind) => { if (kind !== 'up') setQ({ x: sx.inv(px), y: sy.inv(py) }) }} />
      <Readout items={[
        [t_('Training accuracy', 'Exactitud en entrenamiento'), pct(acc)],
        ...atQ.map((p, c) => [t_(`${names[c]} at the cross`, `${names[c]} en la cruz`), p.toFixed(3)] as [string, string]),
      ]} />
    </Figure>
  )
}
