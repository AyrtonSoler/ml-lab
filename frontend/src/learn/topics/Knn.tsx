import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, accuracy, drawPoints, drawRegions, frame, makeData, nClasses, pct, sx, sy, type P, type Shape } from '../plane'

export function Knn() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        k-nearest neighbors does no training at all. It keeps every training example, and to classify a new point it
        finds the <i>k</i> examples closest to it and lets them vote.
      </p>

      <h2>How it decides</h2>
      <p>
        Closeness is usually the ordinary straight-line distance between two rows, treating each feature as one
        direction in space. With <i>k</i> = 5 the model finds the five nearest training points and predicts the class
        most of them have. The share of votes doubles as a rough probability: four of five votes means 0.8. For a
        regression target, it averages the neighbors' values instead.
      </p>

      <KnnFigure />

      <h2>Choosing k</h2>
      <p>
        At <i>k</i> = 1 every training point decides the region around it. The boundary goes around each odd point,
        training accuracy is 100% because each point is its own nearest neighbor, and validation accuracy is lower:
        that is overfitting. As <i>k</i> grows, single points matter less and the boundary smooths out. Push it too far
        and the majority class starts to win everywhere near it, so the model underfits. A good <i>k</i> is found on
        the validation set, and odd values avoid ties between two classes.
      </p>

      <h2>What to watch out for</h2>
      <ul>
        <li><b>Scale.</b> Distance adds up the differences in every feature. If one feature is in thousands and another
          in fractions, the first decides alone. Always scale the features first.</li>
        <li><b>Many features.</b> In hundreds of dimensions, every point is nearly as far from every other, and “nearest”
          stops meaning much. kNN works best with a modest number of meaningful features.</li>
        <li><b>Prediction cost.</b> Training is instant, but each prediction compares the new row with every stored row.
          With millions of rows that gets slow, unless an index such as a k-d tree narrows the search.</li>
      </ul>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/classic">Classic ML</a>, k-nearest neighbors tries every <i>k</i> from 1 to 30 by
        default and plots training and validation accuracy for each, so you can see where it stops overfitting and
        starts underfitting. More settings let votes count by distance and change how distance is measured.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        k vecinos más cercanos no entrena nada. Guarda todos los ejemplos de entrenamiento, y para clasificar un punto
        nuevo busca los <i>k</i> ejemplos más cercanos y los deja votar.
      </p>

      <h2>Cómo decide</h2>
      <p>
        La cercanía suele ser la distancia en línea recta entre dos filas, tratando cada variable como una dirección en
        el espacio. Con <i>k</i> = 5 el modelo busca los cinco puntos de entrenamiento más cercanos y predice la clase
        que tiene la mayoría. La proporción de votos sirve también como una probabilidad aproximada: cuatro de cinco
        votos es 0.8. Si el objetivo es un número, promedia los valores de los vecinos.
      </p>

      <KnnFigure />

      <h2>Cómo elegir k</h2>
      <p>
        Con <i>k</i> = 1 cada punto de entrenamiento decide la zona que lo rodea. La frontera rodea cada punto raro, la
        exactitud de entrenamiento es 100% porque cada punto es su propio vecino más cercano, y la de validación es más
        baja: eso es sobreajuste. Al subir <i>k</i>, los puntos sueltos importan menos y la frontera se suaviza. Si te
        pasas, la clase mayoritaria empieza a ganar en todo lo que tiene cerca, y el modelo subajusta. Un buen <i>k</i>{' '}
        se encuentra con el conjunto de validación, y los valores impares evitan empates entre dos clases.
      </p>

      <h2>Cuidado con</h2>
      <ul>
        <li><b>La escala.</b> La distancia suma las diferencias en cada variable. Si una está en miles y otra en
          fracciones, la primera decide sola. Escala siempre las variables antes.</li>
        <li><b>Muchas variables.</b> En cientos de dimensiones, todos los puntos quedan casi igual de lejos entre sí, y
          “el más cercano” deja de significar mucho. kNN funciona mejor con pocas variables que sí importen.</li>
        <li><b>El costo de predecir.</b> Entrenar es instantáneo, pero cada predicción compara la fila nueva con todas
          las guardadas. Con millones de filas se vuelve lento, a menos que un índice, como un k-d tree, acote la
          búsqueda.</li>
      </ul>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/classic">Classic ML</a>, k-nearest neighbors prueba por defecto cada <i>k</i> del 1
        al 30 y grafica la exactitud de entrenamiento y de validación para cada uno, así que puedes ver dónde deja de
        sobreajustar y empieza a subajustar. En More settings puedes hacer que los votos cuenten según la distancia y
        cambiar cómo se mide la distancia.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

function knn(train: P[], k: number, nc: number) {
  return (x: number, y: number) => {
    const d = train.map((p, i) => [(p.x - x) ** 2 + (p.y - y) ** 2, i])
    d.sort((a, b) => a[0] - b[0])
    const v = Array(nc).fill(0)
    for (let j = 0; j < Math.min(k, d.length); j++) v[train[d[j][1]].c]++
    return v.map((c) => c / Math.min(k, d.length))
  }
}

function KnnFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('moons')
  const [k, setK] = useState(1)
  const [q, setQ] = useState<{ x: number; y: number } | null>({ x: 0.1, y: 0.15 })
  const { train, held } = useMemo(() => ({ train: makeData(shape, 120, 3, 1.5), held: makeData(shape, 90, 77, 1.5) }), [shape])
  const nc = nClasses(train)
  const predict = useMemo(() => knn(train, k, nc), [train, k, nc])
  const accT = useMemo(() => accuracy(predict, train), [predict, train])
  const accV = useMemo(() => accuracy(predict, held), [predict, held])

  const near = q ? train.map((p, i) => [(p.x - q.x) ** 2 + (p.y - q.y) ** 2, i]).sort((a, b) => a[0] - b[0]).slice(0, k).map(([, i]) => train[i]) : []
  const votes = Array(nc).fill(0)
  near.forEach((p) => votes[p.c]++)

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, predict)
    drawPoints(ctx, t, held, true, 3.5)
    drawPoints(ctx, t, train)
    if (q) {
      for (const p of near) {
        ctx.beginPath(); ctx.moveTo(sx(q.x), sy(q.y)); ctx.lineTo(sx(p.x), sy(p.y))
        ctx.strokeStyle = rgb(t.series[p.c], 0.9); ctx.lineWidth = 1.5; ctx.stroke()
      }
      const far = near[near.length - 1]
      if (far) {
        const rr = Math.hypot(sx(far.x) - sx(q.x), sy(far.y) - sy(q.y))
        ctx.setLineDash([4, 4]); ctx.strokeStyle = t.text; ctx.lineWidth = 1
        ctx.beginPath(); ctx.arc(sx(q.x), sy(q.y), rr, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([])
      }
      ctx.beginPath(); ctx.moveTo(sx(q.x) - 7, sy(q.y)); ctx.lineTo(sx(q.x) + 7, sy(q.y)); ctx.moveTo(sx(q.x), sy(q.y) - 7); ctx.lineTo(sx(q.x), sy(q.y) + 7)
      ctx.strokeStyle = t.text; ctx.lineWidth = 2.5; ctx.stroke()
    }
    frame(ctx, t)
  }

  const names = [t_('blue', 'azul'), t_('orange', 'naranja'), t_('green', 'verde')]
  return (
    <Figure caption={t_(
      'Filled dots are the training points, rings are held out for validation. The background shows the class the model predicts at each spot, stronger where the vote is clearer. Click anywhere to place the cross and see its k nearest neighbors.',
      'Los puntos rellenos son de entrenamiento y los anillos están apartados para validación. El fondo muestra la clase que predice el modelo en cada lugar, más intensa donde el voto es más claro. Haz clic en cualquier lugar para poner la cruz y ver sus k vecinos más cercanos.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={shape === 'moons' ? 'on' : ''} onClick={() => setShape('moons')}>{t_('Two moons', 'Dos lunas')}</button>
          <button className={shape === 'blobs' ? 'on' : ''} onClick={() => setShape('blobs')}>{t_('Three groups', 'Tres grupos')}</button>
        </div>
        <Slider label="k" value={k} min={1} max={51} step={2} onChange={setK} />
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[predict, q, held, lang]}
        label={t_('Decision regions of k-nearest neighbors', 'Regiones de decisión de k vecinos más cercanos')}
        onPointer={(px, py, kind) => { if (kind !== 'up') setQ({ x: sx.inv(px), y: sy.inv(py) }) }} />
      <Readout items={[
        [t_('Training accuracy', 'Exactitud en entrenamiento'), pct(accT)],
        [t_('Validation accuracy', 'Exactitud en validación'), pct(accV)],
        [t_('Votes at the cross', 'Votos en la cruz'), votes.map((v, i) => `${v} ${names[i]}`).join(', ')],
      ]} />
    </Figure>
  )
}
