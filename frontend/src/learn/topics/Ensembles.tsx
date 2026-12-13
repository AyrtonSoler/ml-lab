import { useMemo, useState } from 'react'
import { type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, accuracy, drawPoints, drawRegions, frame, grow, makeData, pct, walk, type Node, type P, type Shape } from '../plane'

export function Ensembles() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        One deep decision tree overfits. A few hundred of them, built in the right way and combined, are among the most
        accurate models there are for tables of data. There are two main ways to combine them.
      </p>

      <h2>Random forests: many trees, averaged</h2>
      <p>
        If you average the answers of many models whose mistakes are independent, the mistakes cancel out and the
        common signal stays. Trees trained on the same data would all make the same mistakes, so a random forest makes
        each tree different on purpose:
      </p>
      <ul>
        <li>Each tree trains on a <em>bootstrap sample</em>: as many rows as the original, drawn at random with
          replacement. Some rows appear twice, and about a third are left out.</li>
        <li>At each split, the tree may only choose among a random subset of the features. This keeps one strong
          feature from making every tree start with the same question.</li>
      </ul>
      <p>
        Each tree is grown deep and overfits in its own way. Their average is far steadier than any one of them. More
        trees never make a forest overfit more; the gains just level off, usually somewhere between 100 and 500 trees.
      </p>

      <EnsembleFigure />

      <h2>Boosting: small trees, one after another</h2>
      <p>
        Gradient boosting builds trees in sequence. It starts from a plain guess, looks at how wrong the current model
        is on each training row, and fits a small tree to those errors. That tree's answer, scaled down by a learning
        rate such as 0.1, is added to the model. The next tree fits what is still wrong, and so on, for hundreds of
        rounds.
      </p>
      <p>
        Each tree is weak, often only 2 to 6 levels deep, but together they can model complex boundaries. Unlike a
        forest, boosting does overfit if it runs too many rounds, since each round fits the training data more
        closely. The usual guard is early stopping on a validation set, and a smaller learning rate with more rounds
        tends to generalize better.
      </p>
      <p>
        In the figure, switch to boosting and move the slider from 1 tree upward: the boundary starts as a few straight
        cuts and bends, round by round, toward the shape of the data.
      </p>

      <h2>Which to use</h2>
      <p>
        Random forests are hard to get wrong: the defaults usually work, and they need little tuning. Boosting, in its
        fast implementations XGBoost and LightGBM, usually scores a little higher on tabular data once the learning
        rate, depth and number of rounds are tuned, and it is the model to beat on most table problems. Both lose
        the readability of a single tree, though both can still report which features they rely on most.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/classic">Classic ML</a> has random forest, gradient boosting from scikit-learn, XGBoost and
        LightGBM. Forests add trees in batches and boosting shows each round as it trains, so the Progress tab shows how
        the validation score changes as trees are added. The tab named The model shows the first few
        trees, one at a time.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un árbol de decisión profundo sobreajusta. Unos cuantos cientos, construidos de la forma correcta y combinados,
        están entre los modelos más precisos que existen para tablas de datos. Hay dos formas principales de
        combinarlos.
      </p>

      <h2>Random forest: muchos árboles, promediados</h2>
      <p>
        Si promedias las respuestas de muchos modelos con errores independientes, los errores se cancelan y la señal
        común se queda. Árboles entrenados con los mismos datos cometerían todos los mismos errores, así que un random
        forest hace a propósito que cada árbol sea distinto:
      </p>
      <ul>
        <li>Cada árbol entrena con una <em>muestra bootstrap</em>: tantas filas como el original, sacadas al azar con
          reemplazo. Algunas filas aparecen dos veces, y cerca de un tercio se quedan fuera.</li>
        <li>En cada división, el árbol solo puede elegir entre un subconjunto al azar de las variables. Así una variable
          muy fuerte no hace que todos los árboles empiecen con la misma pregunta.</li>
      </ul>
      <p>
        Cada árbol crece profundo y sobreajusta a su manera. Su promedio es mucho más estable que cualquiera de ellos.
        Agregar árboles nunca hace que un bosque sobreajuste más; las mejoras solo se van aplanando, normalmente entre
        100 y 500 árboles.
      </p>

      <EnsembleFigure />

      <h2>Boosting: árboles chicos, uno tras otro</h2>
      <p>
        El gradient boosting construye árboles en secuencia. Empieza con una suposición simple, mira qué tan mal está el
        modelo actual en cada fila de entrenamiento, y ajusta un árbol chico a esos errores. La respuesta de ese árbol,
        reducida por una tasa de aprendizaje como 0.1, se suma al modelo. El siguiente árbol ajusta lo que sigue mal, y
        así por cientos de rondas.
      </p>
      <p>
        Cada árbol es débil, muchas veces de solo 2 a 6 niveles, pero juntos pueden modelar fronteras complejas. A
        diferencia de un bosque, el boosting sí sobreajusta si corre demasiadas rondas, porque cada ronda se ajusta más
        a los datos de entrenamiento. La protección usual es la parada temprana con un conjunto de validación, y una tasa
        de aprendizaje más chica con más rondas suele generalizar mejor.
      </p>
      <p>
        En la figura, cambia a boosting y mueve el control desde 1 árbol hacia arriba: la frontera empieza como unos
        cuantos cortes rectos y se va doblando, ronda tras ronda, hacia la forma de los datos.
      </p>

      <h2>Cuál usar</h2>
      <p>
        Los random forest son difíciles de echar a perder: los valores por defecto suelen funcionar y necesitan poco
        ajuste. El boosting, en sus implementaciones rápidas XGBoost y LightGBM, suele calificar un poco más alto con
        datos tabulares una vez que ajustas la tasa de aprendizaje, la profundidad y el número de rondas, y es el modelo
        a vencer en la mayoría de los problemas con tablas. Los dos pierden lo legible de un solo árbol, aunque ambos
        pueden decir en qué variables se apoyan más.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/classic">Classic ML</a> tiene random forest, gradient boosting de scikit-learn, XGBoost y
        LightGBM. Los bosques agregan árboles por tandas y el boosting muestra cada ronda mientras entrena, así que la
        pestaña Progress enseña cómo cambia la calificación de validación al sumar árboles. La pestaña The model muestra los
        primeros árboles, uno a la vez.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

type Kind = 'tree' | 'forest' | 'boost'
const MAX = 100
const sig = (z: number) => 1 / (1 + Math.exp(-z))

function buildForest(train: P[]) {
  const r = mulberry32(17)
  return Array.from({ length: MAX }, () => {
    const idx = train.map(() => Math.floor(r() * train.length))
    return grow(train, 2, 14, { rand: r }, idx)
  })
}

/** Gradient boosting for two classes on the log-odds, with depth-2 regression trees and Newton steps in the leaves. */
function buildBoost(train: P[]) {
  const lr = 0.3
  const y = train.map((p) => p.c)
  const prior = y.reduce((a, b) => a + b, 0) / y.length
  const F = train.map(() => Math.log(prior / (1 - prior)))
  const trees: { node: Node; val: Map<Node, number> }[] = []
  for (let m = 0; m < MAX; m++) {
    const res = train.map((_, i) => y[i] - sig(F[i]))
    const node = grow(train, 0, 2, { val: res, minLeaf: 3 })
    const num = new Map<Node, number>(), den = new Map<Node, number>()
    train.forEach((p, i) => {
      const leaf = walk(node, p.x, p.y), q = sig(F[i])
      num.set(leaf, (num.get(leaf) ?? 0) + res[i]); den.set(leaf, (den.get(leaf) ?? 0) + q * (1 - q))
    })
    const val = new Map<Node, number>()
    for (const [leaf, n] of num) val.set(leaf, lr * n / Math.max(1e-6, den.get(leaf)!))
    train.forEach((p, i) => { F[i] += val.get(walk(node, p.x, p.y)) ?? 0 })
    trees.push({ node, val })
  }
  return { f0: Math.log(prior / (1 - prior)), trees }
}

function EnsembleFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('moons')
  const [kind, setKind] = useState<Kind>('forest')
  const [n, setN] = useState(1)
  const { train, held } = useMemo(() => ({ train: makeData(shape, 160, 12, 2), held: makeData(shape, 120, 120, 2) }), [shape])
  const forest = useMemo(() => buildForest(train), [train])
  const boost = useMemo(() => buildBoost(train), [train])
  const single = useMemo(() => grow(train, 2, 14), [train])

  const predict = useMemo(() => {
    if (kind === 'tree') return (x: number, y: number) => walk(single, x, y).p
    if (kind === 'forest') {
      const use = forest.slice(0, n)
      return (x: number, y: number) => {
        let a = 0
        for (const t of use) a += walk(t, x, y).p[1]
        a /= use.length
        return [1 - a, a]
      }
    }
    const use = boost.trees.slice(0, n)
    return (x: number, y: number) => {
      let f = boost.f0
      for (const t of use) f += t.val.get(walk(t.node, x, y)) ?? 0
      const p = sig(f)
      return [1 - p, p]
    }
  }, [kind, n, forest, boost, single])
  const accT = useMemo(() => accuracy(predict, train), [predict, train])
  const accV = useMemo(() => accuracy(predict, held), [predict, held])

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, predict, 5)
    drawPoints(ctx, t, held, true, 3.5)
    drawPoints(ctx, t, train)
    frame(ctx, t)
  }

  return (
    <Figure caption={t_(
      'The same noisy points for all three models. Filled dots train the model, rings are held out. For the forest, the background is the share of trees voting for each class; for boosting, the probability after adding the trees so far.',
      'Los mismos puntos con ruido para los tres modelos. Los puntos rellenos entrenan el modelo y los anillos están apartados. En el bosque, el fondo es la proporción de árboles que vota por cada clase; en el boosting, la probabilidad después de sumar los árboles hasta ahora.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Model', 'Modelo')}>
          <button className={kind === 'tree' ? 'on' : ''} onClick={() => setKind('tree')}>{t_('One deep tree', 'Un árbol profundo')}</button>
          <button className={kind === 'forest' ? 'on' : ''} onClick={() => setKind('forest')}>{t_('Random forest', 'Random forest')}</button>
          <button className={kind === 'boost' ? 'on' : ''} onClick={() => setKind('boost')}>{t_('Gradient boosting', 'Gradient boosting')}</button>
        </div>
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={shape === 'moons' ? 'on' : ''} onClick={() => setShape('moons')}>{t_('Two moons', 'Dos lunas')}</button>
          <button className={shape === 'circles' ? 'on' : ''} onClick={() => setShape('circles')}>{t_('Two rings', 'Dos anillos')}</button>
        </div>
      </div>
      {kind !== 'tree' && (
        <div className="lfig-controls">
          <Slider label={t_('Trees', 'Árboles')} value={n} min={1} max={MAX} step={1} onChange={setN} />
        </div>
      )}
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[predict, held, lang]} label={t_('Decision regions of a tree ensemble', 'Regiones de decisión de un conjunto de árboles')} />
      <Readout items={[
        [t_('Training accuracy', 'Exactitud en entrenamiento'), pct(accT)],
        [t_('Validation accuracy', 'Exactitud en validación'), pct(accV)],
        [t_('Trees', 'Árboles'), kind === 'tree' ? '1' : String(n)],
      ]} />
    </Figure>
  )
}
