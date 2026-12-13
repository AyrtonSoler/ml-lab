import { useMemo, useState, type ReactNode } from 'react'
import { type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, accuracy, drawPoints, drawRegions, frame, grow, leaves, makeData, nClasses, pct, walk, type Node, type Shape } from '../plane'

export function DecisionTrees() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Gini = () => (
  <math display="block">
    <mtext>Gini</mtext><mo>=</mo><mn>1</mn><mo>−</mo><munder><mo>∑</mo><mi>k</mi></munder><msubsup><mi>p</mi><mi>k</mi><mn>2</mn></msubsup>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        A decision tree classifies by asking a series of yes-or-no questions about the features, such as “is petal
        length below 2.5 cm?”, each one chosen to separate the classes as cleanly as possible.
      </p>

      <h2>Growing a tree</h2>
      <p>
        Training starts with all the rows in one group. It tries every feature and every threshold and keeps the
        question that leaves the two resulting groups as pure as possible, meaning each is dominated by one class. Then
        it does the same inside each group, and so on. When a group is pure, or a limit is reached, it becomes a
        <em> leaf</em>, and its prediction is the most common class of the training rows that ended there.
      </p>
      <p>
        Purity is usually measured with Gini impurity, where <i>p<sub>k</sub></i> is the share of class <i>k</i> in a
        group:
      </p>
      <Gini />
      <p>
        A group of a single class scores 0. A 50/50 mix of two classes scores 0.5. Each split is chosen to lower the
        total impurity, weighted by group size, as much as it can. The search is greedy: it picks the best question
        right now, without looking ahead to see whether a worse question would enable better ones later.
      </p>

      <TreeFigure />

      <h2>Depth is the main dial</h2>
      <p>
        At depth 1 the tree asks one question and cuts the plane in two. Each extra level can cut every region again.
        With enough depth the tree carves a box around every training point and reaches 100% training accuracy, while
        validation accuracy stops improving or falls: the extra boxes only follow the noise. Limiting depth, or requiring a minimum number of rows in
        each leaf, is how trees are kept from overfitting.
      </p>
      <p>
        Every question involves a single feature, so every boundary is horizontal or vertical. A diagonal boundary
        becomes a staircase, which needs many questions to approximate. That is visible in the figure on the two
        moons.
      </p>

      <h2>Strengths and weaknesses</h2>
      <ul>
        <li><b>Readable.</b> A shallow tree can be printed and followed by hand, and you can see exactly why it made a
          prediction.</li>
        <li><b>Little preparation.</b> Only the order of the values matters, so scaling makes no difference, and a
          threshold handles skewed features just as well as symmetric ones.</li>
        <li><b>Unstable.</b> Change a few training rows and the first question can change, and with it the whole tree.
          A deep tree has high variance. Averaging many trees fixes most of that, which is the subject of the next
          topic.</li>
      </ul>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/classic">Classic ML</a>, the decision tree grows one level at a time up to the max
        depth, so the Progress tab shows training and validation scores at each depth. The tab named The model draws the tree
        itself, with the question, the number of rows and the class shares at every node.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un árbol de decisión clasifica haciendo una serie de preguntas de sí o no sobre las variables, como “¿el largo
        del pétalo es menor a 2.5 cm?”, cada una elegida para separar las clases lo más limpio posible.
      </p>

      <h2>Cómo crece un árbol</h2>
      <p>
        El entrenamiento empieza con todas las filas en un solo grupo. Prueba cada variable y cada umbral, y se queda con
        la pregunta que deja los dos grupos resultantes lo más puros posible, es decir, cada uno dominado por una clase.
        Luego hace lo mismo dentro de cada grupo, y así sigue. Cuando un grupo es puro, o se llega a un límite, se
        vuelve una <em>hoja</em>, y su predicción es la clase más común entre las filas de entrenamiento que terminaron
        ahí.
      </p>
      <p>
        La pureza suele medirse con la impureza de Gini, donde <i>p<sub>k</sub></i> es la proporción de la clase
        <i> k</i> en un grupo:
      </p>
      <Gini />
      <p>
        Un grupo de una sola clase da 0. Una mezcla 50/50 de dos clases da 0.5. Cada división se elige para bajar lo más
        posible la impureza total, pesada por el tamaño de cada grupo. La búsqueda es codiciosa (greedy): elige la mejor
        pregunta en ese momento, sin mirar si una pregunta peor permitiría mejores preguntas después.
      </p>

      <TreeFigure />

      <h2>La profundidad es el control principal</h2>
      <p>
        Con profundidad 1 el árbol hace una pregunta y corta el plano en dos. Cada nivel extra puede volver a cortar cada
        región. Con suficiente profundidad el árbol encierra en una caja cada punto de entrenamiento y llega a 100% de
        exactitud en entrenamiento, mientras la de validación deja de mejorar o baja: las cajas de más solo siguen al
        ruido. Limitar la profundidad, o
        pedir un mínimo de filas en cada hoja, es como se evita que los árboles sobreajusten.
      </p>
      <p>
        Cada pregunta usa una sola variable, así que cada frontera es horizontal o vertical. Una frontera diagonal se
        vuelve una escalera, que necesita muchas preguntas para aproximarse. Se ve en la figura con las dos lunas.
      </p>

      <h2>Fortalezas y debilidades</h2>
      <ul>
        <li><b>Se puede leer.</b> Un árbol poco profundo se puede imprimir y seguir a mano, y se ve exactamente por qué
          hizo una predicción.</li>
        <li><b>Poca preparación.</b> Solo importa el orden de los valores, así que escalar no cambia nada, y un umbral
          funciona igual de bien con variables sesgadas que con simétricas.</li>
        <li><b>Inestable.</b> Cambia unas cuantas filas de entrenamiento y la primera pregunta puede cambiar, y con ella
          todo el árbol. Un árbol profundo tiene mucha varianza. Promediar muchos árboles arregla casi todo eso, y es el
          tema siguiente.</li>
      </ul>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/classic">Classic ML</a>, el árbol de decisión crece un nivel a la vez hasta la
        profundidad máxima, así que la pestaña Progress muestra las calificaciones de entrenamiento y validación en cada
        profundidad. La pestaña The model dibuja el árbol, con la pregunta, el número de filas y la proporción de cada clase
        en cada nodo.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

function Rules({ node, depth, names, fx, yes }: { node: Node; depth: number; names: string[]; fx: [string, string]; yes: [string, string] }): ReactNode {
  if (node.leaf || depth === 0) {
    const p = node.leaf ? node.p : null
    if (!p) return <span className="muted">…</span>
    let k = 0
    p.forEach((v, i) => { if (v > p[k]) k = i })
    return <span><b>{names[k]}</b> <span className="muted">({node.n}, {Math.round(p[k] * 100)}%)</span></span>
  }
  return (
    <span>
      {fx[node.f]} &lt; {node.at.toFixed(2)}?
      <ul>
        <li><span className="muted">{yes[0]} → </span><Rules node={node.l} depth={depth - 1} names={names} fx={fx} yes={yes} /></li>
        <li><span className="muted">{yes[1]} → </span><Rules node={node.r} depth={depth - 1} names={names} fx={fx} yes={yes} /></li>
      </ul>
    </span>
  )
}

function TreeFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('moons')
  const [depth, setDepth] = useState(2)
  const { train, held } = useMemo(() => ({ train: makeData(shape, 150, 8, 1.6), held: makeData(shape, 100, 88, 1.6) }), [shape])
  const nc = nClasses(train)
  const tree = useMemo(() => grow(train, nc, depth), [train, nc, depth])
  const predict = useMemo(() => (x: number, y: number) => walk(tree, x, y).p, [tree])
  const accT = useMemo(() => accuracy(predict, train), [predict, train])
  const accV = useMemo(() => accuracy(predict, held), [predict, held])

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, predict, 4)
    drawPoints(ctx, t, held, true, 3.5)
    drawPoints(ctx, t, train)
    frame(ctx, t)
  }

  const names = [t_('blue', 'azul'), t_('orange', 'naranja'), t_('green', 'verde')]
  return (
    <Figure caption={t_(
      'The background is the class each leaf predicts, lighter where its leaf is mixed. Filled dots train the tree; rings are held out. Below, the first questions of the tree: x₁ is the horizontal position and x₂ the vertical one, and each leaf shows its class, its number of training rows and the share of that class.',
      'El fondo es la clase que predice cada hoja, más tenue donde la hoja está mezclada. Los puntos rellenos entrenan el árbol; los anillos están apartados. Abajo, las primeras preguntas del árbol: x₁ es la posición horizontal y x₂ la vertical, y cada hoja muestra su clase, su número de filas de entrenamiento y la proporción de esa clase.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={shape === 'moons' ? 'on' : ''} onClick={() => setShape('moons')}>{t_('Two moons', 'Dos lunas')}</button>
          <button className={shape === 'xor' ? 'on' : ''} onClick={() => setShape('xor')}>{t_('Four squares', 'Cuatro cuadrantes')}</button>
          <button className={shape === 'blobs' ? 'on' : ''} onClick={() => setShape('blobs')}>{t_('Three groups', 'Tres grupos')}</button>
        </div>
        <Slider label={t_('Max depth', 'Profundidad máxima')} value={depth} min={1} max={12} step={1} onChange={setDepth} />
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[predict, held, lang]} label={t_('Decision regions of a decision tree', 'Regiones de decisión de un árbol')} />
      <Readout items={[
        [t_('Training accuracy', 'Exactitud en entrenamiento'), pct(accT)],
        [t_('Validation accuracy', 'Exactitud en validación'), pct(accV)],
        [t_('Leaves', 'Hojas'), String(leaves(tree))],
      ]} />
      <div className="tree-rules"><Rules node={tree} depth={3} names={names} fx={['x₁', 'x₂']} yes={[t_('yes', 'sí'), t_('no', 'no')]} /></div>
    </Figure>
  )
}
