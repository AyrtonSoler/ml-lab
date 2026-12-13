import { useEffect, useMemo, useRef, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, dot, gauss, mulberry32, reducedMotion } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, frame, sx, sy } from '../plane'

export function Projections() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A table with 30 columns describes each row as a point in 30 dimensions, which nobody can look at. Projection
        methods draw those points in two dimensions while keeping as much of their structure as they can.
      </p>
      <p>
        They are used to see the data before modeling, to check whether the classes separate at all, and to compress
        many correlated features into a few. Each method keeps a different kind of structure, and that decides how its
        pictures should be read.
      </p>

      <h2>PCA: the directions of greatest spread</h2>
      <p>
        Principal component analysis looks for the direction along which the points are most spread out. That is the
        first principal component. The second is the direction of greatest remaining spread at a right angle to the
        first, and so on. Each component is a weighted mix of the original features, and the share of the total spread
        it holds is called its <em>explained variance</em>.
      </p>

      <PcaFigure />

      <p>
        Keeping the most spread and keeping the points as close as possible to their original positions are the same
        goal: the dashed lines in the figure are what the projection throws away, and the best direction makes them as
        short as possible overall. When the first two components hold most of the variance, a PCA plot is a faithful
        picture of the data. When they hold little, much of the structure lives in directions the plot cannot show.
      </p>
      <p>
        PCA is linear, fast, and gives the same answer every time. It can project new rows with the same weights, so it
        also works as a preprocessing step. Scale the features first, or the column with the largest units will take
        over the first component.
      </p>

      <h2>t-SNE and UMAP: keeping the neighbors</h2>
      <p>
        Data often lies on a curved surface that no flat projection can unroll: images of the digit 3 written in
        different ways, for instance. t-SNE and UMAP give up on preserving distances overall. They try instead to keep
        each point's nearest neighbors near it in the picture. They start from a random layout and move the points step
        by step until neighborhoods match.
      </p>
      <p>
        The result usually shows groups much more clearly than PCA, but it needs careful reading:
      </p>
      <ul>
        <li>Distances between groups mean little. Two clusters far apart in the map are not necessarily very different.</li>
        <li>Cluster sizes mean little too. These methods tend to spread dense groups out and pack sparse ones.</li>
        <li>Different runs and settings give different pictures. A pattern worth trusting shows up across several of them.</li>
      </ul>
      <p>
        The main setting is how many neighbors each point pays attention to: <em>perplexity</em> in t-SNE,
        <i> n_neighbors</i> in UMAP. Small values bring out fine local detail, and large values show more of the overall
        arrangement. UMAP is usually faster, keeps a bit more of the global layout, and can place new points on an
        existing map, which t-SNE cannot.
      </p>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/classic">Classic ML</a> has PCA, t-SNE and UMAP, each coloring the map by the true label
        when there is one. PCA reports the explained variance of every component. And whenever a dataset has more than
        two columns, the lab already uses its first two principal components to draw the data and the decision regions
        of the other models.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una tabla con 30 columnas describe cada fila como un punto en 30 dimensiones, y eso nadie lo puede ver. Los
        métodos de proyección dibujan esos puntos en dos dimensiones conservando lo más posible de su estructura.
      </p>
      <p>
        Se usan para ver los datos antes de modelar, para revisar si las clases se separan, y para comprimir muchas
        variables correlacionadas en unas pocas. Cada método conserva un tipo distinto de estructura, y eso decide cómo
        hay que leer sus dibujos.
      </p>

      <h2>PCA: las direcciones de mayor dispersión</h2>
      <p>
        El análisis de componentes principales busca la dirección en la que los puntos están más dispersos. Esa es la
        primera componente principal. La segunda es la dirección con más dispersión restante en ángulo recto con la
        primera, y así sucesivamente. Cada componente es una mezcla pesada de las variables originales, y la parte de la
        dispersión total que contiene se llama <em>varianza explicada</em>.
      </p>

      <PcaFigure />

      <p>
        Conservar la mayor dispersión y dejar los puntos lo más cerca posible de su posición original son la misma meta:
        las líneas punteadas de la figura son lo que la proyección descarta, y la mejor dirección las hace lo más cortas
        posible en conjunto. Cuando las dos primeras componentes contienen casi toda la varianza, una gráfica de PCA es
        un retrato fiel de los datos. Cuando contienen poca, mucha de la estructura vive en direcciones que la gráfica
        no puede mostrar.
      </p>
      <p>
        PCA es lineal, rápido y da siempre la misma respuesta. Puede proyectar filas nuevas con los mismos pesos, así que
        también sirve como paso de preprocesamiento. Escala las variables antes, o la columna con las unidades más
        grandes se quedará con la primera componente.
      </p>

      <h2>t-SNE y UMAP: conservar a los vecinos</h2>
      <p>
        Los datos muchas veces viven en una superficie curva que ninguna proyección plana puede desenrollar, por ejemplo
        imágenes del dígito 3 escrito de distintas formas. t-SNE y UMAP renuncian a conservar las distancias en general.
        Buscan en cambio que los vecinos más cercanos de cada punto queden cerca de él en el dibujo. Empiezan con una
        disposición al azar y mueven los puntos paso a paso hasta que los vecindarios coinciden.
      </p>
      <p>
        El resultado suele mostrar los grupos mucho más claro que PCA, pero hay que leerlo con cuidado:
      </p>
      <ul>
        <li>Las distancias entre grupos significan poco. Dos grupos lejanos en el mapa no son necesariamente muy distintos.</li>
        <li>Los tamaños de los grupos también significan poco. Estos métodos tienden a extender los grupos densos y a
          apretar los dispersos.</li>
        <li>Distintas corridas y ajustes dan dibujos distintos. Un patrón confiable aparece en varios de ellos.</li>
      </ul>
      <p>
        El ajuste principal es a cuántos vecinos atiende cada punto: <em>perplexity</em> en t-SNE y
        <i> n_neighbors</i> en UMAP. Valores chicos resaltan el detalle local, y valores grandes muestran más de la
        disposición general. UMAP suele ser más rápido, conserva un poco más de la disposición global y puede colocar
        puntos nuevos en un mapa ya hecho, cosa que t-SNE no puede.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/classic">Classic ML</a> tiene PCA, t-SNE y UMAP, y cada uno colorea el mapa con la etiqueta
        real cuando la hay. PCA reporta la varianza explicada de cada componente. Y siempre que un conjunto tiene más de
        dos columnas, el laboratorio ya usa sus dos primeras componentes principales para dibujar los datos y las
        regiones de decisión de los demás modelos.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: choose the projection line */

const PTS = (() => {
  const r = mulberry32(57), a = (28 * Math.PI) / 180, out: { x: number; y: number }[] = []
  for (let i = 0; i < 90; i++) {
    const u = gauss(r) * 0.5, v = gauss(r) * 0.16
    out.push({ x: u * Math.cos(a) - v * Math.sin(a), y: u * Math.sin(a) + v * Math.cos(a) })
  }
  const mx = out.reduce((s, p) => s + p.x, 0) / out.length, my = out.reduce((s, p) => s + p.y, 0) / out.length
  return out.map((p) => ({ x: p.x - mx, y: p.y - my }))
})()

function PcaFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [deg, setDeg] = useState(110)
  const anim = useRef<number | null>(null)

  const { total, best } = useMemo(() => {
    const n = PTS.length
    const sxx = PTS.reduce((s, p) => s + p.x * p.x, 0) / n, syy = PTS.reduce((s, p) => s + p.y * p.y, 0) / n
    const sxy = PTS.reduce((s, p) => s + p.x * p.y, 0) / n
    const th = 0.5 * Math.atan2(2 * sxy, sxx - syy)
    return { total: sxx + syy, best: ((th * 180) / Math.PI + 180) % 180 }
  }, [])
  const a = (deg * Math.PI) / 180, dx = Math.cos(a), dy = Math.sin(a)
  const kept = PTS.reduce((s, p) => s + (p.x * dx + p.y * dy) ** 2, 0) / PTS.length / total
  const atBest = Math.abs(deg - best) < 0.6

  useEffect(() => () => { if (anim.current) cancelAnimationFrame(anim.current) }, [])
  const findBest = () => {
    if (anim.current) cancelAnimationFrame(anim.current)
    const from = deg, to = best, t0 = performance.now(), dur = reducedMotion() ? 1 : 900
    const tick = (now: number) => {
      const u = Math.min(1, (now - t0) / dur), e = 1 - (1 - u) ** 3
      setDeg(from + (to - from) * e)
      if (u < 1) anim.current = requestAnimationFrame(tick)
    }
    anim.current = requestAnimationFrame(tick)
  }

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { x0, x1, y0, y1 } = PLANE.box
    ctx.fillStyle = t.canvas; ctx.fillRect(x0, y0, x1 - x0, y1 - y0)
    ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, x1 - x0, y1 - y0); ctx.clip()
    const L = 3
    if (atBest) {
      ctx.beginPath(); ctx.moveTo(sx(dy * L), sy(-dx * L)); ctx.lineTo(sx(-dy * L), sy(dx * L))
      ctx.strokeStyle = t.muted; ctx.lineWidth = 1.25; ctx.setLineDash([2, 4]); ctx.stroke(); ctx.setLineDash([])
    }
    ctx.beginPath(); ctx.moveTo(sx(-dx * L), sy(-dy * L)); ctx.lineTo(sx(dx * L), sy(dy * L))
    ctx.strokeStyle = t.text; ctx.lineWidth = 2; ctx.stroke()
    for (const p of PTS) {
      const s = p.x * dx + p.y * dy
      ctx.beginPath(); ctx.moveTo(sx(p.x), sy(p.y)); ctx.lineTo(sx(s * dx), sy(s * dy))
      ctx.strokeStyle = rgb(t.series[1], 0.75); ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([])
    }
    for (const p of PTS) dot(ctx, sx(p.x), sy(p.y), 4, rgb(t.series[0]), t.panel)
    for (const p of PTS) { const s = p.x * dx + p.y * dy; dot(ctx, sx(s * dx), sy(s * dy), 2.5, t.text) }
    ctx.restore()
    frame(ctx, t)
  }

  return (
    <Figure caption={t_(
      'Blue dots are the data. The solid line is a one-dimensional view of it: each point is dropped onto the line along a dashed segment, and the small marks on the line are what the view keeps. Turn the line and watch how much of the spread it keeps.',
      'Los puntos azules son los datos. La línea continua es una vista de una dimensión: cada punto cae sobre la línea por un segmento punteado, y las marcas chicas sobre la línea son lo que la vista conserva. Gira la línea y mira cuánta dispersión conserva.')}>
      <div className="lfig-controls">
        <Slider label={t_('Angle of the line', 'Ángulo de la línea')} value={Math.round(deg)} min={0} max={179} step={1}
          onChange={(v) => { if (anim.current) cancelAnimationFrame(anim.current); setDeg(v) }} show={(v) => `${v}°`} />
        <button className="primary" onClick={findBest}>{t_('Find the first component', 'Buscar la primera componente')}</button>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[deg, lang]} label={t_('Projecting points onto a line', 'Proyectar puntos sobre una línea')} />
      <Readout items={[
        [t_('Spread kept on the line', 'Dispersión conservada en la línea'), `${(kept * 100).toFixed(1)}%`],
        [t_('Spread lost (dashed lines)', 'Dispersión perdida (líneas punteadas)'), `${((1 - kept) * 100).toFixed(1)}%`],
        [t_('This line is', 'Esta línea es'), atBest ? t_('the first principal component', 'la primera componente principal') : t_('not the best yet', 'todavía no la mejor')],
      ]} />
    </Figure>
  )
}
