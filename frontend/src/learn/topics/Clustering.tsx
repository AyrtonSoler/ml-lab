import { useEffect, useMemo, useRef, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, dot, mulberry32, reducedMotion } from '../figure'
import { tr, useLearnLang } from '../lang'
import { PLANE, drawRegions, frame, makeData, sx, sy, type P, type Shape } from '../plane'

export function Clustering() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        Clustering looks for groups in data that has no labels. Nobody says what the groups are, or how many there should
        be. The algorithm only knows which rows are close to each other.
      </p>
      <p>
        Typical uses are finding customer segments, grouping similar documents, or spotting rows that fit no group at all.
        Since there is no right answer to check against, the result is a suggestion that a person has to look at and
        judge.
      </p>

      <h2>k-means</h2>
      <p>
        k-means asks for the number of clusters, <i>k</i>, and places <i>k</i> centers. Then it repeats two steps:
      </p>
      <ol>
        <li><b>Assign.</b> Every point joins the cluster of its nearest center.</li>
        <li><b>Move.</b> Every center moves to the average position of its points.</li>
      </ol>
      <p>
        Each step lowers the total squared distance from points to their centers, called the <em>inertia</em>, so the
        process always settles, usually within a few rounds. Step through it in the figure.
      </p>

      <KMeansFigure />

      <p>
        Where it settles can depend on where the centers started. Set <i>k</i> = 4 on the three groups and press
        <b> New start</b> a few times: each run splits a different group in two, and the final inertia changes from run
        to run. On real data some starts also end in clearly worse places. The usual fix is to start several times and
        keep the run with the lowest inertia, and to spread the first centers out (the k-means++ method).
      </p>
      <p>
        k-means also assumes clusters are round blobs of similar size, because every point simply goes to the nearest
        center. On the two moons it cuts each moon in half instead of following them. And you have to choose
        <i> k</i>. A common guide is to plot inertia against <i>k</i> and look for the point where adding clusters
        stops helping much, or to use the silhouette score, which compares how close each point is to its own cluster
        against the next nearest one.
      </p>

      <h2>DBSCAN</h2>
      <p>
        DBSCAN defines clusters as dense regions. It uses two settings: a radius, <i>eps</i>, and a count,
        <i> min_samples</i>. A point with at least <i>min_samples</i> points within <i>eps</i> of it is a <em>core
        point</em>. Core points that are within <i>eps</i> of each other belong to the same cluster, and points near a
        cluster but not dense themselves join it at its edge. Everything else is <em>noise</em>.
      </p>

      <DbscanFigure />

      <p>
        Because clusters grow by chaining nearby points, they can take any shape, and DBSCAN finds the number of clusters
        by itself. It also says which points belong nowhere, which k-means cannot do. Its weak spot is clusters of
        different density: a radius that suits a tight cluster breaks a loose one into pieces and noise. The two rings
        in the figure show it. The outer ring is sparser, and only a narrow range of eps, around 0.18 to 0.20, keeps
        both rings whole without merging them. As with any method based on distance, scale the features first, or <i>eps</i> will mean different things along different features.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/classic">Classic ML</a>, k-means shows each iteration as it runs, with the centers
        marked as crosses. The Results tab reports the inertia and the silhouette score for k-means, and the number of
        noise points for DBSCAN. If the dataset does have labels, it also measures how well the clusters match them.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        El clustering busca grupos en datos que no tienen etiquetas. Nadie dice cuáles son los grupos, ni cuántos debería
        haber. El algoritmo solo sabe qué filas están cerca unas de otras.
      </p>
      <p>
        Los usos típicos son encontrar segmentos de clientes, agrupar documentos parecidos o detectar filas que no
        encajan en ningún grupo. Como no hay una respuesta correcta contra la cual comparar, el resultado es una
        propuesta que una persona tiene que revisar y juzgar.
      </p>

      <h2>k-means</h2>
      <p>
        k-means pide el número de grupos, <i>k</i>, y coloca <i>k</i> centros. Luego repite dos pasos:
      </p>
      <ol>
        <li><b>Asignar.</b> Cada punto se une al grupo de su centro más cercano.</li>
        <li><b>Mover.</b> Cada centro se mueve a la posición promedio de sus puntos.</li>
      </ol>
      <p>
        Cada paso baja la distancia al cuadrado total de los puntos a sus centros, llamada <em>inercia</em>, así que el
        proceso siempre se estabiliza, normalmente en unas pocas rondas. Recórrelo paso a paso en la figura.
      </p>

      <KMeansFigure />

      <p>
        Dónde se estabiliza puede depender de dónde empezaron los centros. Pon <i>k</i> = 4 con los tres grupos y
        presiona <b>Otro inicio</b> varias veces: cada corrida parte en dos un grupo distinto, y la inercia final cambia
        de una corrida a otra. Con datos reales, algunos inicios también terminan en lugares claramente peores. La
        solución usual es empezar varias veces y quedarse con la corrida de menor inercia, y separar bien los primeros
        centros (el método k-means++).
      </p>
      <p>
        k-means también supone que los grupos son manchas redondas de tamaño parecido, porque cada punto simplemente va
        al centro más cercano. Con las dos lunas corta cada luna por la mitad en vez de seguirlas. Y hay que elegir
        <i> k</i>. Una guía común es graficar la inercia contra <i>k</i> y buscar el punto donde agregar grupos deja de
        ayudar mucho, o usar el coeficiente de silueta, que compara qué tan cerca está cada punto de su propio grupo
        contra el siguiente más cercano.
      </p>

      <h2>DBSCAN</h2>
      <p>
        DBSCAN define los grupos como regiones densas. Usa dos ajustes: un radio, <i>eps</i>, y un conteo,
        <i> min_samples</i>. Un punto con al menos <i>min_samples</i> puntos a menos de <i>eps</i> es un <em>punto
        núcleo</em>. Los puntos núcleo que están a menos de <i>eps</i> entre sí pertenecen al mismo grupo, y los puntos
        cerca de un grupo pero sin densidad propia se unen a él en su orilla. Todo lo demás es <em>ruido</em>.
      </p>

      <DbscanFigure />

      <p>
        Como los grupos crecen encadenando puntos cercanos, pueden tener cualquier forma, y DBSCAN encuentra solo el
        número de grupos. También dice qué puntos no pertenecen a ninguno, cosa que k-means no puede hacer. Su punto
        débil son los grupos con densidades distintas: un radio que le queda a un grupo apretado parte a uno disperso
        en pedazos y ruido. Los dos anillos de la figura lo muestran. El anillo de afuera es más disperso, y solo un
        rango angosto de eps, alrededor de 0.18 a 0.20, mantiene completos los dos anillos sin juntarlos. Como en todo método basado en distancias, escala las variables antes, o <i>eps</i>{' '}
        significará cosas distintas en cada variable.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/classic">Classic ML</a>, k-means muestra cada iteración mientras corre, con los centros
        marcados con cruces. La pestaña Results reporta la inercia y el coeficiente de silueta para k-means, y el número
        de puntos de ruido para DBSCAN. Si el conjunto sí tiene etiquetas, también mide qué tanto coinciden los grupos con
        ellas.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ k-means, one step at a time */

type C2 = { x: number; y: number }

function KMeansFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('blobs')
  const [k, setK] = useState(3)
  const [seed, setSeed] = useState(1)
  const pts = useMemo(() => makeData(shape, 180, 21, shape === 'blobs' ? 1.1 : 1), [shape])
  const init = useMemo(() => {
    const r = mulberry32(seed * 7919 + k)
    return Array.from({ length: k }, () => ({ x: (r() * 2 - 1) * 1.3, y: (r() * 2 - 1) * 0.85 }))
  }, [seed, k])
  const [st, setSt] = useState<{ centers: C2[]; assign: number[] | null; next: 'assign' | 'move'; round: number; done: boolean }>(
    { centers: init, assign: null, next: 'assign', round: 0, done: false })
  const [playing, setPlaying] = useState(false)
  useEffect(() => { setSt({ centers: init, assign: null, next: 'assign', round: 0, done: false }); setPlaying(false) }, [init, pts])

  const nearest = (cs: C2[], p: { x: number; y: number }) => {
    let b = 0, d = Infinity
    cs.forEach((c, i) => { const e = (c.x - p.x) ** 2 + (c.y - p.y) ** 2; if (e < d) { d = e; b = i } })
    return b
  }
  const step = () => setSt((s) => {
    if (s.done) return s
    if (s.next === 'assign') {
      const a = pts.map((p) => nearest(s.centers, p))
      const same = s.assign && a.every((v, i) => v === s.assign![i])
      return { ...s, assign: a, next: 'move', round: s.round + 1, done: !!same }
    }
    const centers = s.centers.map((c, i) => {
      const mine = pts.filter((_, j) => s.assign![j] === i)
      return mine.length ? { x: mine.reduce((a, p) => a + p.x, 0) / mine.length, y: mine.reduce((a, p) => a + p.y, 0) / mine.length } : c
    })
    return { ...s, centers, next: 'assign' }
  })
  const stepRef = useRef(step)
  stepRef.current = step
  useEffect(() => {
    if (!playing) return
    const id = setInterval(() => stepRef.current(), reducedMotion() ? 120 : 550)
    return () => clearInterval(id)
  }, [playing])
  useEffect(() => { if (st.done) setPlaying(false) }, [st.done])

  const inertia = st.assign ? pts.reduce((s, p, i) => s + (p.x - st.centers[st.assign![i]].x) ** 2 + (p.y - st.centers[st.assign![i]].y) ** 2, 0) : null

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, (x, y) => { const i = nearest(st.centers, { x, y }); return st.centers.map((_, j) => (j === i ? 1 : 0)) }, 4)
    pts.forEach((p, i) => {
      if (st.assign) dot(ctx, sx(p.x), sy(p.y), 4, rgb(t.series[st.assign[i] % 8]), t.panel)
      else dot(ctx, sx(p.x), sy(p.y), 4, t.muted, t.panel)
    })
    st.centers.forEach((c, i) => {
      const X = sx(c.x), Y = sy(c.y)
      ctx.beginPath(); ctx.arc(X, Y, 11, 0, Math.PI * 2); ctx.fillStyle = rgb(t.series[i % 8]); ctx.fill()
      ctx.strokeStyle = t.panel; ctx.lineWidth = 2.5; ctx.stroke()
      ctx.beginPath(); ctx.moveTo(X - 5, Y - 5); ctx.lineTo(X + 5, Y + 5); ctx.moveTo(X + 5, Y - 5); ctx.lineTo(X - 5, Y + 5)
      ctx.strokeStyle = t.panel; ctx.lineWidth = 2.5; ctx.stroke()
    })
    frame(ctx, t)
  }

  const nextLabel = st.next === 'assign' ? t_('Assign points', 'Asignar puntos') : t_('Move centers', 'Mover centros')
  return (
    <Figure caption={t_(
      'The large dots with an × are the centers, and the background shows which center is nearest. Points take the color of the center they were last assigned to; gray points have not been assigned yet.',
      'Los puntos grandes con una × son los centros, y el fondo muestra qué centro queda más cerca. Los puntos toman el color del centro al que se asignaron por última vez; los grises todavía no se asignan.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={shape === 'blobs' ? 'on' : ''} onClick={() => setShape('blobs')}>{t_('Three groups', 'Tres grupos')}</button>
          <button className={shape === 'moons' ? 'on' : ''} onClick={() => setShape('moons')}>{t_('Two moons', 'Dos lunas')}</button>
        </div>
        <Slider label="k" value={k} min={2} max={6} step={1} onChange={setK} />
      </div>
      <div className="lfig-controls">
        <button className="primary" onClick={step} disabled={st.done || playing}>{nextLabel}</button>
        <button onClick={() => setPlaying((p) => !p)} disabled={st.done}>{playing ? t_('Pause', 'Pausa') : t_('Run to the end', 'Correr hasta el final')}</button>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('New start', 'Otro inicio')}</button>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[st, pts, lang]} label={t_('k-means clustering, step by step', 'Clustering k-means, paso a paso')} />
      <Readout items={[
        [t_('Round', 'Ronda'), String(st.round)],
        [t_('Inertia', 'Inercia'), inertia === null ? '–' : inertia.toFixed(2)],
        [t_('State', 'Estado'), st.done ? t_('Settled: no point changed cluster', 'Estable: ningún punto cambió de grupo') : t_('Running', 'En curso')],
      ]} />
    </Figure>
  )
}

/* ------------------------------------------------------------ DBSCAN */

function dbscan(pts: P[], eps: number, minPts: number) {
  const n = pts.length, e2 = eps * eps
  const nb = pts.map((p) => pts.map((q, j) => ((p.x - q.x) ** 2 + (p.y - q.y) ** 2 <= e2 ? j : -1)).filter((j) => j >= 0))
  const core = nb.map((l) => l.length >= minPts)
  const label = Array(n).fill(-1)
  let c = 0
  for (let i = 0; i < n; i++) {
    if (!core[i] || label[i] !== -1) continue
    const queue = [i]
    label[i] = c
    while (queue.length) {
      const j = queue.pop()!
      if (!core[j]) continue
      for (const m of nb[j]) if (label[m] === -1) { label[m] = c; queue.push(m) }
    }
    c++
  }
  return { label, core, clusters: c }
}

function DbscanFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shape, setShape] = useState<Shape>('moons')
  const [eps, setEps] = useState(0.1)
  const [minPts, setMinPts] = useState(5)
  const [cur, setCur] = useState<{ x: number; y: number } | null>(null)
  const pts = useMemo(() => {
    const base = makeData(shape, 320, 41, 0.4)
    const r = mulberry32(99)
    for (let i = 0; i < 14; i++) base.push({ x: (r() * 2 - 1) * 1.45, y: (r() * 2 - 1) * 0.95, c: 0 })
    return base
  }, [shape])
  const res = useMemo(() => dbscan(pts, eps, minPts), [pts, eps, minPts])
  const noise = res.label.filter((l) => l === -1).length

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const { x0, x1, y0, y1 } = PLANE.box
    ctx.fillStyle = t.canvas; ctx.fillRect(x0, y0, x1 - x0, y1 - y0)
    const R = (sx(1) - sx(0)) * eps
    if (cur) {
      ctx.beginPath(); ctx.arc(sx(cur.x), sy(cur.y), R, 0, Math.PI * 2)
      ctx.fillStyle = rgb(t.series[7] ?? t.series[0], 0.12); ctx.fill()
      ctx.strokeStyle = t.text; ctx.lineWidth = 1; ctx.setLineDash([4, 4]); ctx.stroke(); ctx.setLineDash([])
    }
    pts.forEach((p, i) => {
      const l = res.label[i]
      if (l === -1) {
        ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 3.5, 0, Math.PI * 2); ctx.strokeStyle = t.muted; ctx.lineWidth = 1.5; ctx.stroke()
      } else dot(ctx, sx(p.x), sy(p.y), res.core[i] ? 4.5 : 3, rgb(t.series[l % 8]), t.panel)
    })
    frame(ctx, t)
  }
  const inCircle = cur ? pts.filter((p) => (p.x - cur.x) ** 2 + (p.y - cur.y) ** 2 <= eps * eps).length : null

  return (
    <Figure caption={t_(
      'Colored dots belong to a cluster: large ones are core points, small ones sit on a cluster\'s edge. Gray rings are noise. Move the pointer over the plot to see a circle of radius eps and how many points fall inside it.',
      'Los puntos de color pertenecen a un grupo: los grandes son puntos núcleo y los chicos están en la orilla de un grupo. Los anillos grises son ruido. Pasa el puntero sobre la gráfica para ver un círculo de radio eps y cuántos puntos caen dentro.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Data', 'Datos')}>
          <button className={shape === 'moons' ? 'on' : ''} onClick={() => setShape('moons')}>{t_('Two moons', 'Dos lunas')}</button>
          <button className={shape === 'circles' ? 'on' : ''} onClick={() => setShape('circles')}>{t_('Two rings', 'Dos anillos')}</button>
          <button className={shape === 'blobs' ? 'on' : ''} onClick={() => setShape('blobs')}>{t_('Three groups', 'Tres grupos')}</button>
        </div>
      </div>
      <div className="lfig-controls">
        <Slider label="eps" value={eps} min={0.03} max={0.4} step={0.01} onChange={setEps} show={(v) => v.toFixed(2)} />
        <Slider label="min_samples" value={minPts} min={2} max={15} step={1} onChange={setMinPts} />
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[res, cur, lang]} label={t_('DBSCAN clustering', 'Clustering con DBSCAN')}
        onPointer={(px, py) => setCur({ x: sx.inv(px), y: sy.inv(py) })} onLeave={() => setCur(null)} />
      <Readout items={[
        [t_('Clusters found', 'Grupos encontrados'), String(res.clusters)],
        [t_('Noise points', 'Puntos de ruido'), String(noise)],
        [t_('Points in the circle', 'Puntos en el círculo'), inCircle === null ? '–' : String(inCircle)],
      ]} />
    </Figure>
  )
}
