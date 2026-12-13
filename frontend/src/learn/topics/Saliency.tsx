import { useEffect, useMemo, useRef, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'
import { face, faceSet, SIDE, type Face } from '../faces'
import { Net } from '../nn'

export function Saliency() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A trained network gives an answer, not a reason. Saliency maps ask which parts of the input the answer depended
        on. They are also one of the best ways to catch a model that is right for the wrong reason.
      </p>

      <h2>Two ways to ask</h2>
      <p>
        <b>Occlusion</b> is the direct way. Cover a small patch of the image, run the network again and see how much the
        probability of its answer drops. Repeat at every position and paint the drops on a map. It takes one run of the
        network per position, but the result is easy to trust: it measures exactly what it claims to.
      </p>
      <p>
        <b>Gradients</b> are the fast way. Backpropagation can go one step further than the weights, down to the input
        pixels, and give the gradient of the class score with respect to each pixel: how much the score would move if
        that pixel changed a little. One backward pass gives the whole map. Raw gradient maps are noisy, so a common fix
        called SmoothGrad averages them over many slightly noisy copies of the image.
      </p>
      <p>
        <b>Grad-CAM</b> works on the last convolutional layer instead of the pixels. It weighs each feature map by how
        much the class score depends on it, adds them up and keeps the positive part. The last maps are small, so the
        result is coarse, but it points at regions of the image rather than at scattered pixels.
      </p>

      <SalFigure />

      <p>
        The figure trains a small network in your browser on 300 tiny faces, half happy and half sad. Only the mouth
        differs between the two classes. Trained on clean faces, the network answers from the mouth: hover over the
        face to cover a patch, and covering the mouth changes the answer far more than covering the eyes. The occlusion
        map lights up the mouth too.
      </p>

      <h2>Right for the wrong reason</h2>
      <p>
        Now switch the training set to the one where happy faces carry a mark: a small bright square near the top-right
        corner, on 95% of the happy faces and none of the sad ones. The mark is easier to spot than the shape of a
        noisy mouth, so the network learns the mark. Its training accuracy is still high, but the maps point at the
        corner, a sad face with the mark is called happy, and on new faces without marks it makes more mistakes.
      </p>
      <p>
        This happens with real data. In a well-known experiment, a classifier of wolves and huskies learned to look for
        snow in the background. Models that read chest X-rays have been found to use markers that identify the
        hospital, since some hospitals see sicker patients. A saliency map is often how such a shortcut is found.
      </p>
      <p>
        The maps have limits. They show where the network looked, not what it saw there or why it mattered. Different
        methods can disagree, and some produce plausible-looking maps even for a network with random weights, so
        treat them as evidence to check, not as an explanation.
      </p>

      <h2>In the lab</h2>
      <p>
        The <a href="#/play/draw">Draw</a> page in the Playground uses an image classifier you trained in Neural
        networks. Draw a digit, or hold one up to the camera, and it shows the answer, a map of Sensitive pixels
        (gradients smoothed with SmoothGrad), Evidence from Grad-CAM, and What each layer sees: the filters that react
        most to your drawing in each layer.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una red entrenada da una respuesta, no una razón. Los mapas de saliencia preguntan de qué partes de la entrada
        dependió la respuesta. También son de las mejores formas de descubrir un modelo que acierta por la razón
        equivocada.
      </p>

      <h2>Dos formas de preguntar</h2>
      <p>
        La <b>oclusión</b> es la forma directa. Tapa un pedazo chico de la imagen, corre la red otra vez y mira cuánto
        baja la probabilidad de su respuesta. Repite en cada posición y pinta las caídas en un mapa. Necesita correr la
        red una vez por posición, pero el resultado es fácil de creer: mide exactamente lo que dice medir.
      </p>
      <p>
        Los <b>gradientes</b> son la forma rápida. La retropropagación puede llegar un paso más allá de los pesos, hasta
        los pixeles de entrada, y dar el gradiente de la calificación de la clase respecto a cada pixel: cuánto se
        movería la calificación si ese pixel cambiara un poco. Una sola pasada hacia atrás da el mapa completo. Los mapas
        de gradientes crudos tienen mucho ruido, así que un arreglo común llamado SmoothGrad los promedia sobre muchas
        copias de la imagen con un poco de ruido.
      </p>
      <p>
        <b>Grad-CAM</b> trabaja sobre la última capa convolucional en vez de los pixeles. Pondera cada mapa de
        características según cuánto depende de él la calificación de la clase, los suma y se queda con la parte
        positiva. Los últimos mapas son chicos, así que el resultado es burdo, pero señala regiones de la imagen en vez
        de pixeles sueltos.
      </p>

      <SalFigure />

      <p>
        La figura entrena una red chica en tu navegador con 300 caras diminutas, la mitad felices y la mitad tristes.
        Entre las dos clases solo cambia la boca. Entrenada con caras limpias, la red responde a partir de la boca: pasa
        el puntero sobre la cara para tapar un pedazo, y tapar la boca cambia la respuesta mucho más que tapar los ojos.
        El mapa de oclusión también ilumina la boca.
      </p>

      <h2>Acertar por la razón equivocada</h2>
      <p>
        Ahora cambia el conjunto de entrenamiento al de las caras felices con marca: un cuadrito brillante cerca de la
        esquina superior derecha, en el 95% de las caras felices y en ninguna triste. La marca es más fácil de notar que
        la forma de una boca con ruido, así que la red aprende la marca. Su exactitud en entrenamiento sigue alta, pero
        los mapas señalan la esquina, una cara triste con la marca sale como feliz, y con caras nuevas sin marca se equivoca
        más.
      </p>
      <p>
        Esto pasa con datos reales. En un experimento conocido, un clasificador de lobos y huskies aprendió a buscar
        nieve en el fondo. Se ha encontrado que modelos que leen radiografías de tórax usan marcas que identifican al
        hospital, porque algunos hospitales atienden pacientes más graves. Muchas veces un mapa de saliencia es como se
        descubre un atajo así.
      </p>
      <p>
        Los mapas tienen límites. Muestran dónde miró la red, no qué vio ahí ni por qué importó. Métodos distintos pueden
        no coincidir, y algunos producen mapas de aspecto razonable incluso para una red con pesos al azar, así que
        tómalos como evidencia que hay que revisar, no como una explicación.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        La página <a href="#/play/draw">Draw</a> del Playground usa un clasificador de imágenes que entrenaste en Neural
        networks. Dibuja un dígito, o muéstralo a la cámara, y verás la respuesta, un mapa de Sensitive pixels
        (gradientes suavizados con SmoothGrad), la evidencia de Grad-CAM, y What each layer sees: los filtros que más
        reaccionan a tu dibujo en cada capa.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const STEPS = 150, PATCH = 6, S = 300, M = 6, CELL = (S - 2 * M) / SIDE

function softmax(net: Net, x: number[]) { return net.predict(x) }

/** For every pixel, the average drop in the probability of class c when a PATCH × PATCH square covering it is erased. */
function occlusion(net: Net, x: number[], c: number) {
  const base = softmax(net, x)[c], sum = new Float64Array(SIDE * SIDE), cnt = new Float64Array(SIDE * SIDE)
  for (let r = 0; r <= SIDE - PATCH; r++) for (let q = 0; q <= SIDE - PATCH; q++) {
    const y = x.slice()
    for (let i = r; i < r + PATCH; i++) for (let j = q; j < q + PATCH; j++) y[i * SIDE + j] = 0
    const drop = Math.max(0, base - softmax(net, y)[c])
    for (let i = r; i < r + PATCH; i++) for (let j = q; j < q + PATCH; j++) { sum[i * SIDE + j] += drop; cnt[i * SIDE + j]++ }
  }
  return Array.from(sum, (v, i) => v / cnt[i])
}

function gradientMap(net: Net, x: number[], c: number) {
  const g1 = net.inputGrad(x, c), g0 = net.inputGrad(x, 1 - c)
  return Array.from(g1, (v, i) => Math.abs(v - g0[i]))
}

function accuracyOn(net: Net, faces: Face[]) {
  let ok = 0
  for (const f of faces) { const p = net.predict(f.x); if ((p[1] > p[0] ? 1 : 0) === f.c) ok++ }
  return ok / faces.length
}

function SalFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [shortcut, setShortcut] = useState(false)
  const [happy, setHappy] = useState(true)
  const [mark, setMark] = useState(false)
  const [seed, setSeed] = useState(1)
  const [view, setView] = useState<'occlusion' | 'gradient'>('occlusion')
  const [patch, setPatch] = useState<[number, number] | null>(null)
  const [done, setDone] = useState(0)
  const net = useRef<Net | null>(null)

  const train = useMemo(() => faceSet(300, 5, shortcut), [shortcut])
  const fresh = useMemo(() => { const r = mulberry32(99); return Array.from({ length: 200 }, (_, i) => face(r, i % 2 === 0, false)) }, [])
  useEffect(() => {
    net.current = new Net([SIDE * SIDE, 24, 2], 'relu', 2)
    setDone(0)
    const id = setInterval(() => {
      for (let k = 0; k < 10; k++) net.current!.stepData(train, { lr: 0.005, optimizer: 'adam' })
      setDone((d) => { const n = d + 10; if (n >= STEPS) clearInterval(id); return n })
    }, 20)
    return () => clearInterval(id)
  }, [train])

  const test = useMemo(() => face(mulberry32(1000 + seed), happy, mark), [seed, happy, mark])
  const ready = done >= STEPS && net.current
  const x = useMemo(() => {
    if (!patch) return test.x
    const y = test.x.slice()
    for (let i = patch[0]; i < patch[0] + PATCH; i++) for (let j = patch[1]; j < patch[1] + PATCH; j++) y[i * SIDE + j] = 0
    return y
  }, [test, patch])
  const p = ready ? net.current!.predict(test.x) : null
  const pc = ready ? net.current!.predict(x) : null
  const said = p ? (p[1] > p[0] ? 1 : 0) : 1
  const heat = useMemo(() => {
    if (!ready) return null
    const h = view === 'occlusion' ? occlusion(net.current!, test.x, said) : gradientMap(net.current!, test.x, said)
    const m = Math.max(...h, 1e-9)
    return h.map((v) => v / m)
  }, [ready, view, test, said, done]) // eslint-disable-line react-hooks/exhaustive-deps
  const acc = useMemo(() => (ready ? accuracyOn(net.current!, fresh) : null), [ready, fresh, done]) // eslint-disable-line react-hooks/exhaustive-deps
  const accTrain = useMemo(() => (ready ? accuracyOn(net.current!, train) : null), [ready, train, done]) // eslint-disable-line react-hooks/exhaustive-deps

  const pixels = (ctx: CanvasRenderingContext2D, t: Theme, img: number[]) => {
    ctx.fillStyle = t.canvas; ctx.fillRect(M, M, S - 2 * M, S - 2 * M)
    ctx.fillStyle = t.text
    img.forEach((v, i) => { ctx.globalAlpha = v; ctx.fillRect(M + (i % SIDE) * CELL, M + Math.floor(i / SIDE) * CELL, CELL + 0.5, CELL + 0.5) })
    ctx.globalAlpha = 1
    ctx.strokeStyle = t.border; ctx.lineWidth = 1; ctx.strokeRect(M - 0.5, M - 0.5, S - 2 * M + 1, S - 2 * M + 1)
  }
  const drawFace = (ctx: CanvasRenderingContext2D, t: Theme) => {
    pixels(ctx, t, x)
    if (patch) { ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 2.5; ctx.strokeRect(M + patch[1] * CELL, M + patch[0] * CELL, PATCH * CELL, PATCH * CELL) }
  }
  const drawHeat = (ctx: CanvasRenderingContext2D, t: Theme) => {
    pixels(ctx, t, test.x.map((v) => v * 0.45))
    if (heat) heat.forEach((v, i) => {
      ctx.fillStyle = rgb(t.series[1], 0.85 * v)
      ctx.fillRect(M + (i % SIDE) * CELL, M + Math.floor(i / SIDE) * CELL, CELL + 0.5, CELL + 0.5)
    })
  }
  const onFace = (px: number, py: number) => {
    const c = Math.floor((px - M) / CELL - PATCH / 2 + 0.5), r = Math.floor((py - M) / CELL - PATCH / 2 + 0.5)
    setPatch([Math.max(0, Math.min(SIDE - PATCH, r)), Math.max(0, Math.min(SIDE - PATCH, c))])
  }

  const name = (c: number) => (c === 1 ? t_('happy', 'feliz') : t_('sad', 'triste'))
  const says = (q: number[] | null) => (q ? `${name(q[1] > q[0] ? 1 : 0)}, ${Math.round(Math.max(q[0], q[1]) * 100)}%` : '–')
  return (
    <Figure wide caption={t_(
      'Left: a 16 × 16 test face. Hover over it to erase a 6 × 6 patch and see the new answer. Right: the saliency map for the network\'s answer, orange where hiding or changing pixels matters most.',
      'Izquierda: una cara de prueba de 16 × 16. Pasa el puntero encima para borrar un pedazo de 6 × 6 y ver la nueva respuesta. Derecha: el mapa de saliencia para la respuesta de la red, naranja donde esconder o cambiar pixeles importa más.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Training set', 'Conjunto de entrenamiento')}>
          <button className={!shortcut ? 'on' : ''} onClick={() => setShortcut(false)}>{t_('Clean training faces', 'Caras de entrenamiento limpias')}</button>
          <button className={shortcut ? 'on' : ''} onClick={() => setShortcut(true)}>{t_('Happy faces carry a mark', 'Las caras felices traen marca')}</button>
        </div>
      </div>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Test face', 'Cara de prueba')}>
          <button className={happy ? 'on' : ''} onClick={() => setHappy(true)}>{t_('Happy', 'Feliz')}</button>
          <button className={!happy ? 'on' : ''} onClick={() => setHappy(false)}>{t_('Sad', 'Triste')}</button>
        </div>
        <label className="check"><input type="checkbox" checked={mark} onChange={(e) => setMark(e.target.checked)} />{t_('Add the mark', 'Agregar la marca')}</label>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('Another face', 'Otra cara')}</button>
        <div className="seg" role="group" aria-label={t_('Map', 'Mapa')}>
          <button className={view === 'occlusion' ? 'on' : ''} onClick={() => setView('occlusion')}>{t_('Occlusion', 'Oclusión')}</button>
          <button className={view === 'gradient' ? 'on' : ''} onClick={() => setView('gradient')}>{t_('Gradient', 'Gradiente')}</button>
        </div>
      </div>
      <div className="lfig-row">
        <Plot w={S} h={S} draw={drawFace} deps={[x, patch]} label={t_('Test face', 'Cara de prueba')}
          onPointer={(px, py) => onFace(px, py)} onLeave={() => setPatch(null)} />
        <Plot w={S} h={S} draw={drawHeat} deps={[heat, test]} label={t_('Saliency map', 'Mapa de saliencia')} />
      </div>
      <Readout items={[
        [t_('The network says', 'La red dice'), ready ? says(p) : t_(`training… ${done} / ${STEPS}`, `entrenando… ${done} / ${STEPS}`)],
        [t_('With the patch erased', 'Con el pedazo borrado'), patch && ready ? says(pc) : '–'],
        [t_('Accuracy on its training faces', 'Exactitud con sus caras de entrenamiento'), accTrain === null ? '–' : `${Math.round(accTrain * 100)}%`],
        [t_('On 200 new faces without marks', 'Con 200 caras nuevas sin marca'), acc === null ? '–' : `${Math.round(acc * 100)}%`],
      ]} />
    </Figure>
  )
}
