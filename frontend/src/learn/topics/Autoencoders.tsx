import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider, dot } from '../figure'
import { AE, waveData, useSteps } from '../gen'
import { tr, useLearnLang } from '../lang'
import { PLANE, frame, sx, sy } from '../plane'

export function Autoencoders() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Loss = () => (
  <math display="block">
    <mi>z</mi><mo>=</mo><mtext>encoder</mtext><mo>(</mo><mi>x</mi><mo>)</mo><mspace width="1.5em" />
    <mover><mi>x</mi><mo>^</mo></mover><mo>=</mo><mtext>decoder</mtext><mo>(</mo><mi>z</mi><mo>)</mo><mspace width="1.5em" />
    <mtext>loss</mtext><mo>=</mo><msup><mrow><mo>‖</mo><mi>x</mi><mo>−</mo><mover><mi>x</mi><mo>^</mo></mover><mo>‖</mo></mrow><mn>2</mn></msup>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        An autoencoder learns to copy its input through a narrow middle. It can't pass everything through, so it has to
        find the few numbers that describe the data best. Those numbers are the code, and the space they live in is
        called the latent space.
      </p>

      <h2>Squeeze, then rebuild</h2>
      <p>
        The network has two halves. The encoder turns an input <i>x</i> into a short code <i>z</i>, and the decoder turns
        the code back into a copy <i>x̂</i>. Training only asks for a good copy:
      </p>
      <Loss />
      <p>
        No labels are needed, because the input is its own answer. What makes it useful is the narrow middle: an image
        of 784 pixels forced through 2 numbers has to keep what matters about it and drop the rest.
      </p>

      <AeFigure />

      <p>
        The points lie along a wave, so one number, how far along the wave, is enough to describe each of them. A linear
        autoencoder can only place its copies on a straight line, the same line PCA would find, and its error stays
        near 0.032. With one hidden layer of 16 units the decoder can bend, the line follows the wave, and the error falls
        to about 0.0016. That is about what is left of the noise across the wave, which no code of one number can keep.
        Give the middle two numbers and there is nothing to squeeze: it learns to copy each point exactly, error near 0,
        and learns nothing about the shape.
      </p>

      <h2>What it's used for</h2>
      <p>
        <b>Compression</b>: the code is a short summary of the input. <b>Removing noise</b>: since the copy comes from
        the code, it lands on the shape of the data, as the copies in the figure land on the wave. <b>Spotting the
        unusual</b>: an input unlike the training data comes back as a poor copy, so a large error flags it.
        <b> Features</b>: another model can learn from the codes instead of the raw inputs.
      </p>
      <p>
        The decoder on its own turns any code into an output. Move the slider under the figure and the marker travels
        along the wave. That is the start of a generative model, but it leaves a question: which codes give something
        that looks like the data? A plain autoencoder doesn't say. The next topic fixes that.
      </p>

      <h2>In the lab</h2>
      <p>
        In Playground, <a href="#/play/latent">Latent space</a> trains an autoencoder on an image dataset. Choose Plain
        autoencoder and set the latent dimensions. With 2, the map in “Where each image lands” is the code itself, and
        moving the mouse over it shows what each point decodes to. The Progress tab shows the originals next to their
        reconstructions.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un autoencoder aprende a copiar su entrada a través de un centro angosto. No puede pasar todo, así que tiene que
        encontrar los pocos números que mejor describen los datos. Esos números son el código, y el espacio donde viven
        se llama espacio latente.
      </p>

      <h2>Apretar y reconstruir</h2>
      <p>
        La red tiene dos mitades. El encoder convierte una entrada <i>x</i> en un código corto <i>z</i>, y el decoder
        convierte el código otra vez en una copia <i>x̂</i>. El entrenamiento solo pide una buena copia:
      </p>
      <Loss />
      <p>
        No hacen falta etiquetas, porque la entrada es su propia respuesta. Lo que lo hace útil es el centro angosto: una
        imagen de 784 pixeles que tiene que pasar por 2 números debe quedarse con lo importante y tirar el resto.
      </p>

      <AeFigure />

      <p>
        Los puntos están a lo largo de una onda, así que un número, qué tan adelante en la onda, basta para describir
        cada uno. Un autoencoder lineal solo puede poner sus copias sobre una línea recta, la misma que encontraría PCA,
        y su error se queda cerca de 0.032. Con una capa oculta de 16 unidades el decoder puede doblarse, la línea sigue
        la onda y el error baja a cerca de 0.0016. Eso es más o menos lo que queda del ruido de lado a lado de la onda,
        que ningún código de un número puede guardar. Con dos números en el centro no hay nada que apretar: aprende a
        copiar cada punto exacto, con error cerca de 0, y no aprende nada sobre la forma.
      </p>

      <h2>Para qué sirve</h2>
      <p>
        <b>Comprimir</b>: el código es un resumen corto de la entrada. <b>Quitar ruido</b>: como la copia sale del
        código, cae sobre la forma de los datos, igual que las copias de la figura caen sobre la onda. <b>Detectar lo
        raro</b>: una entrada distinta a los datos de entrenamiento regresa como una mala copia, así que un error grande
        la delata. <b>Características</b>: otro modelo puede aprender de los códigos en lugar de las entradas crudas.
      </p>
      <p>
        El decoder solo convierte cualquier código en una salida. Mueve el control bajo la figura y el marcador recorre
        la onda. Ese es el inicio de un modelo generativo, pero deja una pregunta: ¿qué códigos dan algo que se parezca
        a los datos? Un autoencoder simple no lo dice. El siguiente tema resuelve eso.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En Playground, <a href="#/play/latent">Latent space</a> entrena un autoencoder con un dataset de imágenes. Elige
        Plain autoencoder y ajusta las dimensiones latentes. Con 2, el mapa de “Where each image lands” es el código
        mismo, y al mover el puntero sobre él se ve en qué se convierte cada punto. La pestaña Progress muestra las
        imágenes originales junto a sus reconstrucciones.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const PTS = waveData(200, 3)

function AeFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [code, setCode] = useState(1)
  const [hidden, setHidden] = useState(16)
  const [pos, setPos] = useState(0.5)
  const T = useSteps(() => new AE(code, hidden, 2), (m) => m.train(PTS, 0.01), [code, hidden], 20, 1500)
  const m = T.model

  const recon = PTS.map((p) => m.decode(m.encode(p)))
  const codes = code === 1 ? PTS.map((p) => m.encode(p)[0]) : []
  const lo = Math.min(...codes), hi = Math.max(...codes)
  const curve = useMemo(() => (code === 1 ? Array.from({ length: 121 }, (_, i) => m.decode([lo + ((hi - lo) * i) / 120])) : []),
    [m, T.step, code, lo, hi]) // eslint-disable-line react-hooks/exhaustive-deps
  const marker = code === 1 ? m.decode([lo + (hi - lo) * pos]) : null
  const err = PTS.reduce((s, p, i) => s + (p[0] - recon[i][0]) ** 2 + (p[1] - recon[i][1]) ** 2, 0) / PTS.length

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    frame(ctx, t)
    ctx.strokeStyle = rgb(t.series[1], 0.35); ctx.lineWidth = 1
    PTS.forEach((p, i) => { ctx.beginPath(); ctx.moveTo(sx(p[0]), sy(p[1])); ctx.lineTo(sx(recon[i][0]), sy(recon[i][1])); ctx.stroke() })
    for (const p of PTS) dot(ctx, sx(p[0]), sy(p[1]), 3.5, rgb(t.series[0], 0.55))
    for (const r of recon) dot(ctx, sx(r[0]), sy(r[1]), 2.5, rgb(t.series[1]))
    if (curve.length) {
      ctx.strokeStyle = t.text; ctx.lineWidth = 1.5; ctx.beginPath()
      curve.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y)))); ctx.stroke()
    }
    if (marker) dot(ctx, sx(marker[0]), sy(marker[1]), 8, rgb(t.series[1]), t.panel)
  }

  return (
    <Figure wide caption={t_(
      'Blue: 200 points along a wave. Orange: the copy of each one after it passes through the middle of the network, joined to its original by a faint line. With one number in the middle, the solid line is everything the decoder can produce, and the large marker is the output for the code on the slider.',
      'Azul: 200 puntos a lo largo de una onda. Naranja: la copia de cada uno después de pasar por el centro de la red, unida a su original con una línea tenue. Con un número en el centro, la línea continua es todo lo que el decoder puede producir, y el marcador grande es la salida para el código del control.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Numbers in the middle', 'Números en el centro')}>
          {[1, 2].map((k) => <button key={k} className={code === k ? 'on' : ''} onClick={() => setCode(k)}>{k === 1 ? t_('1 number in the middle', '1 número en el centro') : t_('2 numbers', '2 números')}</button>)}
        </div>
        <div className="seg" role="group" aria-label={t_('Network', 'Red')}>
          <button className={hidden === 0 ? 'on' : ''} onClick={() => setHidden(0)}>{t_('Linear', 'Lineal')}</button>
          <button className={hidden === 16 ? 'on' : ''} onClick={() => setHidden(16)}>{t_('Hidden layer of 16', 'Capa oculta de 16')}</button>
        </div>
        <button className="primary" onClick={() => T.setRunning((r) => !r)}>{T.running ? t_('Pause', 'Pausa') : t_('Train', 'Entrenar')}</button>
        <button onClick={() => { T.setRunning(false); T.reset() }}>{t_('Start over', 'Empezar de nuevo')}</button>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[T.step, code, hidden, pos]} label={t_('Points and their copies', 'Puntos y sus copias')} />
      {code === 1 && (
        <div className="lfig-controls">
          <Slider label={t_('Code fed to the decoder', 'Código que recibe el decoder')} value={pos} min={0} max={1} step={0.01} onChange={setPos}
            show={(v) => (Number.isFinite(lo) ? (lo + (hi - lo) * v).toFixed(2) : '')} />
        </div>
      )}
      <Readout items={[
        [t_('Training steps', 'Pasos de entrenamiento'), `${T.step} / ${T.max}`],
        [t_('Reconstruction error', 'Error de reconstrucción'), err.toFixed(4)],
      ]} />
    </Figure>
  )
}
