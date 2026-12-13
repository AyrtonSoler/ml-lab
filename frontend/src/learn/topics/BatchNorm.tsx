import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { deepStats, type ActName } from '../nn'

export function BatchNorm() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Eq = () => (
  <math display="block">
    <mover><mi>x</mi><mo>^</mo></mover><mo>=</mo>
    <mfrac><mrow><mi>x</mi><mo>−</mo><msub><mi>μ</mi><mi>B</mi></msub></mrow><msqrt><msubsup><mi>σ</mi><mi>B</mi><mn>2</mn></msubsup><mo>+</mo><mi>ε</mi></msqrt></mfrac>
    <mspace width="2em" />
    <mi>y</mi><mo>=</mo><mi>γ</mi><mover><mi>x</mi><mo>^</mo></mover><mo>+</mo><mi>β</mi>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Batch normalization rescales the values inside a network, layer by layer, so that each unit's output keeps a
        steady range while the weights below it keep changing. It made deep networks much easier to train.
      </p>

      <h2>What it computes</h2>
      <p>
        For every unit, take its values over the current batch of examples, subtract their mean <i>μ</i><sub>B</sub> and
        divide by their standard deviation <i>σ</i><sub>B</sub>. The result has mean 0 and spread 1. Then multiply by a
        learned scale <i>γ</i> and add a learned shift <i>β</i>, so the network can still choose a different range if
        that works better:
      </p>
      <Eq />
      <p>
        The small <i>ε</i> avoids dividing by zero. The layer usually sits right after a dense or convolutional layer and
        before its activation.
      </p>

      <BnFigure />

      <h2>Why it helps</h2>
      <p>
        Without normalization, the spread of the values drifts from layer to layer, as in the figure: it fades toward
        zero or grows, depending on the weights. And it keeps drifting during training, since every update to the lower
        layers changes what the upper layers receive. With normalization each layer sees inputs in a predictable range
        regardless. In practice that allows larger learning rates, makes training less sensitive to the starting
        weights, and often reaches a good result in fewer epochs. The noise from computing statistics on a random batch
        also acts as a mild regularizer.
      </p>

      <h2>Training and prediction behave differently</h2>
      <p>
        At prediction time there may be a single example, and its prediction should not depend on what else is in the
        batch. So during training the layer also keeps a running average of the means and standard deviations it has
        seen, and at prediction time it uses those fixed values. Forgetting to switch the network from training mode to
        evaluation mode is a classic bug: predictions then change with the batch.
      </p>
      <p>
        With very small batches, a few examples give poor estimates of the mean and spread, and batch normalization
        works worse. <em>Layer normalization</em> avoids the problem by normalizing across the units of one example
        instead of across the batch. Transformers and recurrent networks use it.
      </p>

      <h2>In the lab</h2>
      <p>
        BatchNorm is one of the layer types in <a href="#/experiment/nets">Neural networks</a>; insert it after a dense or
        convolution layer. Train the same network with and without it, at a learning rate that is a little too high
        for the plain version, and compare the loss curves.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La normalización por lotes (batch normalization) reescala los valores dentro de una red, capa por capa, para que
        la salida de cada unidad mantenga un rango estable mientras los pesos de abajo siguen cambiando. Hizo mucho más
        fácil entrenar redes profundas.
      </p>

      <h2>Lo que calcula</h2>
      <p>
        Para cada unidad, toma sus valores en el lote actual de ejemplos, resta su media <i>μ</i><sub>B</sub> y divide
        entre su desviación estándar <i>σ</i><sub>B</sub>. El resultado tiene media 0 y dispersión 1. Luego multiplica
        por una escala aprendida <i>γ</i> y suma un desplazamiento aprendido <i>β</i>, para que la red todavía pueda
        elegir otro rango si le funciona mejor:
      </p>
      <Eq />
      <p>
        La <i>ε</i> chica evita dividir entre cero. La capa normalmente va justo después de una capa densa o convolucional
        y antes de su activación.
      </p>

      <BnFigure />

      <h2>Por qué ayuda</h2>
      <p>
        Sin normalización, la dispersión de los valores se desvía de capa en capa, como en la figura: se apaga hacia cero
        o crece, según los pesos. Y se sigue desviando durante el entrenamiento, porque cada actualización de las capas de
        abajo cambia lo que reciben las de arriba. Con normalización cada capa ve entradas en un rango predecible pase lo
        que pase. En la práctica eso permite tasas de aprendizaje más grandes, hace al entrenamiento menos sensible a los
        pesos iniciales, y muchas veces llega a un buen resultado en menos épocas. El ruido de calcular estadísticas con
        un lote al azar también funciona como una regularización ligera.
      </p>

      <h2>Entrenar y predecir se comportan distinto</h2>
      <p>
        Al predecir puede haber un solo ejemplo, y su predicción no debería depender de qué más hay en el lote. Por eso,
        durante el entrenamiento la capa también lleva un promedio de las medias y desviaciones que ha visto, y al
        predecir usa esos valores fijos. Olvidar pasar la red del modo de entrenamiento al de evaluación es un error
        clásico: las predicciones cambian según el lote.
      </p>
      <p>
        Con lotes muy chicos, unos pocos ejemplos dan malas estimaciones de la media y la dispersión, y la normalización
        por lotes funciona peor. La <em>normalización por capa</em> (layer normalization) evita el problema normalizando
        entre las unidades de un mismo ejemplo en vez de entre el lote. Los transformers y las redes recurrentes la usan.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        BatchNorm es uno de los tipos de capa en <a href="#/experiment/nets">Neural networks</a>; insértala después de
        una capa densa o de convolución. Entrena la misma red con y sin ella, con una tasa de aprendizaje un poco alta
        para la versión simple, y compara las curvas de pérdida.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: the outputs of six layers, with and without */

const SHOW = [1, 2, 4, 6, 9, 12]
const W = 660, H = 190, PADX = 8, GAP = 10

function BnFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [bn, setBn] = useState(false)
  const [act, setAct] = useState<ActName>('tanh')
  const [scale, setScale] = useState(0.7)
  const stats = useMemo(() => deepStats(12, 48, act, scale, bn), [act, scale, bn])

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const pw = (W - 2 * PADX - GAP * (SHOW.length - 1)) / SHOW.length
    const top = 26, bottom = H - 34
    ctx.font = '13px system-ui, sans-serif'; ctx.textAlign = 'center'
    SHOW.forEach((layer, k) => {
      const s = stats[layer - 1], x0 = PADX + k * (pw + GAP)
      ctx.fillStyle = t.text; ctx.fillText(t_(`Layer ${layer}`, `Capa ${layer}`), x0 + pw / 2, 15)
      ctx.strokeStyle = t.grid; ctx.lineWidth = 1
      ctx.beginPath(); ctx.moveTo(x0, bottom + 0.5); ctx.lineTo(x0 + pw, bottom + 0.5); ctx.stroke()
      ctx.beginPath(); ctx.moveTo(x0 + pw / 2 + 0.5, top); ctx.lineTo(x0 + pw / 2 + 0.5, bottom); ctx.stroke()
      const max = Math.max(...s.zHist, 1e-9), bw = pw / s.zHist.length
      s.zHist.forEach((v, i) => {
        const h = (v / max) * (bottom - top)
        ctx.fillStyle = rgb(t.series[bn ? 2 : 0]); ctx.fillRect(x0 + i * bw + 0.5, bottom - h, Math.max(1, bw - 1), h)
      })
      ctx.fillStyle = t.muted; ctx.font = '12px system-ui, sans-serif'
      ctx.textAlign = 'left'; ctx.fillText('−3', x0, bottom + 14)
      ctx.textAlign = 'right'; ctx.fillText('3', x0 + pw, bottom + 14)
      ctx.textAlign = 'center'; ctx.fillText('0', x0 + pw / 2, bottom + 14)
      ctx.fillStyle = t.text; ctx.font = '13px system-ui, sans-serif'
      ctx.fillText(t_(`spread ${s.zStd.toFixed(2)}`, `dispersión ${s.zStd.toFixed(2)}`), x0 + pw / 2, bottom + 30)
    })
  }

  return (
    <Figure wide caption={t_(
      'A 12-layer network with random weights. Each small chart is a histogram, for a batch of 200 random inputs, of the values one layer passes to its activation, from −3 to 3 and scaled to its own height. Without normalization they shrink or spread from layer to layer; with it, every layer has mean 0 and spread 1.',
      'Una red de 12 capas con pesos al azar. Cada gráfica chica es un histograma, para un lote de 200 entradas al azar, de los valores que una capa le pasa a su activación, de −3 a 3 y escalado a su propia altura. Sin normalización se encogen o se extienden de capa en capa; con ella, todas las capas tienen media 0 y dispersión 1.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Batch normalization', 'Normalización por lotes')}>
          <button className={!bn ? 'on' : ''} onClick={() => setBn(false)}>{t_('Without batch norm', 'Sin batch norm')}</button>
          <button className={bn ? 'on' : ''} onClick={() => setBn(true)}>{t_('With batch norm', 'Con batch norm')}</button>
        </div>
        <div className="seg" role="group" aria-label={t_('Activation', 'Activación')}>
          <button className={act === 'tanh' ? 'on' : ''} onClick={() => setAct('tanh')}>tanh</button>
          <button className={act === 'relu' ? 'on' : ''} onClick={() => setAct('relu')}>ReLU</button>
        </div>
      </div>
      <div className="lfig-controls">
        <Slider label={t_('Starting weight scale', 'Escala de los pesos iniciales')} value={scale} min={0.4} max={2.5} step={0.05} onChange={setScale} show={(v) => v.toFixed(2)} />
      </div>
      <Plot w={W} h={H} draw={draw} deps={[stats, bn, lang]} label={t_('Histograms of six layers\' values', 'Histogramas de los valores de seis capas')} />
      <Readout items={[
        [t_('Spread at layer 1', 'Dispersión en la capa 1'), stats[0].zStd.toFixed(2)],
        [t_('Spread at layer 12', 'Dispersión en la capa 12'), stats[11].zStd.toFixed(2)],
      ]} />
    </Figure>
  )
}
