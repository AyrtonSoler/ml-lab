import { useState } from 'react'
import { Figure, LogSlider, Readout } from '../figure'
import { tr, useLearnLang } from '../lang'
import { OPT_STATES, trainMiB, type OptName } from '../practice'

export function GpuMemory() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A GPU only trains what fits in its memory. Knowing where that memory goes tells you what to change when a run
        doesn't fit.
      </p>

      <h2>Where it goes</h2>
      <p>
        <b>Weights</b> take 4 bytes each in 32-bit floats. <b>Gradients</b> take the same again, one per weight.
        <b> Optimizer state</b> depends on the optimizer: none for plain SGD, one number per weight for momentum, two for
        Adam. <b>Activations</b>, the values each layer computes, have to be kept from the forward pass until the backward
        pass uses them, and they grow with the batch size. On top of that comes a fixed cost for the GPU's own libraries,
        a few hundred megabytes.
      </p>
      <p>
        So training with Adam costs 16 bytes per weight before any activations. GPT-2 small, with 124 million weights,
        needs about 2 GB just for that. A model with 7 billion weights needs about 112 GB, more than any single consumer
        card. Running a trained model is much cheaper: no gradients, no optimizer state, few activations kept, and the
        weights are often stored in 16 bits, so the same 7-billion model needs about 14 GB.
      </p>

      <MemFigure />

      <p>
        For the small dense network almost the whole estimate is the fixed part: its weights and activations are a few
        megabytes. For the convolutional network the activations dominate and grow with the batch: at a batch of 256 they
        are about 670 of its 1,250 MB, and doubling the batch doubles them.
      </p>

      <h2>When it doesn't fit</h2>
      <p>
        Lower the batch size first, since activations usually take the most. If a large batch matters for training, add
        up the gradients of several small batches before each step, called gradient accumulation. Training in 16-bit
        floats, mixed precision, halves the activations and speeds up most modern GPUs. Gradient checkpointing keeps only
        some activations and recomputes the rest during the backward pass, trading time for memory. And a narrower
        network, or one with fewer large layers near the input, needs less of everything.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/experiment/nets">Networks</a> the line under the network shows its parameters and about how much GPU
        memory it will need, from the same rule as the figure. The rule is rough on purpose and errs on the high side; it
        was calibrated on an RTX 5070 Ti, where measured peaks were between 2.3 and 5.7 times the forward activations. If
        the card doesn't have that much free, the page says so before training starts.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una GPU solo entrena lo que cabe en su memoria. Saber a dónde se va esa memoria dice qué cambiar cuando una
        corrida no cabe.
      </p>

      <h2>A dónde se va</h2>
      <p>
        Los <b>pesos</b> ocupan 4 bytes cada uno en flotantes de 32 bits. Los <b>gradientes</b> ocupan lo mismo otra vez,
        uno por peso. El <b>estado del optimizador</b> depende del optimizador: nada para SGD simple, un número por peso
        para momentum, dos para Adam. Las <b>activaciones</b>, los valores que calcula cada capa, se tienen que guardar
        desde la pasada hacia adelante hasta que la pasada hacia atrás las usa, y crecen con el tamaño de lote. Encima de
        eso va un costo fijo de las bibliotecas de la propia GPU, unos cientos de megabytes.
      </p>
      <p>
        Así que entrenar con Adam cuesta 16 bytes por peso antes de cualquier activación. GPT-2 small, con 124 millones de
        pesos, necesita cerca de 2 GB solo para eso. Un modelo de 7 mil millones de pesos necesita cerca de 112 GB, más que
        cualquier tarjeta de consumo. Usar un modelo ya entrenado es mucho más barato: sin gradientes, sin estado del
        optimizador, pocas activaciones guardadas, y los pesos muchas veces en 16 bits, así que el mismo modelo de 7 mil
        millones necesita cerca de 14 GB.
      </p>

      <MemFigure />

      <p>
        En la red densa pequeña casi toda la estimación es la parte fija: sus pesos y activaciones son unos cuantos
        megabytes. En la red convolucional dominan las activaciones y crecen con el lote: con un lote de 256 son cerca de
        670 de sus 1,250 MB, y duplicar el lote las duplica.
      </p>

      <h2>Cuando no cabe</h2>
      <p>
        Baja primero el tamaño de lote, porque las activaciones suelen ocupar más. Si un lote grande importa para el
        entrenamiento, suma los gradientes de varios lotes chicos antes de cada paso, lo que se llama acumulación de
        gradientes. Entrenar en flotantes de 16 bits, precisión mixta, reduce las activaciones a la mitad y acelera la
        mayoría de las GPU modernas. El gradient checkpointing guarda solo algunas activaciones y recalcula las demás en
        la pasada hacia atrás, cambiando tiempo por memoria. Y una red más angosta, o con menos capas grandes cerca de la
        entrada, necesita menos de todo.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/experiment/nets">Networks</a> la línea bajo la red muestra sus parámetros y cuánta memoria de GPU
        necesitará más o menos, con la misma regla de la figura. La regla es aproximada a propósito y se pasa del lado
        alto; se calibró en una RTX 5070 Ti, donde los picos medidos estuvieron entre 2.3 y 5.7 veces las activaciones de
        la pasada hacia adelante. Si la tarjeta no tiene esa memoria libre, la página lo dice antes de empezar.
      </p>
    </>
  )
}

/* Two networks whose sizes are counted layer by layer: weights, and values computed per example. */
const NETS = {
  mlp: { en: 'Dense network on MNIST', es: 'Red densa con MNIST', params: 784 * 256 + 256 + 256 * 256 + 256 + 256 * 10 + 10, acts: 784 + 256 + 256 + 10 },
  cnn: {
    en: 'Small CNN on CIFAR-10', es: 'CNN chica con CIFAR-10',
    params: (3 * 32 * 9 + 32) + (32 * 32 * 9 + 32) + (32 * 64 * 9 + 64) + (64 * 64 * 9 + 64) + (4096 * 256 + 256) + (256 * 10 + 10),
    acts: 3072 + 32768 * 2 + 8192 + 16384 * 2 + 4096 + 256 + 10,
  },
}
type NetKey = keyof typeof NETS
const CARD = 16 * 1024

function MemFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [net, setNet] = useState<NetKey>('cnn')
  const [batch, setBatch] = useState(256)
  const [opt, setOpt] = useState<OptName>('adam')
  const n = NETS[net]
  const m = trainMiB(n.params, n.acts, batch, opt)
  const parts: [string, number, string][] = [
    [t_('Weights', 'Pesos'), m.weights, 'var(--c1)'],
    [t_('Gradients', 'Gradientes'), m.grads, 'var(--c7)'],
    [t_('Optimizer state', 'Estado del optimizador'), m.state, 'var(--c5)'],
    [t_('Activations', 'Activaciones'), m.acts, 'var(--c2)'],
    [t_('Fixed GPU cost', 'Costo fijo de la GPU'), m.context, 'var(--muted)'],
    [t_('Safety margin', 'Margen de seguridad'), m.margin, 'var(--c4)'],
  ]
  const perEx = (n.acts * 4 * 6) / 2 ** 20
  const maxBatch = Math.floor((CARD / 1.1 - m.weights - m.grads - m.state - m.context) / perEx)
  const fmt = (mib: number) => (mib >= 1024 ? `${(mib / 1024).toFixed(2)} GB` : `${Math.round(mib)} MB`)
  return (
    <Figure caption={t_(
      'The lab\'s estimate of the GPU memory needed to train each network, split by what uses it. The bar is drawn to scale against a 16 GB card.',
      'La estimación del laboratorio de la memoria de GPU para entrenar cada red, dividida según qué la usa. La barra está a escala contra una tarjeta de 16 GB.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Network', 'Red')}>
          {(Object.keys(NETS) as NetKey[]).map((k) => <button key={k} className={net === k ? 'on' : ''} onClick={() => setNet(k)}>{t_(NETS[k].en, NETS[k].es)}</button>)}
        </div>
        <div className="seg" role="group" aria-label={t_('Optimizer', 'Optimizador')}>
          {(Object.keys(OPT_STATES) as OptName[]).map((o) => <button key={o} className={opt === o ? 'on' : ''} onClick={() => setOpt(o)}>{o === 'sgd' ? 'SGD' : o === 'adam' ? 'Adam' : 'momentum'}</button>)}
        </div>
      </div>
      <div className="lfig-controls">
        <LogSlider label={t_('Batch size', 'Tamaño de lote')} value={batch} lo={1} hi={4096} onChange={(v) => setBatch(Math.max(1, Math.round(v)))} digits={0} />
      </div>
      <div className="param-bar mem-bar" role="img" aria-label={t_('Memory by part', 'Memoria por parte')}>
        {parts.map(([name, v, color]) => <i key={name} title={`${name}: ${fmt(v)}`} style={{ flexGrow: 0, width: `${(100 * v) / CARD}%`, background: color }} />)}
      </div>
      <div className="lfig-legend">
        {parts.map(([name, v, color]) => <span key={name}><i style={{ background: color }} />{name} {fmt(v)}</span>)}
      </div>
      <Readout items={[
        [t_('Weights', 'Pesos'), n.params.toLocaleString('en-US')],
        [t_('Estimated total', 'Total estimado'), fmt(m.total)],
        [t_('Largest batch on a 16 GB card', 'Lote más grande en 16 GB'), maxBatch.toLocaleString('en-US')],
      ]} />
    </Figure>
  )
}
