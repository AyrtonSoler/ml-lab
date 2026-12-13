import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { quantize, weights } from '../practice'

export function Export() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A trained network is a long list of numbers plus the code that knows what to do with them. Using it somewhere
        else means taking both, and knowing exactly what it expects as input.
      </p>

      <h2>Weights or a whole program</h2>
      <p>
        <b>The weights alone</b>, a PyTorch state dict, are the smallest thing to save, but they are only useful next to
        the code that defines the same network. <b>An exported program</b> stores the computation as well, so it runs
        without the original code. <b>ONNX</b> is the most widely supported format of this kind: ONNX Runtime runs it from
        Python, C++, C#, Java and the browser, on CPUs and GPUs. PyTorch's own <b>torch.export</b> saves a program that
        PyTorch can load and run without your model's code.
      </p>
      <p>
        Whatever the format, write down what goes in and what comes out: the shape and order of the input, its type and
        range, how it was normalized during training, and what each output means. Most failures after export are about
        this, not about the model. An image network trained on pixels from 0 to 1, given pixels from 0 to 255, still runs
        and quietly gives wrong answers.
      </p>
      <p>
        Never load a model file from someone you don't trust with a loader that can run code. Python's pickle format, used
        by older PyTorch checkpoints, can run arbitrary code when opened. torch.load with weights_only=True, and formats like
        safetensors and ONNX, only read data.
      </p>

      <h2>Fewer bits</h2>
      <p>
        To make a model smaller and faster, its weights can be stored with fewer bits: quantization. Each weight is
        rounded to the nearest of a small set of levels, and only the level number is stored.
      </p>

      <QuantFigure />

      <p>
        With 8 bits the rounding error is about 1% of the weights' size, which most networks barely notice, and the file is
        4 times smaller than in 32-bit floats. With 4 bits the error grows to about 19% here, because a single scale is
        stretched to fit the largest weight and most weights share just a few levels near zero. The 4-bit formats used for
        language models give each small group of weights its own scale to keep that error down.
      </p>

      <h2>In the lab</h2>
      <p>
        Every run has an Export menu. For a finished network from
        Networks, Sequences, Latent space or Games it offers these files. ONNX model is for ONNX Runtime in Python, C++ or the browser, when the server
        has the ONNX tools installed. PyTorch model (.pt2) loads with torch.export.load(file).module(). Raw weights (.pt) is
        the state dict. Image networks are exported to take float pixels from 0 to 1, shaped (N, C, H, W), with the
        normalization built in, and the ONNX file records its inputs and outputs. Report gives one page with the settings,
        results and curves. The lab itself loads weights only with weights_only=True.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una red entrenada es una lista larga de números más el código que sabe qué hacer con ellos. Usarla en otro lado
        significa llevarse las dos cosas, y saber exactamente qué espera como entrada.
      </p>

      <h2>Los pesos o un programa completo</h2>
      <p>
        <b>Los pesos solos</b>, un state dict de PyTorch, son lo más chico que se puede guardar, pero solo sirven junto al
        código que define la misma red. <b>Un programa exportado</b> guarda también el cálculo, así que corre sin el código
        original. <b>ONNX</b> es el formato de este tipo con más soporte: ONNX Runtime lo corre desde Python, C++, C#, Java
        y el navegador, en CPU y GPU. El <b>torch.export</b> de PyTorch guarda un programa que PyTorch puede cargar y correr
        sin el código de tu modelo.
      </p>
      <p>
        Sea cual sea el formato, anota qué entra y qué sale: la forma y el orden de la entrada, su tipo y rango, cómo se
        normalizó al entrenar, y qué significa cada salida. La mayoría de las fallas después de exportar vienen de esto, no
        del modelo. Una red de imágenes entrenada con pixeles de 0 a 1, si recibe pixeles de 0 a 255, sigue corriendo y da
        respuestas equivocadas sin avisar.
      </p>
      <p>
        Nunca cargues un archivo de modelo de alguien en quien no confías con un cargador que pueda ejecutar código. El
        formato pickle de Python, que usan los checkpoints viejos de PyTorch, puede ejecutar cualquier código al abrirse.
        torch.load con weights_only=True, y formatos como safetensors y ONNX, solo leen datos.
      </p>

      <h2>Menos bits</h2>
      <p>
        Para hacer un modelo más chico y rápido, sus pesos se pueden guardar con menos bits: cuantización. Cada peso se
        redondea al más cercano de un conjunto chico de niveles, y solo se guarda el número de nivel.
      </p>

      <QuantFigure />

      <p>
        Con 8 bits el error de redondeo es cerca de 1% del tamaño de los pesos, lo que casi ninguna red nota, y el archivo
        queda 4 veces más chico que en flotantes de 32 bits. Con 4 bits el error sube a cerca de 19% aquí, porque una sola
        escala se estira hasta el peso más grande y la mayoría de los pesos comparten unos pocos niveles cerca de cero. Los
        formatos de 4 bits que se usan en modelos de lenguaje le dan a cada grupo chico de pesos su propia escala para
        bajar ese error.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Cada corrida tiene un menú Export. Para una red terminada de
        Networks, Sequences, Latent space o Games ofrece estos archivos. ONNX model es para ONNX Runtime en Python, C++ o el navegador, cuando
        el servidor tiene instaladas las herramientas de ONNX. PyTorch model (.pt2) se carga con
        torch.export.load(file).module(). Raw weights (.pt) es el state dict. Las redes de imágenes se exportan para recibir
        pixeles flotantes de 0 a 1, con forma (N, C, H, W), con la normalización adentro, y el archivo ONNX registra sus
        entradas y salidas. Report da una página con los ajustes, resultados y curvas. El laboratorio mismo solo carga pesos
        con weights_only=True.
      </p>
    </>
  )
}

const W_ = weights(20000, 3)
const QW = 660, QH = 240, BOX = { x0: 20, x1: QW - 20, y0: 12, y1: QH - 36 }

function QuantFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [bits, setBits] = useState(8)
  const q = useMemo(() => quantize(W_, bits), [bits])
  const max = q.step * q.levels
  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const NB = 120, hist = new Array(NB).fill(0)
    for (const v of W_) hist[Math.min(NB - 1, Math.floor(((v + max) / (2 * max)) * NB))]++
    const top = Math.max(...hist), bw = (BOX.x1 - BOX.x0) / NB
    hist.forEach((c, i) => { const h = (c / top) * (BOX.y1 - BOX.y0); ctx.fillStyle = rgb(t.series[0], 0.55); ctx.fillRect(BOX.x0 + i * bw, BOX.y1 - h, bw - 1, h) })
    const px = (v: number) => BOX.x0 + ((v + max) / (2 * max)) * (BOX.x1 - BOX.x0)
    if (q.levels <= 64) {
      ctx.strokeStyle = rgb(t.series[1]); ctx.lineWidth = 1.5
      for (let k = -q.levels; k <= q.levels; k++) { const x = px(k * q.step); ctx.beginPath(); ctx.moveTo(x, BOX.y0); ctx.lineTo(x, BOX.y1); ctx.stroke() }
    }
    ctx.strokeStyle = t.border; ctx.beginPath(); ctx.moveTo(BOX.x0, BOX.y1 + 0.5); ctx.lineTo(BOX.x1, BOX.y1 + 0.5); ctx.stroke()
    ctx.font = '13px system-ui, sans-serif'; ctx.fillStyle = t.muted; ctx.textAlign = 'center'; ctx.textBaseline = 'top'
    ctx.fillText(max.toFixed(3), BOX.x1, BOX.y1 + 8); ctx.fillText((-max).toFixed(3), BOX.x0 + 16, BOX.y1 + 8); ctx.fillText('0', px(0), BOX.y1 + 8)
  }
  return (
    <Figure wide caption={t_(
      'The values of 20,000 weights (blue) and the levels they get rounded to (orange lines; above 7 bits there are too many to draw).',
      'Los valores de 20,000 pesos (azul) y los niveles a los que se redondean (líneas naranjas; con más de 7 bits son demasiadas para dibujarlas).')}>
      <div className="lfig-controls">
        <Slider label={t_('Bits per weight', 'Bits por peso')} value={bits} min={2} max={8} step={1} onChange={setBits} />
      </div>
      <Plot w={QW} h={QH} draw={draw} deps={[q, lang]} label={t_('Weights and rounding levels', 'Pesos y niveles de redondeo')} />
      <Readout items={[
        [t_('Levels', 'Niveles'), String(2 * q.levels + 1)],
        [t_('Rounding error, relative to the weights', 'Error de redondeo, relativo a los pesos'), `${(q.relErr * 100).toFixed(1)}%`],
        [t_('Size of a million weights', 'Tamaño de un millón de pesos'), `${(bits / 8).toFixed(bits % 8 ? 2 : 0)} MB ${t_('instead of', 'en vez de')} 4 MB`],
      ]} />
    </Figure>
  )
}
