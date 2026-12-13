import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, LogSlider, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { NGram, TEXT, generate, reshape } from '../ngram'

export function Sampling() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Temp = () => (
  <math display="block">
    <msub><mi>p</mi><mi>i</mi></msub><mo>=</mo>
    <mfrac><msup><mi>e</mi><mrow><msub><mi>z</mi><mi>i</mi></msub><mo>/</mo><mi>T</mi></mrow></msup>
      <mrow><msub><mo>∑</mo><mi>j</mi></msub><msup><mi>e</mi><mrow><msub><mi>z</mi><mi>j</mi></msub><mo>/</mo><mi>T</mi></mrow></msup></mrow></mfrac>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        A language model doesn't write text. It gives a probability to every possible next token. Writing means picking
        one, adding it to the text and asking again, and the way that pick is made changes the result a lot.
      </p>

      <h2>Greedy or random</h2>
      <p>
        <b>Greedy decoding</b> always takes the most likely token. It sounds safe, but it tends to get stuck: once a
        phrase is likely, repeating it stays likely, and the text loops. <b>Sampling</b> draws the next token at random,
        with the model's probabilities. That gives variety, but now and then it draws something from the long tail of
        unlikely tokens, and one bad pick can derail the rest.
      </p>

      <h2>Temperature and top-k</h2>
      <p>
        The <b>temperature</b> <i>T</i> divides the model's scores <i>z</i> before the softmax:
      </p>
      <Temp />
      <p>
        At <i>T</i> = 1 nothing changes. Below 1 the likely tokens get even likelier, and near 0 sampling becomes greedy.
        Above 1 the probabilities flatten and the unlikely tokens get more of a chance. <b>Top-k</b> keeps only the
        <i> k</i> most likely tokens and shares out their probability again, which cuts the long tail entirely. A
        common variant, <b>top-p</b> or nucleus sampling, keeps the smallest set of tokens whose probabilities add up to
        <i> p</i>, so the cut adapts to how sure the model is.
      </p>

      <SampleFigure />

      <p>
        The model in the figure is not a neural network. It counts which character follows each run of three characters
        in a text of about 1,400 characters, and uses those counts as its probabilities. It is far weaker than a trained
        network, but the sampling step works exactly the same way. At temperature 0.1 it falls into a loop of the same few words. As the temperature goes up the loops
        break, and it starts joining pieces of words that never met in its text: about 1 word in 170 is made up at
        0.1, 1 in 18 at 1, and 1 in 13 at 2.5. Top-k changes little here, because after three characters this model
        rarely has more than a handful of choices. In a real model, with tens of thousands of tokens and a long tail of
        unlikely ones, it matters much more.
      </p>

      <h2>In the lab</h2>
      <p>
        After a text run in <a href="#/experiment/seq">Sequences</a>, Try the model in the Results tab writes from any
        opening you type. It has a temperature from 0.1 to 2, a “Choose among the top” setting for top-k (0 lets it pick
        any character) and the number of characters to write. Each character it writes is tinted by how sure the model
        was, and hovering over one shows what else it considered.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un modelo de lenguaje no escribe texto. Le da una probabilidad a cada token posible que podría seguir. Escribir
        es elegir uno, agregarlo al texto y volver a preguntar, y la forma de hacer esa elección cambia mucho el
        resultado.
      </p>

      <h2>Codicioso o al azar</h2>
      <p>
        La <b>decodificación codiciosa</b> (greedy) siempre toma el token más probable. Suena seguro, pero tiende a
        atorarse: una vez que una frase es probable, repetirla sigue siendo probable, y el texto da vueltas. El
        <b> muestreo</b> saca el siguiente token al azar, con las probabilidades del modelo. Eso da variedad, pero de vez
        en cuando saca algo de la cola larga de tokens poco probables, y una mala elección puede descarrilar el resto.
      </p>

      <h2>Temperatura y top-k</h2>
      <p>
        La <b>temperatura</b> <i>T</i> divide las calificaciones <i>z</i> del modelo antes del softmax:
      </p>
      <Temp />
      <p>
        Con <i>T</i> = 1 no cambia nada. Abajo de 1 los tokens probables se vuelven todavía más probables, y cerca de 0 el
        muestreo se vuelve codicioso. Arriba de 1 las probabilidades se aplanan y los tokens poco probables tienen más
        oportunidad. El <b>top-k</b> se queda solo con los <i>k</i> tokens más probables y vuelve a repartir su
        probabilidad, lo que corta la cola larga por completo. Una variante común, el <b>top-p</b> o muestreo de núcleo,
        se queda con el grupo más chico de tokens cuyas probabilidades suman <i>p</i>, así que el corte se adapta a qué
        tan seguro está el modelo.
      </p>

      <SampleFigure />

      <p>
        El modelo de la figura no es una red neuronal. Cuenta qué carácter sigue a cada grupo de tres caracteres en un
        texto de unos 1,400 caracteres, y usa esos conteos como probabilidades. Es mucho más débil que una red entrenada,
        pero el paso de muestreo funciona exactamente igual. Con temperatura 0.1 cae en un ciclo de las mismas pocas palabras. Al subir la temperatura los ciclos
        se rompen, y empieza a unir pedazos de palabras que nunca estuvieron juntos en su texto: alrededor de 1 palabra
        de cada 25 es inventada con 0.1, 1 de cada 6 con 1, y 1 de cada 5 con 2.5. Aquí el top-k cambia poco, porque
        después de tres caracteres este modelo casi nunca tiene más que unas cuantas opciones. En un modelo real, con
        decenas de miles de tokens y una cola larga de tokens poco probables, importa mucho más.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Después de una corrida de texto en <a href="#/experiment/seq">Sequences</a>, Try the model en la pestaña Results
        escribe a partir de cualquier inicio que teclees. Tiene una temperatura de 0.1 a 2, un ajuste “Choose among the
        top” para el top-k (0 le deja elegir cualquier carácter) y el número de caracteres a escribir. Cada carácter que
        escribe se tiñe según qué tan seguro estaba el modelo, y al pasar el puntero sobre uno se ve qué más consideró.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const PROMPTS = { en: ['The boats ', 'In the winter ', 'The baker '], es: ['Las lanchas ', 'En el invierno ', 'La panadera '] }
const BOX = { x0: 40, x1: 650, y0: 10, y1: 160 }
const SHOW = 14

function SampleFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const model = useMemo(() => new NGram(TEXT[lang], 4), [lang])
  const [pi, setPi] = useState(0)
  const [temp, setTemp] = useState(1)
  const [k, setK] = useState(0)
  const [seed, setSeed] = useState(1)
  const prompt = PROMPTS[lang][pi]
  const { probs } = model.next(prompt)
  const shaped = reshape(probs, temp, k)
  const text = useMemo(() => generate(model, prompt, 240, temp, k, seed), [model, prompt, temp, k, seed])
  const label = (c: string) => (c === ' ' ? '␣' : c === '\n' ? '↵' : c)

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const n = Math.min(SHOW, probs.length), slot = (BOX.x1 - BOX.x0) / SHOW, h = BOX.y1 - BOX.y0
    ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle'
    for (const g of [0, 0.5, 1]) {
      const y = BOX.y1 - g * h
      ctx.strokeStyle = t.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(BOX.x0, y + 0.5); ctx.lineTo(BOX.x1, y + 0.5); ctx.stroke()
      ctx.fillStyle = t.muted; ctx.textAlign = 'right'; ctx.fillText(g.toFixed(1), BOX.x0 - 6, y)
    }
    for (let i = 0; i < n; i++) {
      const [c, p] = probs[i], q = shaped.find(([d]) => d === c)?.[1] ?? 0
      const x = BOX.x0 + i * slot + slot * 0.15, bw = slot * 0.7
      ctx.fillStyle = rgb(t.series[0], 0.22); ctx.fillRect(x, BOX.y1 - p * h, bw / 2 - 1, p * h)
      ctx.fillStyle = rgb(t.series[0]); ctx.beginPath(); ctx.roundRect(x + bw / 2 + 1, BOX.y1 - q * h, bw / 2 - 1, q * h, [3, 3, 0, 0]); ctx.fill()
      ctx.fillStyle = t.text; ctx.textAlign = 'center'; ctx.font = '15px ui-monospace, monospace'
      ctx.fillText(label(c), x + bw / 2, BOX.y1 + 16); ctx.font = '13px system-ui, sans-serif'
    }
  }
  const kept = shaped.filter(([, p]) => p >= 0.01).length

  return (
    <Figure wide caption={t_(
      'The chances of each next character after the opening, most likely first: faint bars are the model\'s own probabilities, solid bars after temperature and top-k. Below, 240 characters written with these settings.',
      'Las probabilidades de cada carácter siguiente después del inicio, de más a menos probable: las barras tenues son las probabilidades del propio modelo, las sólidas después de la temperatura y el top-k. Abajo, 240 caracteres escritos con estos ajustes.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Opening', 'Inicio')}>
          {PROMPTS[lang].map((p, i) => <button key={p} className={pi === i ? 'on' : ''} onClick={() => setPi(i)}>{p.trim()}</button>)}
        </div>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('Write again', 'Escribir de nuevo')}</button>
      </div>
      <div className="lfig-controls">
        <LogSlider label={t_('Temperature', 'Temperatura')} value={temp} lo={0.1} hi={2.5} onChange={setTemp} digits={2} />
        <Slider label={t_('Top-k (0 = all)', 'Top-k (0 = todos)')} value={k} min={0} max={10} step={1} onChange={setK} />
      </div>
      <Plot w={660} h={190} draw={draw} deps={[probs, shaped, lang]} label={t_('Next-character probabilities', 'Probabilidades del siguiente carácter')} />
      <p className="sample-text"><span className="muted">{prompt}</span>{text}</p>
      <Readout items={[
        [t_('Characters seen after this context', 'Caracteres vistos después de este contexto'), String(probs.length)],
        [t_('With a chance of 1% or more after the changes', 'Con probabilidad de 1% o más después de los cambios'), String(kept)],
      ]} />
    </Figure>
  )
}
