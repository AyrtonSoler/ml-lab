import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout } from '../figure'
import { tr, useLearnLang } from '../lang'
import { CATS, cosine, wordVectors, type Cat } from '../words'

export function Embeddings() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A network works with numbers, so every word or character it reads has to become numbers first. An embedding
        turns each token into a short list of numbers, a vector, learned so that tokens used in similar ways end up
        with similar vectors.
      </p>

      <h2>A lookup table</h2>
      <p>
        Each token in the vocabulary gets an id. The embedding layer is a table with one row per id, for example 64
        numbers per row, and reading a token just fetches its row. That is the same as multiplying a one-hot vector (all
        zeros except a 1 at the token's id) by a weight matrix, only much cheaper. The rows start out random and are
        trained by backpropagation like any other weights.
      </p>
      <p>
        Feeding the id itself would not work: id 1,734 is not more similar to 1,735 than to 7. One-hot vectors avoid
        that, but they are as long as the vocabulary and every pair is equally far apart, so nothing learned about “cat”
        carries over to “dog”. Short learned vectors fix both problems.
      </p>

      <h2>Similar use, similar vectors</h2>
      <p>
        During training, a token's row changes whenever that helps predict what is around it. Tokens that appear in
        similar contexts get similar updates, so their vectors drift together, and the table ends up encoding a good
        deal about meaning without anyone labeling it.
      </p>

      <EmbFigure />

      <p>
        The figure skips the network. It builds a vector for each of 36 words from 3,000 short generated sentences: it
        counts which words appear within two positions of each other, keeps how much more often than chance each pair
        shows up, and compresses each word's counts to 16 numbers. That is closely related to what word2vec, a classic
        embedding method, learns with a network. The colors are only for you; the method never saw the categories. The
        groups still separate, and there is structure inside them: the pets sit apart from the farm animals, and apples and carrots, which share sentences about the market, sit
        apart from the cooked dishes.
      </p>
      <p>
        Similarity between vectors is usually measured with the <em>cosine</em> of the angle between them: 1 means
        they point the same way, 0 means unrelated. Hover over a word to see its nearest neighbors.
      </p>

      <h2>In language models</h2>
      <p>
        Large language models embed tokens, pieces of words, rather than whole words or characters. GPT-2's table has
        50,257 rows of 768 numbers, about 38.6 million weights, and many models reuse the same table in reverse for
        their output layer, to turn the last hidden vector back into a score for every token. That is called weight
        tying.
      </p>

      <h2>In the lab</h2>
      <p>
        Language models in <a href="#/experiment/seq">Sequences</a> read characters. An RNN, LSTM or GRU has an
        embedding size setting; a transformer embeds each character in vectors of its model width and ties its output
        layer to that table. During a text run, the Character map in Inside the network squeezes the embeddings onto a
        flat map, where digits, letters and punctuation often form their own groups.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una red trabaja con números, así que cada palabra o carácter que lee tiene que volverse números primero. Un
        embedding convierte cada token en una lista corta de números, un vector, aprendido de forma que los tokens que se
        usan de manera parecida terminen con vectores parecidos.
      </p>

      <h2>Una tabla de búsqueda</h2>
      <p>
        Cada token del vocabulario recibe un número de identificación. La capa de embedding es una tabla con una fila por
        número, por ejemplo de 64 números por fila, y leer un token solo es traer su fila. Es lo mismo que multiplicar un
        vector one-hot (todo ceros excepto un 1 en el número del token) por una matriz de pesos, solo que mucho más
        barato. Las filas empiezan al azar y se entrenan con retropropagación como cualquier otro peso.
      </p>
      <p>
        Pasar el número tal cual no funcionaría: el 1,734 no se parece más al 1,735 que al 7. Los vectores one-hot evitan
        eso, pero son tan largos como el vocabulario y todos los pares están igual de lejos, así que nada de lo aprendido
        sobre “gato” pasa a “perro”. Los vectores cortos aprendidos arreglan los dos problemas.
      </p>

      <h2>Uso parecido, vectores parecidos</h2>
      <p>
        Durante el entrenamiento, la fila de un token cambia cada vez que eso ayuda a predecir lo que hay a su
        alrededor. Los tokens que aparecen en contextos parecidos reciben actualizaciones parecidas, así que sus vectores
        se acercan, y la tabla termina guardando bastante sobre el significado sin que nadie lo etiquete.
      </p>

      <EmbFigure />

      <p>
        La figura se salta la red. Construye un vector para cada una de 36 palabras a partir de 3,000 oraciones cortas
        generadas: cuenta qué palabras aparecen a dos posiciones o menos una de otra, se queda con cuánto más seguido que
        por azar aparece cada par, y comprime los conteos de cada palabra a 16 números. Eso está muy relacionado con lo
        que aprende con una red word2vec, un método clásico de embeddings. Los colores son solo para ti; el método nunca
        vio las categorías. Aun así los grupos se separan, y hay estructura dentro de ellos: las mascotas quedan aparte de los animales de granja, y las manzanas y las zanahorias, que comparten oraciones
        sobre el mercado, quedan aparte de los platillos cocinados.
      </p>
      <p>
        La similitud entre vectores normalmente se mide con el <em>coseno</em> del ángulo entre ellos: 1 significa que
        apuntan hacia el mismo lado, 0 que no tienen relación. Pasa el puntero sobre una palabra para ver sus vecinas
        más cercanas.
      </p>

      <h2>En los modelos de lenguaje</h2>
      <p>
        Los modelos de lenguaje grandes hacen embeddings de tokens, pedazos de palabras, en vez de palabras completas o
        caracteres. La tabla de GPT-2 tiene 50,257 filas de 768 números, cerca de 38.6 millones de pesos, y muchos
        modelos reutilizan la misma tabla al revés en su capa de salida, para convertir el último vector oculto en una
        calificación para cada token. A eso se le llama atar los pesos (weight tying).
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Los modelos de lenguaje en <a href="#/experiment/seq">Sequences</a> leen caracteres. Una RNN, LSTM o GRU tiene un
        ajuste de tamaño del embedding; un transformer convierte cada carácter en vectores del ancho del modelo y ata su
        capa de salida a esa tabla. Durante una corrida de texto, el Character map en Inside the network aplana los
        embeddings en un mapa, donde los dígitos, las letras y la puntuación muchas veces forman sus propios grupos.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const W = 660, H = 420, PAD = 40
const SLOT = [0, 1, 2, 4, 3, 6] // series colors per category, keeping similar hues apart on the map
const CAT_NAME: Record<Cat, [string, string]> = {
  animal: ['animals', 'animales'], food: ['food', 'comida'], city: ['cities', 'ciudades'],
  color: ['colors', 'colores'], number: ['numbers', 'números'], verb: ['verbs', 'verbos'],
}

/** Nudges points apart until their labels (a dot plus text of the given width, to the right) no longer overlap. */
function declutter(p: [number, number][], widths: number[]) {
  const q = p.map(([x, y]) => [x, y] as [number, number]), hgt = 20
  for (let it = 0; it < 300; it++) {
    let moved = false
    for (let i = 0; i < q.length; i++) for (let j = i + 1; j < q.length; j++) {
      const dx = q[j][0] - q[i][0], dy = q[j][1] - q[i][1]
      const ox = (dx >= 0 ? widths[i] : widths[j]) - Math.abs(dx), oy = hgt - Math.abs(dy)
      if (ox > 0 && oy > 0) {
        moved = true
        if (oy < ox) { const s = (dy >= 0 ? 1 : -1) * (oy / 2 + 0.5); q[i][1] -= s; q[j][1] += s }
        else { const s = (dx >= 0 ? 1 : -1) * (ox / 2 + 0.5); q[i][0] -= s; q[j][0] += s }
      }
    }
    for (let i = 0; i < q.length; i++) { q[i][0] = Math.max(10, Math.min(W - widths[i] - 4, q[i][0])); q[i][1] = Math.max(12, Math.min(H - 12, q[i][1])) }
    if (!moved) break
  }
  return q
}

function EmbFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const words = useMemo(() => wordVectors(lang), [lang])
  const [sel, setSel] = useState(0)
  const xs = words.map((w) => w.xy[0]), ys = words.map((w) => w.xy[1])
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const pos = useMemo(() => declutter(words.map((w) => [
    PAD + ((w.xy[0] - x0) / (x1 - x0 || 1)) * (W - 2 * PAD - 70),
    PAD / 2 + ((w.xy[1] - y0) / (y1 - y0 || 1)) * (H - PAD),
  ] as [number, number]), words.map((w) => w.word.length * 7.2 + 14)), [words]) // eslint-disable-line react-hooks/exhaustive-deps
  const at = (w: (typeof words)[number]) => pos[words.indexOf(w)]
  const cur = words[Math.min(sel, words.length - 1)]
  const near = useMemo(() => words.filter((w) => w !== cur).map((w) => ({ w, c: cosine(cur.v, w.v) })).sort((a, b) => b.c - a.c).slice(0, 5), [words, cur])

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const color = (c: Cat) => rgb(t.series[SLOT[CATS.indexOf(c)]])
    ctx.lineWidth = 1.5; ctx.strokeStyle = t.muted
    for (const { w } of near) { ctx.beginPath(); ctx.moveTo(...at(cur)); ctx.lineTo(...at(w)); ctx.stroke() }
    ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left'
    for (const w of words) {
      const [x, y] = at(w)
      ctx.beginPath(); ctx.arc(x, y, w === cur ? 7 : 5, 0, Math.PI * 2); ctx.fillStyle = color(w.cat); ctx.fill()
      ctx.lineWidth = 2; ctx.strokeStyle = t.panel; ctx.stroke()
      ctx.lineWidth = 4; ctx.strokeStyle = t.panel; ctx.strokeText(w.word, x + 9, y)
      ctx.fillStyle = w === cur ? t.text : t.muted; ctx.fillText(w.word, x + 9, y)
    }
  }
  const onPointer = (x: number, y: number) => {
    let best = -1, bd = 24 ** 2
    pos.forEach(([a, b], i) => { const d = (a - x) ** 2 + (b - y) ** 2; if (d < bd) { bd = d; best = i } })
    if (best >= 0) setSel(best)
  }

  return (
    <Figure wide caption={t_(
      'Vectors of 16 numbers for 36 words, placed on a flat map so that words with similar vectors land close together, then nudged so the labels don\'t overlap. Hover over a word: lines join it to its five nearest neighbors.',
      'Vectores de 16 números para 36 palabras, acomodados en un mapa plano de forma que las palabras con vectores parecidos queden cerca, y luego separados un poco para que las etiquetas no se encimen. Pasa el puntero sobre una palabra: las líneas la unen con sus cinco vecinas más cercanas.')}>
      <Plot w={W} h={H} draw={draw} deps={[words, sel, lang]} label={t_('Map of word vectors', 'Mapa de vectores de palabras')} onPointer={onPointer} />
      <div className="lfig-legend">
        {CATS.map((c, i) => <span key={c}><i style={{ background: `var(--c${SLOT[i] + 1})` }} />{t_(CAT_NAME[c][0], CAT_NAME[c][1])}</span>)}
      </div>
      <Readout items={[
        [t_('Word', 'Palabra'), cur.word],
        [t_('Nearest by cosine', 'Más cercanas por coseno'), near.map(({ w, c }) => `${w.word} ${c.toFixed(2)}`).join(', ')],
      ]} />
    </Figure>
  )
}
