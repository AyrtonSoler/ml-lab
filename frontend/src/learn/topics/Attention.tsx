import { useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Attention() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Soft = () => (
  <math display="block">
    <msub><mi>a</mi><mi>i</mi></msub><mo>=</mo>
    <mfrac><mrow><msup><mi>e</mi><mrow><mi>q</mi><mo>·</mo><msub><mi>k</mi><mi>i</mi></msub></mrow></msup></mrow>
      <mrow><msub><mo>∑</mo><mi>j</mi></msub><msup><mi>e</mi><mrow><mi>q</mi><mo>·</mo><msub><mi>k</mi><mi>j</mi></msub></mrow></msup></mrow></mfrac>
    <mspace width="2em" />
    <mtext>output</mtext><mo>=</mo><munder><mo>∑</mo><mi>i</mi></munder><msub><mi>a</mi><mi>i</mi></msub><msub><mi>v</mi><mi>i</mi></msub>
  </math>
)

const Matrix = () => (
  <math display="block">
    <mtext>Attention</mtext><mo>(</mo><mi>Q</mi><mo>,</mo><mi>K</mi><mo>,</mo><mi>V</mi><mo>)</mo><mo>=</mo>
    <mtext>softmax</mtext><mo>(</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mi>T</mi></msup></mrow><msqrt><mi>d</mi></msqrt></mfrac><mo>)</mo><mi>V</mi>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        Attention lets each position in a sequence look at every other position and take in what it needs, in a single
        step, however far apart they are. It is the core of the transformer.
      </p>

      <h2>A soft lookup</h2>
      <p>
        A dictionary lookup takes a key and returns exactly one value. Attention is a soft version of that. It compares a
        <em> query</em> with every <em>key</em>, turns the scores into weights that add up to 1 with a softmax, and returns
        the weighted average of the <em>values</em>:
      </p>
      <Soft />
      <p>
        Because the weights change smoothly with the query, gradients flow through them, and a network can learn what to
        look for.
      </p>

      <AttnFigure />

      <p>
        Drag the query. Pointed between two keys, it splits the weight between them, and the output falls between their
        values. The length of the query matters too: it multiplies every score, so a longer query makes the softmax
        sharper, until nearly all the weight goes to one key and the lookup becomes almost exact. A short query near the
        center spreads the weight nearly evenly, and the output approaches the plain average of the values, 4.83.
      </p>

      <h2>Self-attention</h2>
      <p>
        In a transformer every token makes its own query, key and value from its vector, with three learned matrices.
        Each token's query is compared with the keys of all the tokens, and its output is the weighted average of their
        values. A pronoun can learn to put its weight on the noun it refers to; a closing bracket, on the opening one.
        For all tokens at once, in matrix form:
      </p>
      <Matrix />
      <p>
        The division by √<i>d</i>, the square root of the vector length, is there because dot products of long vectors
        are large. Without it the scores would start out so big that the softmax would be as sharp as a long query in
        the figure, and the gradients through it would be tiny.
      </p>
      <p>
        <b>Several heads</b> run attention in parallel, each with its own smaller queries, keys and values, so one head
        can track the previous token while another tracks the subject of the sentence. Their outputs are joined back
        together. <b>A causal mask</b> keeps a language model honest: when it predicts the next token, a position may
        not look at later ones, so their scores are set to minus infinity before the softmax and get zero weight.
      </p>
      <p>
        The cost is that every position is compared with every other one. A context of <i>n</i> tokens needs
        <i> n</i>² scores in every head of every layer, so doubling the context quadruples the work of attention.
      </p>

      <h2>In the lab</h2>
      <p>
        Choose the transformer in <a href="#/experiment/seq">Sequences</a> and set the number of heads. During a run,
        the Attention card in Inside the network shows one map per head: each row is the position being read, and its
        bright cells are where it looks. On text, the upper triangle stays dark because of the causal mask.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La atención permite que cada posición de una secuencia mire todas las demás posiciones y tome lo que necesita, en
        un solo paso, sin importar qué tan lejos estén. Es el corazón del transformer.
      </p>

      <h2>Una búsqueda suave</h2>
      <p>
        Una búsqueda en un diccionario recibe una llave y devuelve exactamente un valor. La atención es una versión suave
        de eso. Compara una <em>consulta</em> (query) con cada <em>llave</em> (key), convierte las calificaciones en pesos
        que suman 1 con un softmax, y devuelve el promedio ponderado de los <em>valores</em> (values):
      </p>
      <Soft />
      <p>
        Como los pesos cambian con suavidad cuando cambia la consulta, los gradientes pasan a través de ellos, y una red
        puede aprender qué buscar.
      </p>

      <AttnFigure />

      <p>
        Arrastra la consulta. Si apunta entre dos llaves, reparte el peso entre ellas, y la salida queda entre sus
        valores. La longitud de la consulta también importa: multiplica todas las calificaciones, así que una consulta
        más larga hace más agudo el softmax, hasta que casi todo el peso va a una llave y la búsqueda se vuelve casi
        exacta. Una consulta corta cerca del centro reparte el peso casi por igual, y la salida se acerca al promedio
        simple de los valores, 4.83.
      </p>

      <h2>Autoatención</h2>
      <p>
        En un transformer cada token hace su propia consulta, llave y valor a partir de su vector, con tres matrices
        aprendidas. La consulta de cada token se compara con las llaves de todos los tokens, y su salida es el promedio
        ponderado de sus valores. Un pronombre puede aprender a poner su peso en el sustantivo al que se refiere; un
        paréntesis que cierra, en el que abre. Para todos los tokens a la vez, en forma de matrices:
      </p>
      <Matrix />
      <p>
        La división entre √<i>d</i>, la raíz de la longitud de los vectores, está porque los productos punto de vectores
        largos son grandes. Sin ella las calificaciones empezarían tan grandes que el softmax sería tan agudo como una
        consulta larga en la figura, y los gradientes a través de él serían diminutos.
      </p>
      <p>
        <b>Varias cabezas</b> corren la atención en paralelo, cada una con sus propias consultas, llaves y valores más
        chicos, así que una cabeza puede seguir el token anterior mientras otra sigue el sujeto de la oración. Sus
        salidas se vuelven a juntar. <b>Una máscara causal</b> mantiene honesto a un modelo de lenguaje: cuando predice
        el siguiente token, una posición no puede mirar las posteriores, así que sus calificaciones se ponen en menos
        infinito antes del softmax y reciben peso cero.
      </p>
      <p>
        El costo es que cada posición se compara con todas las demás. Un contexto de <i>n</i> tokens necesita
        <i> n</i>² calificaciones en cada cabeza de cada capa, así que duplicar el contexto cuadruplica el trabajo de la
        atención.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Elige el transformer en <a href="#/experiment/seq">Sequences</a> y ajusta el número de cabezas. Durante una
        corrida, la tarjeta Attention en Inside the network muestra un mapa por cabeza: cada fila es la posición que se
        está leyendo, y sus celdas brillantes son a donde mira. Con texto, el triángulo superior se queda oscuro por la
        máscara causal.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: one query against six keys */

const ANGLES = [10, 70, 130, 190, 250, 310].map((d) => (d * Math.PI) / 180)
const KEYS = ANGLES.map((a) => [1.5 * Math.cos(a), 1.5 * Math.sin(a)] as [number, number])
const VALUES = [3, 8, 1, 6, 2, 9]
const S = 324, R = 4 // canvas size, plane range ±R

function AttnFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [q, setQ] = useState<[number, number]>([1.3, 0.9])
  const scores = KEYS.map(([x, y]) => q[0] * x + q[1] * y)
  const m = Math.max(...scores), e = scores.map((s) => Math.exp(s - m)), z = e.reduce((a, b) => a + b, 0)
  const w = e.map((v) => v / z)
  const out = w.reduce((s, a, i) => s + a * VALUES[i], 0)

  const sx = (x: number) => S / 2 + (x / R) * (S / 2 - 14), sy = (y: number) => S / 2 - (y / R) * (S / 2 - 14)
  const arrow = (ctx: CanvasRenderingContext2D, x: number, y: number, color: string, width: number) => {
    const X = sx(x), Y = sy(y), a = Math.atan2(Y - S / 2, X - S / 2)
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width
    ctx.beginPath(); ctx.moveTo(S / 2, S / 2); ctx.lineTo(X, Y); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(X, Y); ctx.lineTo(X - 10 * Math.cos(a - 0.4), Y - 10 * Math.sin(a - 0.4)); ctx.lineTo(X - 10 * Math.cos(a + 0.4), Y - 10 * Math.sin(a + 0.4)); ctx.fill()
  }
  const drawPlane = (ctx: CanvasRenderingContext2D, t: Theme) => {
    ctx.strokeStyle = t.grid; ctx.lineWidth = 1
    ctx.beginPath(); ctx.moveTo(sx(-R), sy(0)); ctx.lineTo(sx(R), sy(0)); ctx.moveTo(sx(0), sy(-R)); ctx.lineTo(sx(0), sy(R)); ctx.stroke()
    ctx.beginPath(); ctx.arc(S / 2, S / 2, sx(1.5) - S / 2, 0, Math.PI * 2); ctx.stroke()
    ctx.font = '13px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
    KEYS.forEach(([x, y], i) => {
      arrow(ctx, x, y, rgb(t.series[0], 0.35 + 0.65 * w[i]), 2)
      ctx.fillStyle = t.text; ctx.fillText(`${i + 1}`, sx(x * 1.25), sy(y * 1.25))
    })
    arrow(ctx, q[0], q[1], rgb(t.series[1]), 2.5)
    ctx.fillStyle = rgb(t.series[1]); ctx.fillText('q', sx(q[0]) + 12, sy(q[1]) - 12)
  }
  const BW = { x0: 40, x1: S - 8, y0: 14, y1: S - 52 }
  const drawBars = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const n = VALUES.length, slot = (BW.x1 - BW.x0) / n, h = BW.y1 - BW.y0
    ctx.strokeStyle = t.grid; ctx.lineWidth = 1; ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle'
    for (const g of [0, 0.5, 1]) {
      const y = BW.y1 - g * h
      ctx.beginPath(); ctx.moveTo(BW.x0, y + 0.5); ctx.lineTo(BW.x1, y + 0.5); ctx.stroke()
      ctx.fillStyle = t.muted; ctx.textAlign = 'right'; ctx.fillText(g.toFixed(1), BW.x0 - 6, y)
    }
    w.forEach((v, i) => {
      const x = BW.x0 + i * slot + slot * 0.18, bw = slot * 0.64, bh = v * h
      ctx.fillStyle = rgb(t.series[0]); ctx.beginPath(); ctx.roundRect(x, BW.y1 - bh, bw, bh, [4, 4, 0, 0]); ctx.fill()
      ctx.fillStyle = t.text; ctx.textAlign = 'center'; ctx.fillText(`${i + 1}`, x + bw / 2, BW.y1 + 14)
      ctx.fillStyle = t.muted; ctx.fillText(`v=${VALUES[i]}`, x + bw / 2, BW.y1 + 32)
    })
  }
  const onPointer = (px: number, py: number, kind: string) => {
    if (kind === 'up') return
    const x = ((px - S / 2) / (S / 2 - 14)) * R, y = (-(py - S / 2) / (S / 2 - 14)) * R
    setQ([Math.max(-R, Math.min(R, x)), Math.max(-R, Math.min(R, y))])
  }

  return (
    <Figure wide caption={t_(
      'Left: six keys of length 1.5 (blue, stronger for more weight) and the query q (orange); drag the query anywhere. Right: the attention weight on each key, from 0 to 1, with the value stored under it.',
      'Izquierda: seis llaves de longitud 1.5 (azules, más intensas con más peso) y la consulta q (naranja); arrastra la consulta a donde quieras. Derecha: el peso de atención en cada llave, de 0 a 1, con el valor guardado bajo ella.')}>
      <div className="lfig-row">
        <Plot w={S} h={S} draw={drawPlane} deps={[q]} label={t_('Query and keys', 'Consulta y llaves')} onPointer={onPointer} />
        <Plot w={S} h={S} draw={drawBars} deps={[w]} label={t_('Attention weights', 'Pesos de atención')} />
      </div>
      <Readout items={[
        [t_('Length of the query', 'Longitud de la consulta'), Math.hypot(...q).toFixed(2)],
        [t_('Largest weight', 'Peso más grande'), `${Math.max(...w).toFixed(2)} (${w.indexOf(Math.max(...w)) + 1})`],
        [t_('Output: weighted average of the values', 'Salida: promedio ponderado de los valores'), out.toFixed(2)],
      ]} />
    </Figure>
  )
}
