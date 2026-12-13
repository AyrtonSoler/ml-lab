import { useState } from 'react'
import { useTheme } from '../../theme'
import { Figure, LogSlider, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Transformers() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        The transformer is the architecture behind today's language models. It drops recurrence: attention connects
        every position to every other directly, so a whole sequence is processed at once, which suits a GPU.
      </p>

      <h2>The pieces</h2>
      <p>
        Tokens first become vectors through an embedding table. Attention on its own ignores order, since it is a
        weighted average over positions, so a second table adds a vector for each position. Then comes a stack of
        identical blocks, and at the end a layer that scores every token in the vocabulary as the next one.
      </p>

      <BlockDiagram />

      <p>
        Each block does two things, each wrapped in a residual connection. <b>Attention</b> moves information between
        positions: each one gathers what it needs from the others. The <b>MLP</b>, two dense layers with a hidden layer
        four times wider, then works on each position on its own. A layer normalization before each part keeps the
        values in a steady range. A useful picture is a running vector for each position, the residual stream, that
        every block reads from and adds to.
      </p>
      <p>
        Training is next-token prediction at every position at once. With the causal mask, position 10 sees only
        positions 1 to 10, so one pass over a text of 1,000 tokens gives 1,000 training examples. The loss is the usual
        cross-entropy, and the optimizer is usually AdamW with a short warmup and a slowly falling learning rate.
      </p>

      <h2>Where the parameters are</h2>
      <p>
        With a model width <i>d</i>, each block has about 12<i>d</i>² weights: 4<i>d</i>² in attention (queries, keys,
        values and the output projection) and 8<i>d</i>² in the MLP. The embedding table adds one row of <i>d</i> numbers
        per token in the vocabulary, and the position table one per position.
      </p>

      <ParamFigure />

      <p>
        The GPT-2 small preset gives 124,439,808, the published size of that model. Two things in the calculator are
        easy to miss. The number of heads changes nothing: the heads split the width <i>d</i> between them. And the
        context length adds very few weights, only the position table, but the attention work grows with its square.
        In a small model on characters most of the weights are in the blocks; in GPT-2 small almost a third are in
        the embedding table.
      </p>

      <h2>In the lab</h2>
      <p>
        The transformer in <a href="#/experiment/seq">Sequences</a> follows the GPT-2 design: learned position
        embeddings, layer normalization before attention and the MLP, an MLP four times wider than the model with GELU,
        and an output layer tied to the embedding table. Its model width is the hidden size setting, which must be a
        multiple of the number of heads, and its context is the number of characters it sees at once. The Mini-GPT template uses a width of 192, 4
        blocks, 6 heads and a context of 128 characters; with about 100 different characters that is 1.8 million
        weights.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        El transformer es la arquitectura detrás de los modelos de lenguaje actuales. Deja fuera la recurrencia: la
        atención conecta cada posición con todas las demás de forma directa, así que una secuencia completa se procesa a
        la vez, lo que le queda bien a una GPU.
      </p>

      <h2>Las piezas</h2>
      <p>
        Primero los tokens se vuelven vectores con una tabla de embeddings. La atención por sí sola ignora el orden,
        porque es un promedio ponderado sobre posiciones, así que una segunda tabla suma un vector para cada posición.
        Luego viene una pila de bloques idénticos, y al final una capa que califica cada token del vocabulario como el
        siguiente.
      </p>

      <BlockDiagram />

      <p>
        Cada bloque hace dos cosas, cada una envuelta en una conexión residual. La <b>atención</b> mueve información
        entre posiciones: cada una junta lo que necesita de las demás. El <b>MLP</b>, dos capas densas con una capa oculta
        cuatro veces más ancha, luego trabaja en cada posición por separado. Una normalización por capa antes de cada
        parte mantiene los valores en un rango estable. Una imagen útil es un vector que corre por cada posición, el
        flujo residual, del que cada bloque lee y al que le suma.
      </p>
      <p>
        El entrenamiento es predecir el siguiente token en todas las posiciones a la vez. Con la máscara causal, la
        posición 10 solo ve las posiciones 1 a 10, así que una pasada sobre un texto de 1,000 tokens da 1,000 ejemplos de
        entrenamiento. La pérdida es la entropía cruzada de siempre, y el optimizador normalmente es AdamW con un
        calentamiento corto y una tasa de aprendizaje que baja despacio.
      </p>

      <h2>Dónde están los parámetros</h2>
      <p>
        Con un ancho de modelo <i>d</i>, cada bloque tiene cerca de 12<i>d</i>² pesos: 4<i>d</i>² en la atención
        (consultas, llaves, valores y la proyección de salida) y 8<i>d</i>² en el MLP. La tabla de embeddings suma una
        fila de <i>d</i> números por cada token del vocabulario, y la tabla de posiciones una por posición.
      </p>

      <ParamFigure />

      <p>
        El preajuste GPT-2 small da 124,439,808, el tamaño publicado de ese modelo. Hay dos cosas fáciles de pasar por
        alto en la calculadora. El número de cabezas no cambia nada: las cabezas se reparten el ancho <i>d</i>. Y la
        longitud del contexto suma muy pocos pesos, solo la tabla de posiciones, pero el trabajo de la atención crece con
        su cuadrado. En un modelo chico de caracteres la mayoría de los pesos están en los bloques; en GPT-2 small casi
        un tercio está en la tabla de embeddings.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        El transformer de <a href="#/experiment/seq">Sequences</a> sigue el diseño de GPT-2: embeddings de posición
        aprendidos, normalización por capa antes de la atención y del MLP, un MLP cuatro veces más ancho que el modelo
        con GELU, y una capa de salida atada a la tabla de embeddings. Su ancho de modelo es el ajuste de tamaño oculto
        (hidden size), que debe ser múltiplo del número de cabezas, y su contexto es el número de caracteres que ve a la vez. La plantilla Mini-GPT usa un ancho de 192, 4 bloques,
        6 cabezas y un contexto de 128 caracteres; con unos 100 caracteres distintos son 1.8 millones de pesos.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure 1: one block */

function BlockDiagram() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const T = useTheme()
  const X = 200, BW = 240
  const box = (y: number, label: string, strong = false) => (
    <g key={label + y}>
      <rect x={X - BW / 2} y={y} width={BW} height={34} rx="8" fill={T.panel} stroke={strong ? T.text : T.border} strokeWidth={strong ? 1.5 : 1} />
      <text x={X} y={y + 22} textAnchor="middle" fill={T.text} fontSize="14">{label}</text>
    </g>
  )
  const plus = (y: number) => (
    <g key={'p' + y}><circle cx={X} cy={y} r="11" fill={T.panel} stroke={T.text} strokeWidth="1.5" />
      <text x={X} y={y + 5} textAnchor="middle" fill={T.text} fontSize="16">+</text></g>
  )
  const arrow = (y0: number, y1: number) => <line key={'a' + y0} x1={X} y1={y0} x2={X} y2={y1} stroke={T.muted} strokeWidth="1.5" markerEnd="url(#tf-arrow)" />
  const skip = (yFrom: number, yTo: number) => (
    <path key={'s' + yFrom} d={`M ${X} ${yFrom} H ${X + BW / 2 + 30} V ${yTo} H ${X + 13}`} fill="none" stroke={T.muted} strokeWidth="1.5" markerEnd="url(#tf-arrow)" />
  )
  // layout, top to bottom
  return (
    <Figure caption={t_(
      'The path of each position through the network, top to bottom. The dashed frame is one block; GPT-2 small stacks 12 of them. The lines on the right are the residual connections.',
      'El camino de cada posición por la red, de arriba hacia abajo. El marco punteado es un bloque; GPT-2 small apila 12. Las líneas de la derecha son las conexiones residuales.')}>
      <svg className="tf-svg" viewBox="0 0 400 560" role="img" aria-label={t_('Diagram of a transformer', 'Diagrama de un transformer')}>
        <defs><marker id="tf-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill={T.muted} /></marker></defs>
        {box(8, t_('Token embedding + position', 'Embedding del token + posición'), true)}
        {arrow(42, 92)}
        <rect x={X - BW / 2 - 18} y={70} width={BW + 84} height={330} rx="10" fill="none" stroke={T.muted} strokeDasharray="5 4" />
        <text x={X - BW / 2 - 8} y={88} fill={T.muted} fontSize="13">{t_('block × N', 'bloque × N')}</text>
        {box(94, t_('Layer norm', 'Normalización por capa'))}
        {arrow(128, 146)}
        {box(148, t_('Multi-head attention', 'Atención de varias cabezas'), true)}
        {arrow(182, 204)}
        {plus(216)}
        {skip(66 + 12, 216)}
        {arrow(227, 252)}
        {box(254, t_('Layer norm', 'Normalización por capa'))}
        {arrow(288, 306)}
        {box(308, t_('MLP: d → 4d → d', 'MLP: d → 4d → d'), true)}
        {arrow(342, 364)}
        {plus(376)}
        {skip(240, 376)}
        {arrow(387, 430)}
        {box(432, t_('Layer norm', 'Normalización por capa'))}
        {arrow(466, 484)}
        {box(486, t_('Scores for every token', 'Calificación de cada token'), true)}
        <text x={X} y={548} textAnchor="middle" fill={T.muted} fontSize="13">{t_('softmax → probabilities of the next token', 'softmax → probabilidades del siguiente token')}</text>
      </svg>
    </Figure>
  )
}

/* ------------------------------------------------------------ figure 2: parameter calculator */

type Cfg = { d: number; layers: number; ctx: number; vocab: number }
const PRESETS: { key: string; en: string; es: string; cfg: Cfg }[] = [
  { key: 'lab', en: 'Mini-GPT, in the lab', es: 'Mini-GPT, del laboratorio', cfg: { d: 192, layers: 4, ctx: 128, vocab: 100 } },
  { key: 'gpt2', en: 'GPT-2 small', es: 'GPT-2 small', cfg: { d: 768, layers: 12, ctx: 1024, vocab: 50257 } },
  { key: 'xl', en: 'GPT-2 XL', es: 'GPT-2 XL', cfg: { d: 1600, layers: 48, ctx: 1024, vocab: 50257 } },
]

function count({ d, layers, ctx, vocab }: Cfg) {
  const tokens = vocab * d, positions = ctx * d
  const attention = layers * (4 * d * d + 4 * d), mlp = layers * (8 * d * d + 5 * d), norms = layers * 4 * d + 2 * d
  return { tokens, positions, attention, mlp, norms, total: tokens + positions + attention + mlp + norms }
}
const big = (n: number) => n.toLocaleString('en-US')
const short = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} k` : String(n))

function ParamFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [cfg, setCfg] = useState<Cfg>(PRESETS[0].cfg)
  const c = count(cfg)
  const parts: [string, number, string][] = [
    [t_('Token embeddings', 'Embeddings de tokens'), c.tokens, 'var(--c1)'],
    [t_('Positions', 'Posiciones'), c.positions, 'var(--c7)'],
    [t_('Attention', 'Atención'), c.attention, 'var(--c2)'],
    [t_('MLP', 'MLP'), c.mlp, 'var(--c3)'],
    [t_('Norms', 'Normalizaciones'), c.norms, 'var(--c4)'],
  ]
  const bytes = c.total * 4
  const set = (k: keyof Cfg) => (v: number) => setCfg((x) => ({ ...x, [k]: Math.round(v) }))
  return (
    <Figure caption={t_(
      'Weights of a GPT-style transformer with an output layer tied to the embedding table, as in the lab. The bar splits them by part.',
      'Pesos de un transformer al estilo GPT con la capa de salida atada a la tabla de embeddings, como en el laboratorio. La barra los divide por parte.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Presets', 'Preajustes')}>
          {PRESETS.map((p) => <button key={p.key} className={JSON.stringify(p.cfg) === JSON.stringify(cfg) ? 'on' : ''} onClick={() => setCfg(p.cfg)}>{t_(p.en, p.es)}</button>)}
        </div>
      </div>
      <div className="lfig-controls">
        <LogSlider label={t_('Model width d', 'Ancho del modelo d')} value={cfg.d} lo={16} hi={2048} onChange={set('d')} digits={0} />
        <Slider label={t_('Blocks', 'Bloques')} value={cfg.layers} min={1} max={48} step={1} onChange={set('layers')} />
      </div>
      <div className="lfig-controls">
        <LogSlider label={t_('Context', 'Contexto')} value={cfg.ctx} lo={16} hi={4096} onChange={set('ctx')} digits={0} />
        <LogSlider label={t_('Vocabulary', 'Vocabulario')} value={cfg.vocab} lo={10} hi={100000} onChange={set('vocab')} digits={0} />
      </div>
      <div className="param-bar" role="img" aria-label={t_('Share of the weights by part', 'Parte de los pesos por componente')}>
        {parts.map(([n, v, color]) => <i key={n} title={`${n}: ${big(v)}`} style={{ flexGrow: v, background: color }} />)}
      </div>
      <div className="lfig-legend">
        {parts.map(([n, v, color]) => <span key={n}><i style={{ background: color }} />{n} {Math.round((100 * v) / c.total)}%</span>)}
      </div>
      <Readout items={[
        [t_('Weights', 'Pesos'), big(c.total)],
        [t_('Memory at 4 bytes each', 'Memoria a 4 bytes cada uno'), bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`],
        [t_('Attention scores per head and layer', 'Calificaciones de atención por cabeza y capa'), short(cfg.ctx * cfg.ctx)],
      ]} />
    </Figure>
  )
}
