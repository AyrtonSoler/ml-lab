import { useRef, useState } from 'react'
import { Figure } from '../figure'
import { tr, useLearnLang } from '../lang'

export function DataFeatures() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const IRIS = [
  [5.1, 3.5, 1.4, 0.2, 'setosa'], [6.4, 3.2, 4.5, 1.5, 'versicolor'], [6.3, 3.3, 6.0, 2.5, 'virginica'],
] as const

function IrisTable({ head, label }: { head: string[]; label: string }) {
  return (
    <table className="ltable">
      <thead><tr>{head.map((h, i) => <th key={h} className={i === 4 ? 'label-col' : ''}>{h}</th>)}</tr></thead>
      <tbody>
        {IRIS.map((r, i) => (
          <tr key={i}>{r.map((v, j) => <td key={j} className={j === 4 ? 'label-col' : ''}>{v}</td>)}</tr>
        ))}
      </tbody>
      <caption>{label}</caption>
    </table>
  )
}

function TextEn() {
  return (
    <>
      <p className="lead">
        Almost every dataset in machine learning is a table. Each row is one example, each column is one thing you
        know about it, and one column, when there is one, holds the answer you want the model to give.
      </p>

      <h2>Rows, features and the label</h2>
      <IrisTable head={['sepal length', 'sepal width', 'petal length', 'petal width', 'species']}
        label="Three rows of the Iris table. The first four columns are features; the last one is the label." />
      <p>
        The columns the model reads are its <em>features</em> (also called inputs or variables). The column it has to
        predict is the <em>label</em> or <em>target</em>. In Iris the features are four flower measurements and the
        label is the species. A trained model gets the four numbers of a flower it has never seen and answers with a
        species.
      </p>
      <p>
        The kind of label decides the kind of task. A label from a fixed set of categories makes a classification
        problem. A label that is a number on a continuous scale makes a regression problem. Some datasets have no label
        at all, and then the model can only look for structure, such as groups of similar rows.
      </p>

      <h2>Everything becomes numbers</h2>
      <p>
        Models only do arithmetic, so every feature has to end up as numbers. Measurements already are. Other kinds
        of data need a translation:
      </p>
      <ul>
        <li><b>Categories</b> such as a color or a city become several columns of 0s and 1s, one per value. This is
          called one-hot encoding. Numbering them 1, 2, 3 instead would tell the model that city 3 is somehow bigger
          than city 1.</li>
        <li><b>Images</b> become one number per pixel, as in the figure below.</li>
        <li><b>Text</b> becomes one number per character or per word, taken from a fixed list of all the characters or
          words the model knows.</li>
      </ul>

      <PixelFigure />

      <p>
        Seen this way, a picture of a digit is just a row with 64 columns, and a dataset of digits is a table with
        64 features and a label from 0 to 9. A model that only reads that row has no idea which pixels are neighbors.
        Convolutional networks add that knowledge back, which is a big part of why they do well on images.
      </p>

      <h2>Problems to look for before training</h2>
      <ul>
        <li><b>Missing values.</b> Empty cells have to be filled (with the median, for example) or the rows dropped.
          Either choice changes the data, so it is worth knowing how many there are.</li>
        <li><b>Very different scales.</b> If one column is in meters and another in millimeters, many models pay
          more attention to the big numbers. Scaling every column to a similar range fixes that.</li>
        <li><b>Leakage.</b> A feature that gives away the answer makes a model look perfect in testing and fail in
          real use. A column like “date the patient was discharged” predicts recovery very well, because it only
          exists after the fact.</li>
        <li><b>Imbalanced labels.</b> If 95% of the rows are one class, a model that always answers that class is 95%
          right and useless. Look at how many rows each class has.</li>
      </ul>

      <h2>In the lab</h2>
      <p>
        The <a href="#/data">Data</a> page shows each column's type, its histogram and how many cells are empty, and
        lets you choose which column is the target. The Relations tab plots two features against each other, which is
        often enough to see whether a problem is easy or hard before training anything.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Casi todos los conjuntos de datos en machine learning son una tabla. Cada fila es un ejemplo, cada columna es
        algo que sabes de él, y una columna, cuando la hay, tiene la respuesta que quieres que dé el modelo.
      </p>

      <h2>Filas, variables y etiqueta</h2>
      <IrisTable head={['largo del sépalo', 'ancho del sépalo', 'largo del pétalo', 'ancho del pétalo', 'especie']}
        label="Tres filas de la tabla Iris. Las primeras cuatro columnas son variables; la última es la etiqueta." />
      <p>
        Las columnas que lee el modelo son sus <em>variables</em> (features, también llamadas entradas). La columna que
        tiene que predecir es la <em>etiqueta</em> u <em>objetivo</em> (label o target). En Iris las variables son cuatro
        medidas de la flor y la etiqueta es la especie. Un modelo entrenado recibe los cuatro números de una flor que
        nunca vio y responde con una especie.
      </p>
      <p>
        El tipo de etiqueta decide el tipo de tarea. Una etiqueta que sale de un conjunto fijo de categorías da un
        problema de clasificación. Una etiqueta que es un número en una escala continua da un problema de regresión.
        Algunos conjuntos de datos no tienen etiqueta, y entonces el modelo solo puede buscar estructura, como grupos
        de filas parecidas.
      </p>

      <h2>Todo se vuelve números</h2>
      <p>
        Los modelos solo hacen aritmética, así que cada variable tiene que terminar siendo números. Las medidas ya lo
        son. Otros tipos de datos necesitan una traducción:
      </p>
      <ul>
        <li><b>Categorías</b>, como un color o una ciudad, se vuelven varias columnas de ceros y unos, una por valor.
          Esto se llama one-hot. Numerarlas 1, 2, 3 le diría al modelo que la ciudad 3 es de algún modo mayor que la
          ciudad 1.</li>
        <li><b>Imágenes</b>: un número por pixel, como en la figura de abajo.</li>
        <li><b>Texto</b>: un número por carácter o por palabra, tomado de una lista fija con todos los caracteres o
          palabras que conoce el modelo.</li>
      </ul>

      <PixelFigure />

      <p>
        Visto así, la imagen de un dígito es solo una fila con 64 columnas, y un conjunto de dígitos es una tabla con 64
        variables y una etiqueta del 0 al 9. Un modelo que solo lee esa fila no sabe qué pixeles son vecinos. Las redes
        convolucionales le devuelven ese conocimiento, y eso explica buena parte de por qué funcionan bien con
        imágenes.
      </p>

      <h2>Problemas que conviene buscar antes de entrenar</h2>
      <ul>
        <li><b>Valores faltantes.</b> Las celdas vacías hay que llenarlas (con la mediana, por ejemplo) o quitar esas
          filas. Cualquiera de las dos opciones cambia los datos, así que vale la pena saber cuántas hay.</li>
        <li><b>Escalas muy distintas.</b> Si una columna está en metros y otra en milímetros, muchos modelos le hacen más
          caso a los números grandes. Escalar cada columna a un rango parecido lo arregla.</li>
        <li><b>Fugas de información.</b> Una variable que delata la respuesta hace que el modelo se vea perfecto en las
          pruebas y falle en el uso real. Una columna como “fecha de alta del paciente” predice muy bien la
          recuperación, porque solo existe después de que pasó.</li>
        <li><b>Etiquetas desbalanceadas.</b> Si el 95% de las filas son de una clase, un modelo que siempre contesta esa
          clase acierta el 95% y no sirve para nada. Revisa cuántas filas tiene cada clase.</li>
      </ul>

      <h2>En el laboratorio</h2>
      <p>
        La página <a href="#/data">Data</a> muestra el tipo de cada columna, su histograma y cuántas celdas están vacías,
        y te deja elegir qué columna es el objetivo. La pestaña Relations grafica dos variables una contra otra, y muchas
        veces eso basta para ver si un problema es fácil o difícil antes de entrenar nada.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: an image is a row of numbers */

const THREE = [
  0, 0, 7, 15, 16, 12, 1, 0,
  0, 0, 13, 8, 4, 15, 6, 0,
  0, 0, 0, 0, 2, 15, 4, 0,
  0, 0, 0, 9, 16, 10, 0, 0,
  0, 0, 0, 1, 8, 15, 5, 0,
  0, 0, 0, 0, 0, 9, 12, 0,
  0, 0, 8, 4, 5, 14, 9, 0,
  0, 0, 9, 16, 16, 10, 1, 0,
]
const shade = (v: number) => { const g = Math.round(255 * (1 - v / 16)); return `rgb(${g},${g},${g})` }

function PixelFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [px, setPx] = useState<number[]>(THREE)
  const [hover, setHover] = useState<number | null>(null)
  const painting = useRef<number | null>(null)

  const paint = (i: number) => {
    if (painting.current === null) return
    setPx((p) => (p[i] === painting.current ? p : p.map((v, k) => (k === i ? painting.current! : v))))
  }

  return (
    <Figure caption={t_(
      'Click or drag on the image to paint, and click a dark pixel to erase it. The middle shows the same image as numbers from 0 (white) to 16 (black). The strip at the bottom is how a simple model receives it: one row of 64 features.',
      'Haz clic o arrastra sobre la imagen para pintar, y haz clic en un pixel oscuro para borrarlo. En medio está la misma imagen como números del 0 (blanco) al 16 (negro). La tira de abajo es como la recibe un modelo sencillo: una fila de 64 variables.')}>
      <div className="lfig-controls">
        <button onClick={() => setPx(THREE)}>{t_('Back to the 3', 'Volver al 3')}</button>
        <button onClick={() => setPx(Array(64).fill(0))}>{t_('Blank', 'En blanco')}</button>
      </div>
      <div className="pixel-fig" onPointerUp={() => { painting.current = null }} onPointerLeave={() => { painting.current = null }}>
        <div className="pixel-grid" role="img" aria-label={t_('An 8 by 8 image you can paint', 'Una imagen de 8 por 8 que puedes pintar')}>
          {px.map((v, i) => (
            <span key={i} style={{ background: shade(v) }} className={hover === i ? 'hl' : ''}
              onPointerDown={(e) => { (e.target as Element).releasePointerCapture?.(e.pointerId); painting.current = px[i] > 8 ? 0 : 16; paint(i) }}
              onPointerEnter={() => { setHover(i); paint(i) }} onPointerOut={() => setHover(null)} />
          ))}
        </div>
        <div className="pixel-numbers">
          {px.map((v, i) => <span key={i} className={hover === i ? 'hl' : v ? '' : 'zero'} onPointerEnter={() => setHover(i)} onPointerOut={() => setHover(null)}>{v}</span>)}
        </div>
      </div>
      <div className="pixel-row" aria-hidden>
        {px.map((v, i) => <span key={i} style={{ background: shade(v) }} className={hover === i ? 'hl' : ''}
          onPointerEnter={() => setHover(i)} onPointerOut={() => setHover(null)} />)}
      </div>
      <p className="lfig-note muted">{hover === null
        ? t_('Hover a pixel to find it in all three views.', 'Pasa el mouse sobre un pixel para encontrarlo en las tres vistas.')
        : t_(`Pixel ${hover + 1} of 64: row ${Math.floor(hover / 8) + 1}, column ${(hover % 8) + 1}, value ${px[hover]}.`,
          `Pixel ${hover + 1} de 64: fila ${Math.floor(hover / 8) + 1}, columna ${(hover % 8) + 1}, valor ${px[hover]}.`)}</p>
    </Figure>
  )
}
