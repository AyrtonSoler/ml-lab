import { useMemo, useState } from 'react'
import { col } from '../../theme'
import { Figure, Slider, mulberry32 } from '../figure'
import { tr, useLearnLang } from '../lang'

export function Splits() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        A model's score on the data it trained on says little about how it will do on new data. To get an honest score
        you hide part of the data during training and only use it for checking.
      </p>

      <h2>Why the training score lies</h2>
      <p>
        During training, every parameter moves to fit the training rows better. A flexible enough model can fit them
        almost perfectly, including their noise and their odd cases, and then score close to 100% on them. That number
        measures memory as much as understanding. The only way to find out whether the model learned something general
        is to ask it about rows it has never seen.
      </p>

      <h2>Three sets, three jobs</h2>
      <table className="ltable">
        <thead><tr><th>Set</th><th>What it is for</th><th>How often you look at it</th></tr></thead>
        <tbody>
          <tr><td>Training</td><td>The model fits its parameters to these rows.</td><td>All the time</td></tr>
          <tr><td>Validation</td><td>You compare settings on it: which learning rate, how many layers, when to stop training.</td><td>After every run</td></tr>
          <tr><td>Test</td><td>The final score, reported once at the end.</td><td>Once</td></tr>
        </tbody>
      </table>
      <p>
        Why not use the validation set for the final score too? Because you made choices based on it. If you try 50
        settings and keep the one with the best validation score, part of that score is luck that happened to suit
        this particular set. The test set has not influenced any choice, so its score stays honest. If you look at it,
        change something, and look again, it slowly turns into a second validation set.
      </p>
      <p>
        A common split is 70% training, 15% validation and 15% test. With tens of thousands of rows, a smaller share for
        validation and test is enough. With a few hundred, every split is small and noisy, and cross-validation, which
        rotates the held-out part, gives a steadier number.
      </p>

      <h2>Shuffle, but keep the proportions</h2>
      <p>
        The rows are shuffled before they are split, so that each set looks like the whole. With a rare class, chance
        alone can still leave a set with almost none of it.
      </p>

      <SplitFigure />

      <p>
        Without stratification, shuffle a few times and the test set sometimes ends up with one or two rare examples, or
        none. A test score from that set says nothing about the rare class, which is often the one you care about.
        <em> Stratified</em> splitting shuffles each class on its own and gives every set the same share of each.
      </p>

      <h2>Mistakes that leak the answer</h2>
      <ul>
        <li><b>Preparing the data with all the rows.</b> If you compute the mean for scaling, or the median for filling
          empty cells, over the whole table, the test rows have influenced training. Compute them on the training set
          and apply them to the others. The lab does it this way.</li>
        <li><b>The same thing in two sets.</b> Several photos of one person, or several visits of one patient, should
          all go to the same set. Otherwise the model can recognize the person instead of learning the task.</li>
        <li><b>Time series split at random.</b> If the rows have an order in time, training must use the past and
          testing the future. A random split lets the model peek at tomorrow to predict today.</li>
      </ul>

      <h2>In the lab</h2>
      <p>
        The Prepare tab on the <a href="#/data">Data</a> page shows the split before you train: how many rows land in
        each set and the share of each class. Training pages report validation and test scores separately, and the
        sequence models split series by time.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La calificación de un modelo con los datos con los que entrenó dice poco de cómo le irá con datos nuevos. Para
        tener una calificación honesta se esconde una parte de los datos durante el entrenamiento y se usa solo para
        revisar.
      </p>

      <h2>Por qué miente la calificación de entrenamiento</h2>
      <p>
        Durante el entrenamiento, cada parámetro se mueve para ajustarse mejor a las filas de entrenamiento. Un modelo
        lo bastante flexible puede ajustarlas casi a la perfección, con su ruido y sus casos raros incluidos, y sacar
        cerca del 100% con ellas. Ese número mide memoria tanto como comprensión. La única forma de saber si el modelo
        aprendió algo general es preguntarle por filas que nunca ha visto.
      </p>

      <h2>Tres conjuntos, tres trabajos</h2>
      <table className="ltable">
        <thead><tr><th>Conjunto</th><th>Para qué sirve</th><th>Cada cuánto lo miras</th></tr></thead>
        <tbody>
          <tr><td>Entrenamiento</td><td>El modelo ajusta sus parámetros a estas filas.</td><td>Todo el tiempo</td></tr>
          <tr><td>Validación</td><td>Ahí comparas configuraciones: qué tasa de aprendizaje, cuántas capas, cuándo parar de entrenar.</td><td>Después de cada corrida</td></tr>
          <tr><td>Prueba</td><td>La calificación final, que se reporta una vez al final.</td><td>Una vez</td></tr>
        </tbody>
      </table>
      <p>
        ¿Por qué no usar también la validación para la calificación final? Porque tomaste decisiones con ella. Si pruebas
        50 configuraciones y te quedas con la de mejor validación, parte de esa calificación es suerte que le acomodó a
        ese conjunto en particular. El conjunto de prueba no influyó en ninguna decisión, así que su calificación sigue
        siendo honesta. Si lo miras, cambias algo y lo vuelves a mirar, poco a poco se convierte en una segunda
        validación.
      </p>
      <p>
        Una división común es 70% entrenamiento, 15% validación y 15% prueba. Con decenas de miles de filas basta una
        parte más chica para validación y prueba. Con unos cientos, cada conjunto es chico y ruidoso, y la validación
        cruzada, que va rotando la parte apartada, da un número más estable.
      </p>

      <h2>Revolver, pero mantener las proporciones</h2>
      <p>
        Las filas se revuelven antes de dividirlas, para que cada conjunto se parezca al total. Con una clase poco común,
        el puro azar todavía puede dejar un conjunto casi sin ella.
      </p>

      <SplitFigure />

      <p>
        Sin estratificar, revuelve unas cuantas veces y el conjunto de prueba a veces se queda con uno o dos ejemplos de
        la clase rara, o con ninguno. Una calificación con ese conjunto no dice nada de la clase rara, que muchas veces
        es la que te importa. La división <em>estratificada</em> revuelve cada clase por separado y le da a cada conjunto
        la misma proporción de cada una.
      </p>

      <h2>Errores que filtran la respuesta</h2>
      <ul>
        <li><b>Preparar los datos con todas las filas.</b> Si calculas la media para escalar, o la mediana para llenar
          celdas vacías, con toda la tabla, las filas de prueba influyeron en el entrenamiento. Calcúlalas con el
          conjunto de entrenamiento y aplícalas a los demás. El laboratorio lo hace así.</li>
        <li><b>Lo mismo en dos conjuntos.</b> Varias fotos de una persona, o varias visitas de un paciente, deben ir al
          mismo conjunto. Si no, el modelo puede reconocer a la persona en vez de aprender la tarea.</li>
        <li><b>Series de tiempo divididas al azar.</b> Si las filas tienen un orden en el tiempo, el entrenamiento debe
          usar el pasado y la prueba el futuro. Una división al azar deja que el modelo se asome a mañana para predecir
          hoy.</li>
      </ul>

      <h2>En el laboratorio</h2>
      <p>
        La pestaña Prepare de la página <a href="#/data">Data</a> muestra la división antes de entrenar: cuántas filas
        caen en cada conjunto y la proporción de cada clase. Las páginas de entrenamiento reportan por separado la
        validación y la prueba, y los modelos de secuencias dividen las series por tiempo.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: a rare class across the splits */

const N = 100
const RARE = 10

function SplitFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [val, setVal] = useState(15)
  const [test, setTest] = useState(15)
  const [strat, setStrat] = useState(false)
  const [seed, setSeed] = useState(3)

  const sets = useMemo(() => {
    const r = mulberry32(seed)
    const shuffle = (a: number[]) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]] } return a }
    const rows = Array.from({ length: N }, (_, i) => (i < RARE ? 1 : 0))
    const nTest = Math.round((N * test) / 100), nVal = Math.round((N * val) / 100)
    if (!strat) {
      const s = shuffle([...rows])
      return [s.slice(nTest + nVal), s.slice(nTest, nTest + nVal), s.slice(0, nTest)]
    }
    const out: number[][] = [[], [], []]
    for (const c of [0, 1]) {
      const rs = shuffle(rows.filter((x) => x === c))
      const t = Math.round((rs.length * test) / 100), v = Math.round((rs.length * val) / 100)
      out[2].push(...rs.slice(0, t)); out[1].push(...rs.slice(t, t + v)); out[0].push(...rs.slice(t + v))
    }
    return out.map((s) => shuffle(s))
  }, [val, test, strat, seed])

  const names = [t_('Training', 'Entrenamiento'), t_('Validation', 'Validación'), t_('Test', 'Prueba')]
  return (
    <Figure caption={t_(
      `${N} rows, of which ${RARE} belong to a rare class (orange). Press Shuffle again a few times with stratification off and watch how many rare rows reach the test set. Then turn it on.`,
      `${N} filas, de las cuales ${RARE} son de una clase poco común (naranja). Presiona Revolver otra vez varias veces sin estratificar y mira cuántas filas raras llegan a la prueba. Luego actívalo.`)}>
      <div className="lfig-controls">
        <Slider label={t_('Validation', 'Validación')} value={val} min={5} max={30} step={5} onChange={setVal} show={(v) => `${v}%`} />
        <Slider label={t_('Test', 'Prueba')} value={test} min={5} max={30} step={5} onChange={setTest} show={(v) => `${v}%`} />
      </div>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('How to split', 'Cómo dividir')}>
          <button className={!strat ? 'on' : ''} onClick={() => setStrat(false)}>{t_('Plain shuffle', 'Revolver sin más')}</button>
          <button className={strat ? 'on' : ''} onClick={() => setStrat(true)}>{t_('Stratified', 'Estratificada')}</button>
        </div>
        <button onClick={() => setSeed((s) => s + 1)}>{t_('Shuffle again', 'Revolver otra vez')}</button>
      </div>
      <div className="split-fig">
        {sets.map((s, k) => {
          const rare = s.filter((x) => x === 1).length
          return (
            <div key={k} className="split-col" style={{ flexGrow: s.length }}>
              <h4>{names[k]} <span className="muted">{s.length} {t_('rows', 'filas')}</span></h4>
              <div className="split-cells">
                {s.map((x, i) => <span key={i} style={{ background: col(x ? 'c2' : 'c1'), opacity: x ? 1 : 0.55 }} />)}
              </div>
              <p className={rare === 0 ? 'warn-text' : 'muted'}>{t_(`${rare} rare (${s.length ? Math.round((100 * rare) / s.length) : 0}%)`, `${rare} raras (${s.length ? Math.round((100 * rare) / s.length) : 0}%)`)}</p>
            </div>
          )
        })}
      </div>
    </Figure>
  )
}
