import { useMemo, useState } from 'react'
import { type Theme } from '../../theme'
import { Figure, Plot, Readout, Slider } from '../figure'
import { tr, useLearnLang } from '../lang'
import { Net, accuracyNet, useTrainer } from '../nn'
import { PLANE, drawPoints, drawRegions, frame, makeData } from '../plane'

export function Regularization() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const L2 = () => (
  <math display="block">
    <msub><mi>L</mi><mtext>total</mtext></msub><mo>=</mo><msub><mi>L</mi><mtext>data</mtext></msub><mo>+</mo>
    <mfrac><mi>λ</mi><mn>2</mn></mfrac><munder><mo>∑</mo><mi>i</mi></munder><msubsup><mi>w</mi><mi>i</mi><mn>2</mn></msubsup>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        A network with thousands of weights can memorize a small training set, noise included. Regularization makes that
        harder, so the network has to find patterns that also hold on new data.
      </p>

      <h2>Weight decay</h2>
      <p>
        Weight decay adds a penalty on the size of the weights to the loss, so the network pays for every large weight
        it uses:
      </p>
      <L2 />
      <p>
        The effect on each training step is to shrink every weight a little toward zero, hence the name. A network with
        small weights changes its output gently as the input moves, so it can't bend sharply around single noisy
        points. The strength <i>λ</i> sets the balance: too little and nothing changes, too much and the network can't
        fit the real pattern either. This is the same idea as ridge regression in linear models; another name for it is
        L2 regularization. An L1 penalty, on the absolute values instead of the squares, pushes many weights to exactly
        zero.
      </p>

      <h2>Dropout</h2>
      <p>
        Dropout turns off a random share of the units in a layer, a different set for every training step. With
        dropout of 0.3, each unit is missing 30% of the time, so no unit can rely on one particular other unit being
        there. The network has to spread what it learns over many units, which makes it more robust and less prone to
        memorizing. At prediction time all units are on, with their outputs scaled so the totals match what the next
        layer saw during training.
      </p>

      <RegFigure />

      <p>
        The figure trains the same network on just 40 noisy points. With no regularization it reaches 100% on them and
        draws islands around individual points; the score on 400 new points stays lower. Add weight decay or dropout
        and train again: the boundary gets smoother, training accuracy drops a little below 100%, and validation
        accuracy goes up by a few points. Push weight decay to the top, 12, and both scores fall: now the network
        underfits.
      </p>

      <h2>Other ways to regularize</h2>
      <ul>
        <li><b>More data</b> is the most reliable fix for overfitting, when it is available.</li>
        <li><b>Data augmentation</b> creates new training examples from existing ones: flipped or shifted images, for
          example. The network sees more variety without new labels.</li>
        <li><b>Early stopping</b> stops training when the validation score stops improving, before the network has time
          to memorize.</li>
        <li><b>A smaller network</b> has less capacity to memorize in the first place.</li>
      </ul>

      <h2>In the lab</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> has weight decay and an L1 penalty under the training settings,
        Dropout as a layer you can insert anywhere, augmentation for image datasets, and early stopping. Compare the
        gap between the training and validation curves with and without them.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Una red con miles de pesos puede memorizar un conjunto de entrenamiento chico, con todo y ruido. La
        regularización lo hace más difícil, así que la red tiene que encontrar patrones que también se cumplan con datos
        nuevos.
      </p>

      <h2>Weight decay</h2>
      <p>
        El weight decay suma a la pérdida una penalización por el tamaño de los pesos, así que la red paga por cada peso
        grande que usa:
      </p>
      <L2 />
      <p>
        El efecto en cada paso de entrenamiento es encoger un poco cada peso hacia cero, de ahí el nombre (decaimiento de
        pesos). Una red con pesos chicos cambia su salida con suavidad cuando la entrada se mueve, así que no puede
        doblarse bruscamente alrededor de puntos sueltos con ruido. La fuerza <i>λ</i> define el equilibrio: muy poca y
        no cambia nada, demasiada y la red tampoco puede ajustar el patrón real. Es la misma idea que la regresión ridge
        en modelos lineales; también se le llama regularización L2. Una penalización L1, sobre los valores absolutos en
        vez de los cuadrados, empuja muchos pesos a exactamente cero.
      </p>

      <h2>Dropout</h2>
      <p>
        El dropout apaga una parte al azar de las unidades de una capa, un grupo distinto en cada paso de entrenamiento.
        Con dropout de 0.3, cada unidad falta el 30% de las veces, así que ninguna unidad puede depender de que otra en
        particular esté ahí. La red tiene que repartir lo que aprende entre muchas unidades, lo que la hace más robusta y
        menos propensa a memorizar. Al predecir todas las unidades están encendidas, con sus salidas escaladas para que
        los totales coincidan con lo que la siguiente capa vio durante el entrenamiento.
      </p>

      <RegFigure />

      <p>
        La figura entrena la misma red con solo 40 puntos con ruido. Sin regularización llega a 100% con ellos y dibuja
        islas alrededor de puntos sueltos; la calificación con 400 puntos nuevos se queda más baja. Agrega weight decay o
        dropout y vuelve a entrenar: la frontera se suaviza, la exactitud de entrenamiento baja un poco de 100% y la de
        validación sube unos cuantos puntos. Lleva el weight decay al máximo, 12, y las dos calificaciones bajan: ahora la
        red subajusta.
      </p>

      <h2>Otras formas de regularizar</h2>
      <ul>
        <li><b>Más datos</b> es la solución más confiable contra el sobreajuste, cuando se pueden conseguir.</li>
        <li><b>El aumento de datos</b> crea ejemplos nuevos a partir de los que hay: imágenes volteadas o desplazadas,
          por ejemplo. La red ve más variedad sin etiquetas nuevas.</li>
        <li><b>La parada temprana</b> detiene el entrenamiento cuando la calificación de validación deja de mejorar,
          antes de que la red tenga tiempo de memorizar.</li>
        <li><b>Una red más chica</b> tiene menos capacidad para memorizar desde el principio.</li>
      </ul>

      <h2>En el laboratorio</h2>
      <p>
        <a href="#/experiment/nets">Neural networks</a> tiene weight decay y una penalización L1 en los ajustes de
        entrenamiento, Dropout como una capa que puedes insertar donde quieras, aumento de datos para conjuntos de
        imágenes, y parada temprana. Compara la distancia entre las curvas de entrenamiento y validación con y sin ellos.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const WD = [0, 0.5, 1, 2, 4, 8, 12]

function RegFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [wdIdx, setWdIdx] = useState(0)
  const wd = WD[wdIdx]
  const [drop, setDrop] = useState(0)
  const { train, val } = useMemo(() => ({ train: makeData('moons', 40, 11, 3), val: makeData('moons', 400, 911, 3) }), [])
  const tr_ = useTrainer(() => new Net([2, 32, 32, 2], 'relu', 5), train, { lr: 0.02, optimizer: 'adam', weightDecay: wd, dropout: drop }, [wd, drop], 20, 1500)
  const net = tr_.net
  const accT = accuracyNet(net, train), accV = useMemo(() => accuracyNet(net, val), [net, val, tr_.step]) // eslint-disable-line react-hooks/exhaustive-deps

  const draw = (ctx: CanvasRenderingContext2D, t: Theme) => {
    drawRegions(ctx, t, (x, y) => net.predict([x, y]), 6)
    drawPoints(ctx, t, val, true, 2.5)
    drawPoints(ctx, t, train, false, 5)
    frame(ctx, t)
  }

  return (
    <Figure caption={t_(
      'A network with two layers of 32 ReLU units, trained in your browser on the 40 large dots. The small rings are 400 more points from the same source, used only to measure validation accuracy. Changing a setting starts training over.',
      'Una red con dos capas de 32 unidades ReLU, entrenada en tu navegador con los 40 puntos grandes. Los anillos chicos son 400 puntos más de la misma fuente, que solo se usan para medir la exactitud de validación. Cambiar un ajuste vuelve a empezar el entrenamiento.')}>
      <div className="lfig-controls">
        <Slider label={t_('Weight decay', 'Weight decay')} value={wdIdx} min={0} max={WD.length - 1} step={1} onChange={setWdIdx} show={(i) => String(WD[i])} />
        <Slider label="Dropout" value={drop} min={0} max={0.5} step={0.1} onChange={setDrop} show={(v) => v.toFixed(1)} />
      </div>
      <div className="lfig-controls">
        <button className="primary" onClick={() => tr_.setRunning((r) => !r)}>{tr_.running ? t_('Pause', 'Pausa') : t_('Train', 'Entrenar')}</button>
        <button onClick={() => { tr_.setRunning(false); tr_.reset() }}>{t_('Start over', 'Empezar de nuevo')}</button>
      </div>
      <Plot w={PLANE.w} h={PLANE.h} draw={draw} deps={[tr_.step, net, lang]} label={t_('A small network fitted to 40 noisy points', 'Una red chica ajustada a 40 puntos con ruido')} />
      <Readout items={[
        [t_('Training steps', 'Pasos de entrenamiento'), `${tr_.step} / 1500`],
        [t_('Training accuracy', 'Exactitud en entrenamiento'), `${Math.round(accT * 100)}%`],
        [t_('Validation accuracy', 'Exactitud en validación'), `${Math.round(accV * 100)}%`],
        [t_('Size of the weights', 'Tamaño de los pesos'), net.weightNorm().toFixed(1)],
      ]} />
    </Figure>
  )
}
