import { useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, Plot, Readout, axes, dot } from '../figure'
import { tr, useLearnLang } from '../lang'
import { ACT, type ActName } from '../nn'

export function Activations() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

function TextEn() {
  return (
    <>
      <p className="lead">
        The activation function is the one non-linear step in a neuron. Without it, any number of stacked layers would
        add up to a single linear function, no more capable than one neuron.
      </p>

      <h2>Why a bend is needed</h2>
      <p>
        A layer without an activation multiplies its input by a matrix. Two such layers in a row multiply by two
        matrices, which is the same as multiplying by their product, one matrix. Depth would add nothing. A bend after
        every layer breaks that collapse: each layer can now fold and reshape what the previous one produced, and many
        layers together can build almost any shape.
      </p>

      <ActFigure />

      <h2>The common choices</h2>
      <ul>
        <li><b>Sigmoid</b> squeezes everything into 0 to 1. It is still the right output for a yes/no probability, but
          inside a network it causes trouble: its slope is at most 0.25 and almost zero for large inputs, so gradients
          shrink as they pass through it.</li>
        <li><b>Tanh</b> has the same S shape between −1 and 1, centered on zero, with a slope of 1 in the middle. Better
          than the sigmoid inside a network, with the same flat ends. It is still used inside LSTM and GRU cells.</li>
        <li><b>ReLU</b> keeps positive values and sets negative ones to zero. Its slope is exactly 1 for any positive
          input, so gradients pass through unchanged, and it is very cheap to compute. It made deep networks practical
          and is the default for most of them. Its weakness: a unit whose input is negative for every example outputs
          zero, gets zero gradient, and stops learning for good. That is a <em>dead</em> neuron.</li>
        <li><b>Leaky ReLU</b> keeps a small slope, 0.01, on the negative side, so no unit can die completely.</li>
        <li><b>GELU</b> and <b>SiLU</b> are smooth versions of ReLU that dip slightly below zero. Transformers and many
          recent networks use them; they often train a little better than ReLU, at a small extra cost.</li>
      </ul>
      <p>
        The slope plot on the right is the one that matters for training. During backpropagation the gradient is
        multiplied by this slope at every layer. Where it is near zero, the flat ends of the sigmoid and tanh or the
        negative side of ReLU, little or no learning signal gets through.
      </p>

      <h2>In the lab</h2>
      <p>
        Every dense or convolutional layer in <a href="#/experiment/nets">Neural networks</a> has its own activation,
        and <a href="#/play/2d">2D network</a> lets you switch between tanh, ReLU, leaky ReLU, GELU and sigmoid and see
        how the decision regions change shape. With ReLU the regions have straight edges and corners; with tanh they
        are rounder. The Inside the network tab reports the share of dead units for ReLU layers and of saturated units
        for tanh and sigmoid.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        La función de activación es el único paso no lineal de una neurona. Sin ella, cualquier cantidad de capas
        apiladas se reduciría a una sola función lineal, que no puede más que una neurona.
      </p>

      <h2>Por qué hace falta una curva</h2>
      <p>
        Una capa sin activación multiplica su entrada por una matriz. Dos capas así seguidas multiplican por dos
        matrices, que es lo mismo que multiplicar por su producto, una sola matriz. La profundidad no agregaría nada. Una
        curva después de cada capa rompe ese colapso: cada capa puede doblar y reacomodar lo que produjo la anterior, y
        muchas capas juntas pueden construir casi cualquier forma.
      </p>

      <ActFigure />

      <h2>Las opciones comunes</h2>
      <ul>
        <li><b>Sigmoide</b> aprieta todo entre 0 y 1. Sigue siendo la salida correcta para una probabilidad de sí o no,
          pero dentro de una red da problemas: su pendiente es como mucho 0.25 y casi cero para entradas grandes, así que
          los gradientes se encogen al pasar por ella.</li>
        <li><b>Tanh</b> tiene la misma forma de S entre −1 y 1, centrada en cero, con pendiente 1 en el centro. Mejor que
          la sigmoide dentro de una red, con los mismos extremos planos. Se sigue usando dentro de las celdas LSTM y
          GRU.</li>
        <li><b>ReLU</b> conserva los valores positivos y pone en cero los negativos. Su pendiente es exactamente 1 para
          cualquier entrada positiva, así que los gradientes pasan sin cambio, y es muy barata de calcular. Hizo
          prácticas las redes profundas y es la opción por defecto en la mayoría. Su debilidad: una unidad cuya entrada
          es negativa para todos los ejemplos da cero, recibe gradiente cero y deja de aprender para siempre. Esa es una
          neurona <em>muerta</em>.</li>
        <li><b>Leaky ReLU</b> conserva una pendiente chica, 0.01, del lado negativo, así que ninguna unidad puede morir
          del todo.</li>
        <li><b>GELU</b> y <b>SiLU</b> son versiones suaves de ReLU que bajan un poco por debajo de cero. Los transformers
          y muchas redes recientes las usan; suelen entrenar un poco mejor que ReLU, con un costo extra chico.</li>
      </ul>
      <p>
        La gráfica de la pendiente, a la derecha, es la que importa para entrenar. Durante la retropropagación el
        gradiente se multiplica por esta pendiente en cada capa. Donde es casi cero, en los extremos planos de la
        sigmoide y tanh o en el lado negativo de ReLU, pasa poca o ninguna señal de aprendizaje.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        Cada capa densa o convolucional en <a href="#/experiment/nets">Neural networks</a> tiene su propia activación, y
        <a href="#/play/2d"> 2D network</a> deja cambiar entre tanh, ReLU, leaky ReLU, GELU y sigmoide y ver cómo cambia
        la forma de las regiones de decisión. Con ReLU las regiones tienen bordes rectos y esquinas; con tanh son más
        redondas. La pestaña Inside the network reporta la parte de unidades muertas en las capas ReLU y de unidades
        saturadas en tanh y sigmoide.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure */

const NAMES: [ActName, string][] = [['sigmoid', 'Sigmoid'], ['tanh', 'Tanh'], ['relu', 'ReLU'], ['leaky_relu', 'Leaky ReLU'], ['gelu', 'GELU'], ['silu', 'SiLU']]
const BOX = { x0: 50, x1: 312, y0: 12, y1: 236 }
const XR: [number, number] = [-5, 5]

function ActFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [a, setA] = useState<ActName>('relu')
  const [hx, setHx] = useState<number | null>(null)
  const f = ACT[a]

  const plot = (which: 'f' | 'd') => (ctx: CanvasRenderingContext2D, t: Theme) => {
    const yr: [number, number] = which === 'f' ? [-1.5, 3] : [-0.2, 1.2]
    const { sx, sy } = axes(ctx, t, BOX, XR, yr, 'x', which === 'f' ? t_('output', 'salida') : t_('slope', 'pendiente'))
    ctx.save(); ctx.beginPath(); ctx.rect(BOX.x0, BOX.y0, BOX.x1 - BOX.x0, BOX.y1 - BOX.y0); ctx.clip()
    const curve = (g: (z: number) => number, color: string, w: number) => {
      ctx.beginPath()
      for (let i = 0; i <= 300; i++) { const x = XR[0] + (i / 300) * (XR[1] - XR[0]); const y = g(x); if (i) ctx.lineTo(sx(x), sy(y)); else ctx.moveTo(sx(x), sy(y)) }
      ctx.strokeStyle = color; ctx.lineWidth = w; ctx.stroke()
    }
    for (const [n] of NAMES) if (n !== a) curve(which === 'f' ? ACT[n].f : ACT[n].d, rgb(t.series[0], 0.16), 1.5)
    curve(which === 'f' ? f.f : f.d, rgb(t.series[0]), 2.75)
    if (hx !== null) {
      ctx.beginPath(); ctx.moveTo(sx(hx), BOX.y0); ctx.lineTo(sx(hx), BOX.y1); ctx.strokeStyle = t.muted; ctx.lineWidth = 1; ctx.setLineDash([3, 4]); ctx.stroke(); ctx.setLineDash([])
      dot(ctx, sx(hx), sy(which === 'f' ? f.f(hx) : f.d(hx)), 5, rgb(t.series[1]), t.panel)
    }
    ctx.restore()
  }
  const hover = (px: number) => setHx(Math.max(XR[0], Math.min(XR[1], XR[0] + ((px - BOX.x0) / (BOX.x1 - BOX.x0)) * (XR[1] - XR[0]))))
  const x = hx ?? 1
  const range: Record<ActName, string> = {
    sigmoid: '0 … 1', tanh: '−1 … 1', relu: '0 … ∞', leaky_relu: '−∞ … ∞', gelu: '≈ −0.17 … ∞', silu: '≈ −0.28 … ∞',
  }

  return (
    <Figure wide caption={t_(
      'Left: the activation itself, with the other five in the background for comparison. Right: its slope, the factor that multiplies the gradient passing back through it. Move the pointer over either plot to read values.',
      'Izquierda: la activación, con las otras cinco al fondo para comparar. Derecha: su pendiente, el factor que multiplica al gradiente que pasa de regreso por ella. Pasa el puntero sobre cualquiera de las dos gráficas para leer valores.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Activation', 'Activación')}>
          {NAMES.map(([n, label]) => <button key={n} className={a === n ? 'on' : ''} onClick={() => setA(n)}>{n === 'sigmoid' ? t_('Sigmoid', 'Sigmoide') : label}</button>)}
        </div>
      </div>
      <div className="lfig-row">
        <Plot w={324} h={270} draw={plot('f')} deps={[a, hx, lang]} label={t_('The activation function', 'La función de activación')}
          onPointer={(px) => hover(px)} onLeave={() => setHx(null)} />
        <Plot w={324} h={270} draw={plot('d')} deps={[a, hx, lang]} label={t_('Its slope', 'Su pendiente')}
          onPointer={(px) => hover(px)} onLeave={() => setHx(null)} />
      </div>
      <Readout items={[
        [t_('Output range', 'Rango de salida'), range[a]],
        [t_('Slope at 0', 'Pendiente en 0'), f.d(0).toFixed(3)],
        [t_(`At x = ${x.toFixed(1)}`, `En x = ${x.toFixed(1)}`), t_(`output ${f.f(x).toFixed(3)}, slope ${f.d(x).toFixed(3)}`, `salida ${f.f(x).toFixed(3)}, pendiente ${f.d(x).toFixed(3)}`)],
      ]} />
    </Figure>
  )
}
