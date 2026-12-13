import { useMemo, useState } from 'react'
import { rgb, type Theme } from '../../theme'
import { Figure, LogSlider, Plot, Readout, dot, gauss, mulberry32 } from '../figure'
import { AE, VAE, clusterData, useSteps, type Pt } from '../gen'
import { tr, useLearnLang } from '../lang'

export function Vae() {
  return useLearnLang() === 'es' ? <TextEs /> : <TextEn />
}

const Reparam = () => (
  <math display="block">
    <mi>z</mi><mo>=</mo><mi>μ</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>+</mo><mi>σ</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>·</mo><mi>ε</mi>
    <mo>,</mo><mspace width="1em" /><mi>ε</mi><mo>∼</mo><mi mathvariant="script">N</mi><mo>(</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>)</mo>
  </math>
)
const Loss = () => (
  <math display="block">
    <mtext>loss</mtext><mo>=</mo><mtext>reconstruction error</mtext><mo>+</mo><mi>β</mi><mo>·</mo>
    <mfrac><mn>1</mn><mn>2</mn></mfrac><mo>(</mo><msup><mi>μ</mi><mn>2</mn></msup><mo>+</mo><msup><mi>σ</mi><mn>2</mn></msup><mo>−</mo><mn>1</mn><mo>−</mo><mi>ln</mi><msup><mi>σ</mi><mn>2</mn></msup><mo>)</mo>
  </math>
)

function TextEn() {
  return (
    <>
      <p className="lead">
        A variational autoencoder, or VAE, is an autoencoder whose codes you can draw at random. Pick a code from a
        simple bell curve, decode it, and the result should look like the data.
      </p>

      <h2>The trouble with a plain code</h2>
      <p>
        A plain autoencoder puts each input wherever it likes in the code space. Inputs of one kind end up in a tight
        bunch, with empty space between bunches, and nothing says which codes are in use. A code picked at random often
        falls in that empty space and decodes to something unlike any input.
      </p>

      <h2>Codes as small clouds</h2>
      <p>
        A VAE changes two things. First, the encoder gives a mean <i>μ</i> and a spread <i>σ</i> instead of a single
        point, and the code is drawn from that range:
      </p>
      <Reparam />
      <p>
        Writing the draw this way, as a fixed formula plus outside noise <i>ε</i>, lets the gradient pass through
        <i> μ</i> and <i>σ</i>. It is called the reparameterization trick. Because the decoder sees a slightly different
        code each time, nearby codes have to decode to similar outputs. Second, the loss adds a term, the KL divergence,
        that pulls every input's small cloud toward a bell curve with mean 0 and spread 1:
      </p>
      <Loss />
      <p>
        Together they push the bunches to grow and fill the bell curve. To make something new, draw a code from that
        same bell curve and decode it.
      </p>

      <VaeFigure />

      <p>
        Train both and compare. The plain autoencoder packs each group into a tight knot, and about half of the
        random codes fall between the knots and decode to points between the groups. The VAE spreads each group out and
        gives every code its own spread σ, so less of the bell curve is left empty: with β = 1 only about 3 in 10
        samples land between groups. With one number for the code some always
        will, because the path from one group to the next has to go somewhere.
      </p>
      <p>
        β sets the trade. Raise it and the samples land better, but the copies drift toward the middle of their group and
        the reconstruction error grows, from 0.0013 at β = 0.1 to 0.0100 at 4. On images that drift shows up as blur,
        the usual weakness of VAEs. Most image generators today are diffusion models, which work differently, but many
        of them still use a VAE to compress images before the main model sees them.
      </p>

      <h2>In the lab</h2>
      <p>
        In <a href="#/play/latent">Latent space</a>, choose Variational (VAE). The weight β of the KL term is under More
        settings. The Progress tab plots the reconstruction error next to “Tidiness of the map (KL)”. Once training ends,
        move the mouse over the map, between the groups too, and see what each point decodes to.
      </p>
    </>
  )
}

function TextEs() {
  return (
    <>
      <p className="lead">
        Un autoencoder variacional, o VAE, es un autoencoder cuyos códigos se pueden sacar al azar. Eliges un código de
        una campana simple, lo decodificas, y el resultado debería parecerse a los datos.
      </p>

      <h2>El problema de un código simple</h2>
      <p>
        Un autoencoder simple pone cada entrada donde quiere en el espacio de códigos. Las entradas de un mismo tipo
        terminan en un montón apretado, con espacio vacío entre montones, y nada dice qué códigos se usan. Un código
        elegido al azar suele caer en ese espacio vacío y se decodifica en algo que no se parece a ninguna entrada.
      </p>

      <h2>Códigos como nubes pequeñas</h2>
      <p>
        Un VAE cambia dos cosas. Primero, el encoder da una media <i>μ</i> y una dispersión <i>σ</i> en lugar de un solo
        punto, y el código se saca de ese rango:
      </p>
      <Reparam />
      <p>
        Escribir el sorteo así, como una fórmula fija más un ruido externo <i>ε</i>, deja que el gradiente pase por
        <i> μ</i> y <i>σ</i>. Se llama el truco de reparametrización. Como el decoder ve un código un poco distinto cada
        vez, los códigos cercanos tienen que decodificarse en salidas parecidas. Segundo, la pérdida suma un término, la
        divergencia KL, que jala la nube pequeña de cada entrada hacia una campana con media 0 y dispersión 1:
      </p>
      <Loss />
      <p>
        Juntas, las dos cosas empujan a los montones a crecer y llenar la campana. Para crear algo nuevo, se saca un
        código de esa misma campana y se decodifica.
      </p>

      <VaeFigure />

      <p>
        Entrena los dos y compáralos. El autoencoder simple aprieta cada grupo en un nudo, y cerca de la mitad de los
        códigos al azar caen entre los nudos y se decodifican en puntos entre los grupos. El VAE extiende cada grupo y le
        da a cada código su propia dispersión σ, así que queda menos campana vacía: con β = 1 solo cerca de 3 de cada 10
        muestras caen entre grupos. Con un solo número de
        código siempre caerán algunas, porque el camino de un grupo al siguiente tiene que pasar por algún lado.
      </p>
      <p>
        β fija el intercambio. Si lo subes, las muestras caen mejor, pero las copias se corren hacia el centro de su
        grupo y el error de reconstrucción crece, de 0.0013 con β = 0.1 a 0.0100 con 4. En imágenes ese corrimiento se ve
        como borrosidad, la debilidad conocida de los VAE. Hoy la mayoría de los generadores de imágenes son modelos de
        difusión, que funcionan distinto, pero muchos todavía usan un VAE para comprimir las imágenes antes de que las
        vea el modelo principal.
      </p>

      <h2>En el laboratorio</h2>
      <p>
        En <a href="#/play/latent">Latent space</a>, elige Variational (VAE). El peso β del término KL está en More
        settings. La pestaña Progress grafica el error de reconstrucción junto a “Tidiness of the map (KL)”. Cuando
        termine el entrenamiento, mueve el puntero sobre el mapa, también entre los grupos, y mira en qué se convierte
        cada punto.
      </p>
    </>
  )
}

/* ------------------------------------------------------------ figure: codes on the left, samples on the right */

const DATA = clusterData(180, 5)
const PTS = DATA.map((d) => d.p)
const NOISE = (() => { const r = mulberry32(7); return Array.from({ length: 300 }, () => gauss(r)) })()
const W = 400, H = 300

type Model = { kind: 'ae'; m: AE } | { kind: 'vae'; m: VAE }

function VaeFigure() {
  const lang = useLearnLang()
  const t_ = (en: string, es: string) => tr(lang, en, es)
  const [kind, setKind] = useState<'ae' | 'vae'>('vae')
  const [beta, setBeta] = useState(1)
  const T = useSteps<Model>(
    () => (kind === 'ae' ? { kind, m: new AE(1, 16, 2) } : { kind, m: new VAE(16, 2) }),
    (x) => (x.kind === 'ae' ? x.m.train(PTS, 0.01) : x.m.train(PTS, beta, 0.01).mse),
    [kind, beta], 20, 1500)
  const M = T.model

  const enc = (p: Pt) => (M.kind === 'ae' ? { mu: M.m.encode(p)[0], sd: 0 } : (({ mu, logvar }) => ({ mu, sd: Math.exp(0.5 * logvar) }))(M.m.encode(p)))
  const dec = (z: number): Pt => (M.kind === 'ae' ? M.m.decode([z]) : M.m.decode(z))
  const view = useMemo(() => {
    const codes = PTS.map(enc)
    const samples = NOISE.map(dec)
    const group = samples.map((q) => {
      let best = 9, c = -1
      DATA.forEach((d) => { const e = Math.hypot(d.p[0] - q[0], d.p[1] - q[1]); if (e < best) { best = e; c = d.c } })
      return best < 0.12 ? c : -1
    })
    const err = PTS.reduce((s, p, i) => { const q = dec(codes[i].mu); return s + (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 }, 0) / PTS.length
    return { codes, samples, group, err }
  }, [M, T.step]) // eslint-disable-line react-hooks/exhaustive-deps
  const between = view.group.filter((g) => g < 0).length / view.group.length

  const ZR = 3.2, zx = (z: number) => 24 + ((z + ZR) / (2 * ZR)) * (W - 48)
  const drawCodes = (ctx: CanvasRenderingContext2D, t: Theme) => {
    const base = H - 40
    ctx.strokeStyle = t.grid; ctx.lineWidth = 1
    ctx.beginPath(); ctx.moveTo(24, base + 0.5); ctx.lineTo(W - 24, base + 0.5); ctx.stroke()
    ctx.font = '13px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = t.muted
    for (const v of [-3, -2, -1, 0, 1, 2, 3]) { ctx.fillText(String(v), zx(v), base + 8); ctx.beginPath(); ctx.moveTo(zx(v) + 0.5, base); ctx.lineTo(zx(v) + 0.5, base + 4); ctx.stroke() }
    // the bell curve that samples are drawn from
    ctx.strokeStyle = t.text; ctx.lineWidth = 2; ctx.beginPath()
    for (let i = 0; i <= 160; i++) { const z = -ZR + (2 * ZR * i) / 160, y = base - 150 * Math.exp(-z * z / 2); i ? ctx.lineTo(zx(z), y) : ctx.moveTo(zx(z), y) }
    ctx.stroke()
    view.codes.forEach((c, i) => {
      const g = DATA[i].c, y = base - 22 - g * 16 - ((i * 7) % 5) * 2
      if (c.sd > 0) { ctx.strokeStyle = rgb(t.series[g], 0.25); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(zx(c.mu - c.sd), y); ctx.lineTo(zx(c.mu + c.sd), y); ctx.stroke() }
      dot(ctx, Math.max(24, Math.min(W - 24, zx(c.mu))), y, 3, rgb(t.series[g]))
    })
  }
  const px = (x: number) => 20 + ((x + 1.5) / 3) * (W - 40), py = (y: number) => H / 2 - (y / 1) * (H / 2 - 20)
  const drawSamples = (ctx: CanvasRenderingContext2D, t: Theme) => {
    ctx.strokeStyle = t.border; ctx.lineWidth = 1; ctx.strokeRect(0.5, 0.5, W - 1, H - 1)
    DATA.forEach((d) => dot(ctx, px(d.p[0]), py(d.p[1]), 4, rgb(t.series[d.c], 0.35)))
    view.samples.forEach((q) => dot(ctx, px(q[0]), py(q[1]), 2.2, t.text))
  }

  return (
    <Figure wide caption={t_(
      'Left: the code of each training point, by group, over the bell curve that new codes are drawn from; for the VAE the bars show each point\'s spread σ. Right: the three groups, and 300 points decoded from codes drawn at random from that curve, as small dots.',
      'Izquierda: el código de cada punto de entrenamiento, por grupo, sobre la campana de la que se sacan los códigos nuevos; en el VAE las barras muestran la dispersión σ de cada punto. Derecha: los tres grupos, y 300 puntos decodificados de códigos sacados al azar de esa campana, como puntos pequeños.')}>
      <div className="lfig-controls">
        <div className="seg" role="group" aria-label={t_('Model', 'Modelo')}>
          <button className={kind === 'ae' ? 'on' : ''} onClick={() => setKind('ae')}>{t_('Plain autoencoder', 'Autoencoder simple')}</button>
          <button className={kind === 'vae' ? 'on' : ''} onClick={() => setKind('vae')}>VAE</button>
        </div>
        {kind === 'vae' && <LogSlider label="β" value={beta} lo={0.1} hi={4} onChange={setBeta} digits={2} />}
        <button className="primary" onClick={() => T.setRunning((r) => !r)}>{T.running ? t_('Pause', 'Pausa') : t_('Train', 'Entrenar')}</button>
        <button onClick={() => { T.setRunning(false); T.reset() }}>{t_('Start over', 'Empezar de nuevo')}</button>
      </div>
      <div className="lfig-row">
        <Plot w={W} h={H} draw={drawCodes} deps={[view]} label={t_('Codes of the training points', 'Códigos de los puntos de entrenamiento')} />
        <Plot w={W} h={H} draw={drawSamples} deps={[view]} label={t_('Points decoded from random codes', 'Puntos decodificados de códigos al azar')} />
      </div>
      <Readout items={[
        [t_('Training steps', 'Pasos de entrenamiento'), `${T.step} / ${T.max}`],
        [t_('Random samples between groups', 'Muestras al azar entre grupos'), `${Math.round(between * 100)}%`],
        [t_('Reconstruction error', 'Error de reconstrucción'), view.err.toFixed(4)],
      ]} />
    </Figure>
  )
}
