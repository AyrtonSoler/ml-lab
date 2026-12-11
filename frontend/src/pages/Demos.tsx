import { useState } from 'react'
import type { User } from '../api'
import { BoundaryPlayground } from '../components/BoundaryPlayground'
import { DrawDemo } from '../components/DrawDemo'
import { LatentDemo } from '../components/LatentDemo'
import { RLDemo } from '../components/RLDemo'

type Demo = 'rl' | 'draw' | 'latent' | 'boundaries'
const DEMOS: [Demo, string, string][] = [
  ['rl', 'Juegos', 'Un agente aprende a jugar: ves la partida, lo que percibe, sus neuronas y qué valor le da a cada acción.'],
  ['draw', 'Dibuja', 'Dibuja o usa la cámara y mira qué responde una red de imágenes y en qué se fija.'],
  ['latent', 'Espacio latente', 'Un autoencoder ordena las imágenes en un mapa; recórrelo para generar imágenes nuevas.'],
  ['boundaries', 'Fronteras', 'Varios modelos clásicos sobre los mismos puntos, lado a lado.'],
]

// "How it thinks" demos. Each one stays mounted so a running demo keeps streaming while you look at another.
export function Demos({ user }: { user: User }) {
  const [demo, setDemo] = useState<Demo>('rl')
  const [seen, setSeen] = useState<Set<Demo>>(new Set(['rl']))
  return (
    <div className="lab">
      <div className="demo-tabs">
        {DEMOS.map(([k, name, help]) => (
          <button key={k} className={demo === k ? 'tab active' : 'tab'} title={help}
            onClick={() => { setDemo(k); setSeen((s) => new Set(s).add(k)) }}>{name}</button>
        ))}
        <span className="muted small">{DEMOS.find((d) => d[0] === demo)?.[2]}</span>
      </div>
      {seen.has('rl') && <div hidden={demo !== 'rl'}><RLDemo user={user} /></div>}
      {seen.has('draw') && <div hidden={demo !== 'draw'}><DrawDemo /></div>}
      {seen.has('latent') && <div hidden={demo !== 'latent'}><LatentDemo user={user} /></div>}
      {seen.has('boundaries') && <div hidden={demo !== 'boundaries'}><BoundaryPlayground /></div>}
    </div>
  )
}
