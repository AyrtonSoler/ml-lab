/** Small looping SVG animations for the home page cards. Plain SVG with CSS or SMIL animation; all of them
 *  stand still under prefers-reduced-motion. */

const reduceMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Gradient descent: a ball takes shrinking steps across a loss curve until it settles at the bottom. */
export function DescentArt() {
  // A loss curve shaped like a bowl, minimum at x = 100.
  const f = (x: number) => 100 - ((x - 100) ** 2) / 120 // screen y: larger is lower, so the valley is at x = 100
  const curve = Array.from({ length: 41 }, (_, i) => { const x = 10 + i * 4.5; return `${x},${f(x)}` }).join(' ')
  // Each step overshoots a little less: a learning rate that is a bit too high, which still converges.
  const xs = [22, 168, 46, 146, 70, 124, 88, 108, 97, 101, 100]
  const P = xs.map((x) => [x, f(x) - 6])
  const cum = [0]
  for (let i = 1; i < P.length; i++) cum.push(cum[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]))
  const total = cum[cum.length - 1]
  // equal time per step for the first 80 % of the loop, then rest at the bottom
  const keyPoints = [...cum.map((c) => (c / total).toFixed(4)), '1'].join(';')
  const keyTimes = [...cum.map((_, i) => ((0.8 * i) / (P.length - 1)).toFixed(4)), '1'].join(';')
  const path = `M ${P.map((p) => p.join(',')).join(' L ')}`
  return (
    <svg viewBox="0 0 200 110" className="art" aria-hidden>
      <polyline points={curve} className="art-line" />
      <polyline points={P.map((p) => p.join(',')).join(' ')} className="art-trail" />
      {reduceMotion()
        ? <circle r="5.5" className="art-dot" cx={P[P.length - 1][0]} cy={P[P.length - 1][1]} />
        : (
          <circle r="5.5" className="art-dot">
            <animateMotion dur="5s" repeatCount="indefinite" calcMode="linear" keyPoints={keyPoints} keyTimes={keyTimes}
              path={path} />
          </circle>
        )}
    </svg>
  )
}

/** Cart and pole: the cart moves under the pole to keep it upright. */
export function PoleArt() {
  return (
    <svg viewBox="0 0 200 110" className="art" aria-hidden>
      <line x1="10" y1="96" x2="190" y2="96" className="art-line" />
      <g className="art-cart">
        <rect x="-18" y="80" width="36" height="14" rx="3" className="art-fill" />
        <g className="art-pole">
          <line x1="0" y1="80" x2="0" y2="22" className="art-pole-line" />
          <circle cx="0" cy="22" r="4" className="art-dot" />
        </g>
      </g>
    </svg>
  )
}

/** A small network with signals moving from the inputs to the output. */
export function NetworkArt() {
  const layers = [[30, 55, 80], [20, 45, 70, 95], [20, 45, 70, 95], [55]]
  const xs = [25, 80, 135, 180]
  const edges: [number, number, number, number, number][] = []
  layers.slice(0, -1).forEach((col, l) => col.forEach((y1, i) => layers[l + 1].forEach((y2, j) => {
    edges.push([xs[l], y1, xs[l + 1], y2, (l * 7 + i * 3 + j * 5) % 9])
  })))
  return (
    <svg viewBox="0 0 200 110" className="art" aria-hidden>
      {edges.map(([x1, y1, x2, y2, d], k) => (
        <line key={k} x1={x1} y1={y1} x2={x2} y2={y2} className="art-edge" style={{ animationDelay: `${d * 0.22}s` }} />
      ))}
      {layers.map((col, l) => col.map((y, i) => <circle key={`${l}-${i}`} cx={xs[l]} cy={y} r="5" className="art-node" />))}
    </svg>
  )
}
