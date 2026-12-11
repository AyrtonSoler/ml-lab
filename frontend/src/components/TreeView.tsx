import { classColor, rgb } from './palette'
import { col } from '../theme'

export interface TreeNode {
  id: number; depth: number; leaf: boolean; samples: number; impurity: number
  prediction: string | number; dist: number[] | null
  feature: string | null; threshold: number | null; left: number | null; right: number | null
}
export interface TreeMsg { nodes: TreeNode[]; truncated: boolean; depth: number; leaves: number }

const W = 128, H = 50, GX = 10, GY = 34
const MAX_DEPTH_DRAWN = 6

// Decision tree drawn top-down: each split shows "feature ≤ threshold"; leaves are tinted by predicted class.
export function TreeView({ tree, classes }: { tree: TreeMsg | null; classes: string[] | null }) {
  if (!tree) return <p className="muted small">El árbol aparece al empezar a crecer.</p>
  const byId = new Map(tree.nodes.map((n) => [n.id, n]))
  const pos = new Map<number, { x: number; y: number }>()
  let next = 0
  const place = (id: number | null, depth: number): number => {
    const n = id === null ? undefined : byId.get(id)
    if (!n) return next
    if (n.leaf || depth >= MAX_DEPTH_DRAWN || !byId.has(n.left!) || !byId.has(n.right!)) {
      const x = next++
      pos.set(n.id, { x, y: depth })
      return x
    }
    const a = place(n.left, depth + 1)
    const b = place(n.right, depth + 1)
    const x = (a + b) / 2
    pos.set(n.id, { x, y: depth })
    return x
  }
  place(tree.nodes[0]?.id ?? 0, 0)
  const cols = Math.max(1, next)
  const rows = Math.min(tree.depth, MAX_DEPTH_DRAWN) + 1
  const width = cols * (W + GX)
  const height = rows * (H + GY)
  const cx = (n: TreeNode) => pos.get(n.id)!.x * (W + GX) + W / 2 + GX / 2
  const cy = (n: TreeNode) => pos.get(n.id)!.y * (H + GY) + 4

  const drawn = tree.nodes.filter((n) => pos.has(n.id))
  return (
    <div className="tree-wrap">
      <p className="muted small">
        Profundidad {tree.depth} · {tree.leaves} hojas
        {(tree.truncated || tree.depth > MAX_DEPTH_DRAWN) && ` · se muestran los primeros ${MAX_DEPTH_DRAWN} niveles`}
      </p>
      <svg width={width} height={height} className="tree">
        {drawn.map((n) => [n.left, n.right].map((c, side) => {
          const child = c === null ? undefined : byId.get(c)
          if (!child || !pos.has(child.id)) return null
          return (
            <g key={`${n.id}-${side}`}>
              <line x1={cx(n)} y1={cy(n) + H} x2={cx(child)} y2={cy(child)} stroke={col('axis')} strokeWidth={1.4} />
              <text x={(cx(n) + cx(child)) / 2 + (side ? 6 : -6)} y={(cy(n) + H + cy(child)) / 2}
                textAnchor={side ? 'start' : 'end'} className="tree-edge">{side ? 'no' : 'sí'}</text>
            </g>
          )
        }))}
        {drawn.map((n) => {
          const k = classes && typeof n.prediction === 'string' ? classes.indexOf(n.prediction) : -1
          const fill = n.leaf ? (k >= 0 ? rgb(classColor(k), 0.28) : col('border')) : col('panel')
          const stroke = k >= 0 && n.leaf ? rgb(classColor(k)) : col('axis')
          const x = cx(n) - W / 2, y = cy(n)
          return (
            <g key={n.id}>
              <rect x={x} y={y} width={W} height={H} rx={7} fill={fill} stroke={stroke} />
              <text x={cx(n)} y={y + 16} textAnchor="middle" className="tree-title">
                {n.leaf ? `→ ${short(n.prediction)}` : `${short(n.feature ?? '')} ≤ ${n.threshold}`}
              </text>
              <text x={cx(n)} y={y + 31} textAnchor="middle" className="tree-sub">{n.samples} muestras</text>
              <text x={cx(n)} y={y + 44} textAnchor="middle" className="tree-sub">
                {n.dist ? `impureza ${n.impurity}` : `ECM ${n.impurity}`}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

const short = (v: string | number) => {
  const s = String(v)
  return s.length > 18 ? `${s.slice(0, 17)}…` : s
}
