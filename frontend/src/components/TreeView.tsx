import { classColor, rgb } from './palette'
import { col } from '../theme'

export interface TreeNode {
  id: number; depth: number; leaf: boolean; samples: number | null; impurity: number
  note?: string | null // replaces the impurity line (boosting trees: what a leaf adds)
  op?: string // split operator: ≤ (default) or < (XGBoost)
  prediction: string | number; dist: number[] | null
  feature: string | null; threshold: number | null; left: number | null; right: number | null
}
export interface TreeMsg { nodes: TreeNode[]; truncated: boolean; depth: number; leaves: number }

const W = 156, H = 60, GX = 14, GY = 40
const MAX_DEPTH_DRAWN = 6

// Decision tree drawn top-down: each split shows "feature ≤ threshold"; leaves are tinted by predicted class.
export function TreeView({ tree, classes }: { tree: TreeMsg | null; classes: string[] | null }) {
  if (!tree) return <p className="muted small">The tree appears once it starts growing.</p>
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
        Depth {tree.depth}, {tree.leaves} leaves.
        {(tree.truncated || tree.depth > MAX_DEPTH_DRAWN) && ` Only the first ${MAX_DEPTH_DRAWN} levels are drawn.`}
      </p>
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="tree" role="img"
        aria-label={`Decision tree, depth ${tree.depth}, ${tree.leaves} leaves`}>
        {drawn.map((n) => [n.left, n.right].map((c, side) => {
          const child = c === null ? undefined : byId.get(c)
          if (!child || !pos.has(child.id)) return null
          return (
            <g key={`${n.id}-${side}`}>
              <line x1={cx(n)} y1={cy(n) + H} x2={cx(child)} y2={cy(child)} stroke={col('axis')} strokeWidth={1.4} />
              <text x={(cx(n) + cx(child)) / 2 + (side ? 6 : -6)} y={(cy(n) + H + cy(child)) / 2}
                textAnchor={side ? 'start' : 'end'} className="tree-edge">{side ? 'no' : 'yes'}</text>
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
              <text x={cx(n)} y={y + 19} textAnchor="middle" className="tree-title">
                {n.leaf ? `→ ${short(n.prediction)}` : `${short(n.feature ?? '')} ${n.op ?? '≤'} ${n.threshold}`}
              </text>
              <text x={cx(n)} y={y + 36} textAnchor="middle" className="tree-sub">{n.samples !== null ? `${n.samples} rows` : ''}</text>
              <text x={cx(n)} y={y + 51} textAnchor="middle" className="tree-sub">
                {n.note != null ? n.note : n.dist ? `impurity ${n.impurity}` : `MSE ${n.impurity}`}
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
  return s.length > 20 ? `${s.slice(0, 19)}…` : s
}
