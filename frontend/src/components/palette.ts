// Class colors (colorblind-friendly) as RGB triples, shared by every view.
export const CLASS_RGB: [number, number, number][] = [
  [96, 165, 250], // blue
  [251, 146, 60], // orange
  [52, 211, 153], // green
  [244, 114, 182], // pink
  [250, 204, 21], // yellow
  [167, 139, 250], // violet
  [34, 211, 238], // cyan
  [248, 113, 113], // red
  [163, 230, 53], // lime
  [214, 211, 209], // stone
]

// Perceptually ordered colormap (viridis anchors) for continuous values in [0, 1].
const VIRIDIS: [number, number, number][] = [
  [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
  [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37],
]
export function viridis(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (VIRIDIS.length - 1)
  const i = Math.min(VIRIDIS.length - 2, Math.floor(x))
  const f = x - i
  const a = VIRIDIS[i], b = VIRIDIS[i + 1]
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

export const classColor = (k: number): [number, number, number] =>
  k < 0 ? [100, 116, 139] : CLASS_RGB[k % CLASS_RGB.length]

export const rgb = (c: [number, number, number], a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`

// Diverging color for weights: negative = orange, positive = blue.
export function weightColor(w: number, maxAbs: number): string {
  const t = Math.min(1, Math.abs(w) / (maxAbs || 1))
  const c = w < 0 ? CLASS_RGB[1] : CLASS_RGB[0]
  return rgb(c, 0.08 + 0.85 * t)
}
