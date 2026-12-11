// Class colors (colorblind-friendly) as RGB triples, shared by every view.
export const CLASS_RGB: [number, number, number][] = [
  [96, 165, 250], // blue
  [251, 146, 60], // orange
  [52, 211, 153], // green
  [244, 114, 182], // pink
  [250, 204, 21], // yellow
]

export const rgb = (c: [number, number, number], a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`

// Diverging color for weights: negative = orange, positive = blue.
export function weightColor(w: number, maxAbs: number): string {
  const t = Math.min(1, Math.abs(w) / (maxAbs || 1))
  const c = w < 0 ? CLASS_RGB[1] : CLASS_RGB[0]
  return rgb(c, 0.08 + 0.85 * t)
}
