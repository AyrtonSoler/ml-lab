import { theme, rgb as rgbOf, type RGB } from '../theme'

// Class colors: the theme's 8 categorical slots in fixed order (validated for color-vision deficiency). Datasets
// with 9-10 classes (digits) get two extra, clearly different tones; beyond that colors repeat and the views rely on
// labels.
const EXTRA_DARK: RGB[] = [[132, 204, 22], [168, 162, 158]]
const EXTRA_LIGHT: RGB[] = [[101, 163, 13], [120, 113, 108]]
export function classPalette(): RGB[] {
  const t = theme()
  return [...t.series, ...(t.dark ? EXTRA_DARK : EXTRA_LIGHT)]
}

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

export function classColor(k: number): RGB {
  const pal = classPalette()
  return k < 0 ? [100, 116, 139] : pal[k % pal.length]
}

export const rgb = rgbOf

/** Diverging pair: negative = red (slot 8), positive = blue (slot 1); the midpoint fades into the surface. */
export const negColor = (): RGB => theme().series[7]
export const posColor = (): RGB => theme().series[0]
export function weightColor(w: number, maxAbs: number): string {
  const t = Math.min(1, Math.abs(w) / (maxAbs || 1))
  return rgb(w < 0 ? negColor() : posColor(), 0.08 + 0.85 * t)
}
