import { gauss, mulberry32 } from './figure'

/** Tiny 16×16 face images for the saliency figure: two eyes and a mouth that curves up (happy) or down (sad).
 *  Optionally a bright 3×3 square near the top-right corner: a "watermark" a network can learn as a shortcut. */

export const SIDE = 16
export type Face = { x: number[]; c: number; mark: boolean }

function splat(img: Float64Array, cx: number, cy: number, s = 0.65, a = 1) {
  for (let y = Math.max(0, Math.floor(cy - 3)); y <= Math.min(SIDE - 1, Math.ceil(cy + 3)); y++)
    for (let x = Math.max(0, Math.floor(cx - 3)); x <= Math.min(SIDE - 1, Math.ceil(cx + 3)); x++)
      img[y * SIDE + x] = Math.max(img[y * SIDE + x], a * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)))
}

export function face(r: () => number, happy: boolean, mark: boolean, noise = 0.12): Face {
  const img = new Float64Array(SIDE * SIDE)
  const dx = (r() - 0.5) * 3, dy = (r() - 0.5) * 3
  const eye = 0.9 + 0.1 * r()
  splat(img, 5 + dx, 5 + dy, 0.8, eye); splat(img, 10 + dx, 5 + dy, 0.8, eye)
  const bend = 0.6 + 0.3 * r()
  for (let t = 0; t <= 40; t++) {
    const x = 4 + (7 * t) / 40, u = (x - 7.5) / 3.5
    const y = happy ? 9.5 + bend * (1 - u * u) : 11.5 - bend * (1 - u * u)
    splat(img, x + dx, y + dy)
  }
  if (mark) for (let y = 0; y < 3; y++) for (let x = 12; x < 15; x++) img[y * SIDE + x] = 1
  for (let i = 0; i < img.length; i++) img[i] = Math.min(1, Math.max(0, img[i] + noise * gauss(r)))
  return { x: Array.from(img), c: happy ? 1 : 0, mark }
}

/** A training set. With `shortcut`, 95% of the happy faces carry the corner mark and none of the sad ones do. */
export function faceSet(n: number, seed: number, shortcut: boolean): Face[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, (_, i) => {
    const happy = i % 2 === 0
    return face(r, happy, shortcut && happy && r() < 0.95)
  })
}
