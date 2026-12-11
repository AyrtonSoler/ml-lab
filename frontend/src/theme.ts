import { useSyncExternalStore } from 'react'

/** Colors for canvas / SVG / chart code, read from the CSS tokens in index.css so both themes stay in one place.
 *  The theme follows the OS (prefers-color-scheme); components that draw call useTheme() so they redraw on a switch. */
export type RGB = [number, number, number]

export interface Theme {
  dark: boolean
  bg: string; panel: string; canvas: string; border: string; hover: string
  text: string; muted: string; axis: string; grid: string
  accent: string; ok: string; warn: string; bad: string
  /** Categorical slots c1..c8, fixed order (never cycle: fold extra classes into the last slots instead). */
  series: RGB[]
}

const TOKENS = ['bg', 'panel', 'canvas', 'border', 'hover', 'text', 'muted', 'axis', 'grid', 'accent', 'ok', 'warn',
  'bad'] as const

export function hexToRgb(hex: string): RGB {
  let h = hex.trim().replace('#', '')
  if (h.length === 3) h = h.split('').map((c) => c + c).join('')
  const n = parseInt(h.slice(0, 6), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

const mq = typeof window !== 'undefined' ? window.matchMedia('(prefers-color-scheme: light)') : null
let current: Theme | null = null

function read(): Theme {
  const css = getComputedStyle(document.documentElement)
  const v = (name: string) => css.getPropertyValue(`--${name}`).trim()
  const t = { dark: !mq?.matches } as Theme
  for (const k of TOKENS) (t as unknown as Record<string, string>)[k] = v(k)
  t.series = Array.from({ length: 8 }, (_, i) => hexToRgb(v(`c${i + 1}`) || '#888888'))
  return t
}

export function theme(): Theme {
  if (current) return current
  const t = read()
  if (t.bg) current = t // do not cache before the stylesheet has loaded
  return t
}

const listeners = new Set<() => void>()
mq?.addEventListener('change', () => {
  current = null
  listeners.forEach((l) => l())
})

export function useTheme(): Theme {
  return useSyncExternalStore((cb) => { listeners.add(cb); return () => listeners.delete(cb) }, theme)
}

/** 'c1'..'c8' or a token name ('accent', 'ok'…) → CSS color; anything else (a literal color) is returned as is. */
export function resolveColor(c: string, t: Theme = theme()): string {
  const m = /^c([1-8])$/.exec(c)
  if (m) return rgb(t.series[Number(m[1]) - 1])
  if ((TOKENS as readonly string[]).includes(c)) return (t as unknown as Record<string, string>)[c]
  return c
}

export const rgb = (c: RGB, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`

/** Shorthands for drawing code: col('c3'), col('canvas'), colA(1, 0.5) = slot c1 at 50 % opacity. */
export const col = (name: string) => resolveColor(name)
export const colA = (slot: number, a: number) => rgb(theme().series[slot - 1], a)
