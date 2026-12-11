import { useEffect, useRef, useSyncExternalStore } from 'react'
import type { Run } from './api'

/** Hash routes (#/section/page/...): linkable, work with back/forward, and need nothing from the server. */
export type Section = 'home' | 'learn' | 'play' | 'experiment' | 'data' | 'admin'

export interface Route { section: Section; page: string; rest: string[] }

const SECTIONS: Section[] = ['home', 'learn', 'play', 'experiment', 'data', 'admin']
export const DEFAULT_PAGE: Partial<Record<Section, string>> = { play: '2d', experiment: 'classic' }

function parse(): Route {
  const parts = window.location.hash.replace(/^#\/?/, '').split('/').filter(Boolean)
  const section = (SECTIONS as string[]).includes(parts[0]) ? parts[0] as Section : 'home'
  return { section, page: parts[1] ?? DEFAULT_PAGE[section] ?? '', rest: parts.slice(2) }
}

let current = parse()
const listeners = new Set<() => void>()
window.addEventListener('hashchange', () => { current = parse(); listeners.forEach((l) => l()) })

export function useRoute(): Route {
  return useSyncExternalStore((cb) => { listeners.add(cb); return () => listeners.delete(cb) }, () => current)
}

export function go(path: string) {
  const h = `#/${path.replace(/^\/+/, '')}`
  if (window.location.hash !== h) window.location.hash = h
}

/** Where each kind of run is viewed. */
export const RUN_PAGE: Record<string, string> = {
  toy_mlp: 'play/2d', rl: 'play/games', vae: 'play/latent',
  classic: 'experiment/classic', nn: 'experiment/nets', nn_search: 'experiment/nets', seq: 'experiment/seq',
}

// A run to open, kept until the page that shows it is mounted (pages mount on first visit).
let pending: { kind: string; id: string } | null = null
const openers = new Set<(kind: string, id: string) => boolean>()

/** Go to the page that shows this run and select it there. */
export function openRun(run: Pick<Run, 'id' | 'kind'>) {
  pending = { kind: run.kind, id: run.id }
  go(RUN_PAGE[run.kind] ?? 'home')
  for (const o of openers) if (pending && o(pending.kind, pending.id)) pending = null
}

/** Called by a page: select runs of these kinds when something asks to open one. */
export function useOpenRun(kinds: string[], select: (id: string) => void) {
  const sel = useRef(select)
  sel.current = select
  const key = kinds.join()
  useEffect(() => {
    const ks = key.split(',')
    const opener = (kind: string, id: string) => {
      if (!ks.includes(kind)) return false
      sel.current(id)
      return true
    }
    openers.add(opener)
    if (pending && opener(pending.kind, pending.id)) pending = null
    return () => { openers.delete(opener) }
  }, [key])
}
