import { useSyncExternalStore } from 'react'

/** Language of the Learn section only. English by default; the choice is remembered in this browser. */
export type Lang = 'en' | 'es'

const KEY = 'mllab.learn.lang'
const listeners = new Set<() => void>()

function read(): Lang {
  try { return localStorage.getItem(KEY) === 'es' ? 'es' : 'en' } catch { return 'en' }
}

export function setLearnLang(l: Lang) {
  try { localStorage.setItem(KEY, l) } catch { /* private mode: the choice lasts until reload */ }
  current = l
  listeners.forEach((f) => f())
}

let current: Lang = read()

export function useLearnLang(): Lang {
  return useSyncExternalStore((f) => { listeners.add(f); return () => listeners.delete(f) }, () => current)
}

/** Pick the string for the current language. */
export const tr = (lang: Lang, en: string, es: string) => (lang === 'es' ? es : en)

export function LangToggle() {
  const lang = useLearnLang()
  return (
    <div className="seg lang-toggle" role="group" aria-label="Language of the Learn section">
      <button className={lang === 'en' ? 'on' : ''} onClick={() => setLearnLang('en')} lang="en">English</button>
      <button className={lang === 'es' ? 'on' : ''} onClick={() => setLearnLang('es')} lang="es">Español</button>
    </div>
  )
}
