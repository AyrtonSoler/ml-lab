import { useState } from 'react'

// Each backend serves its own UI (same-origin keeps cookies strict), so "switching backend" navigates there.
// The list lives only in this browser's localStorage: no hostnames are baked into the code.
const KEY = 'mllab.backends'

function load(): string[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? '[]')
  } catch {
    return []
  }
}

export function BackendPicker() {
  const [list, setList] = useState<string[]>(() => {
    const l = load()
    return l.includes(location.origin) ? l : [location.origin, ...l]
  })
  const [adding, setAdding] = useState(false)
  const [url, setUrl] = useState('')

  function save(l: string[]) {
    setList(l)
    localStorage.setItem(KEY, JSON.stringify(l))
  }

  function add() {
    try {
      const u = new URL(url.includes('://') ? url : `https://${url}`)
      if (!['http:', 'https:'].includes(u.protocol)) return
      if (!list.includes(u.origin)) save([...list, u.origin])
      setAdding(false)
      setUrl('')
    } catch { /* invalid URL: ignore */ }
  }

  return (
    <div className="backend-picker">
      <span className="muted small" id="backend-label">Server</span>
      <select aria-labelledby="backend-label" value={location.origin} onChange={(e) => {
        if (e.target.value === '+') setAdding(true)
        else if (e.target.value !== location.origin) location.assign(e.target.value)
      }}>
        {list.map((o) => <option key={o} value={o}>{o.replace(/^https?:\/\//, '')}</option>)}
        <option value="+">+ Add…</option>
      </select>
      {adding && (
        <span className="inline-form">
          <input aria-label="Server address" placeholder="https://host:port" value={url} onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && add()} autoFocus />
          <button className="small" onClick={add}>OK</button>
          <button className="small ghost" onClick={() => setAdding(false)}>×</button>
        </span>
      )}
    </div>
  )
}
