import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, LiveSocket, type Availability, type Run, type ServerMsg } from './api'
import type { Series } from './components/LiveChart'

export const ACTIVE = new Set(['queued', 'running', 'paused', 'waiting-gpu'])
export type Cols = { step: number[]; [k: string]: (number | null)[] }

/** Everything a page needs to follow one run of some job kinds: list, selection, live metrics and channels,
 *  the final report and visuals. Pages only decide what to draw. */
export function useRuns(kinds: string[], channels: string[], seriesFor: (keys: string[]) => Series[]) {
  const socket = useMemo(() => new LiveSocket(), [])
  const [runs, setRuns] = useState<Run[]>([])
  const [avail, setAvail] = useState<Availability | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [live, setLive] = useState<Record<string, any>>({})
  const [report, setReport] = useState<Record<string, any> | null>(null)
  const [logs, setLogs] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const cols = useRef<Cols>({ step: [] })
  const [series, setSeries] = useState<Series[]>([])
  const [version, setVersion] = useState(0)
  const selectedRef = useRef<string | null>(null)
  selectedRef.current = selected
  const kindsKey = kinds.join(',')
  const seriesRef = useRef(seriesFor)
  seriesRef.current = seriesFor

  const refreshRuns = useCallback(
    () => api.runs().then((r) => setRuns(r.filter((x) => kindsKey.split(',').includes(x.kind)))).catch(() => {}),
    [kindsKey])

  useEffect(() => {
    api.availability().then(setAvail).catch(() => {})
    refreshRuns()
    socket.connect()
    return () => socket.close()
  }, [socket, refreshRuns])

  const fetchReport = useCallback((runId: string) => {
    api.report(runId).then((r) => {
      if (selectedRef.current !== runId) return
      setReport(r.eval)
      if (r.visuals) setLive((v) => ({ ...v, ...r.visuals }))
    }).catch(() => {})
  }, [])

  const loadHistory = useCallback((runId: string) => {
    api.metrics(runId).then((m) => {
      if (selectedRef.current !== runId || !m.columns.step) return
      const c: Cols = { step: m.columns.step as number[] }
      for (const [k, v] of Object.entries(m.columns)) if (k !== 'step') c[k] = v
      cols.current = c
      setSeries(seriesRef.current(Object.keys(c)))
      setVersion((v) => v + 1)
    }).catch(() => {})
  }, [])

  useEffect(() => socket.on((m: ServerMsg) => {
    if (m.type === 'availability') { api.availability().then(setAvail).catch(() => {}); return }
    if (m.type === 'notice' && m.run === selectedRef.current) setNotice(m.message)
    if (m.type === 'status') {
      refreshRuns()
      if (m.run === selectedRef.current && ['done', 'stopped'].includes(m.status)) fetchReport(m.run)
      if (m.run === selectedRef.current && m.status === 'failed' && m.error) setError(m.error)
      if (m.run === selectedRef.current && m.status === 'running') setNotice(null)
    }
    if (!('run' in m) || m.run !== selectedRef.current) return
    if (m.type === 'metrics') {
      const c = cols.current
      let added = false
      for (const p of m.points) {
        for (const k of Object.keys(p)) if (k !== 'step' && !(k in c)) { c[k] = c.step.map(() => null); added = true }
        c.step.push(p.step)
        for (const k of Object.keys(c)) if (k !== 'step') c[k].push(p[k] ?? null)
      }
      if (added) setSeries(seriesRef.current(Object.keys(c)))
      setVersion((v) => v + 1)
    } else if (m.type === 'channel') {
      setLive((v) => ({ ...v, [m.channel]: m.data }))
    } else if (m.type === 'log') {
      setLogs((l) => [...l.slice(-30), m.text])
    }
  }), [socket, refreshRuns, fetchReport])

  const select = useCallback(async (runId: string | null) => {
    if (selectedRef.current) socket.unsubscribe(selectedRef.current)
    cols.current = { step: [] }
    setSeries([]); setVersion((v) => v + 1); setLive({}); setReport(null); setLogs([]); setError(null); setNotice(null)
    setSelected(runId)
    selectedRef.current = runId
    if (!runId) return
    socket.subscribe(runId, channels)
    const r = await api.run(runId).catch(() => null)
    if (r && selectedRef.current === runId) {
      loadHistory(runId)
      if (!ACTIVE.has(r.status)) fetchReport(runId)
    }
  }, [socket, channels, loadHistory, fetchReport]) // eslint-disable-line react-hooks/exhaustive-deps

  const start = useCallback(async (kind: string, config: Record<string, unknown>) => {
    setError(null)
    const { run, gpu_lease } = await api.startJob(kind, config)
    if (gpu_lease) setNotice('Se pidió a Ollama que libere la GPU para este entrenamiento.')
    await refreshRuns()
    await select(run)
    return run
  }, [refreshRuns, select])

  const run = runs.find((r) => r.id === selected) ?? null
  const blocked = avail ? !avail.you_can_train : false
  return { socket, runs, run, selected, select, start, live, report, logs, error, setError, notice, setNotice, cols,
    series, version, avail, blocked, refreshRuns }
}
