import type { JsonSchemaProp } from '../api'

// Form generated from a pydantic JSON schema: numbers with their bounds, enums as selects, booleans as checkboxes,
// optional values (anyOf [..., null]) as inputs that may be left empty. The server validates again anyway.

export function schemaDefaults(props: Record<string, JsonSchemaProp>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(props).map(([k, p]) => [k, p.default ?? null]))
}

function base(p: JsonSchemaProp): { prop: JsonSchemaProp; nullable: boolean } {
  if (p.anyOf) {
    const nonNull = p.anyOf.find((x) => x.type !== 'null') ?? {}
    return { prop: { ...nonNull, description: p.description, default: p.default, title: p.title }, nullable: true }
  }
  return { prop: p, nullable: false }
}

/** True when the schema has at least one field for that level (fields marked `advanced` by the server). */
export const hasLevel = (props: Record<string, JsonSchemaProp>, level: 'basic' | 'advanced') =>
  Object.values(props).some((p) => p.const === undefined && !!p.advanced === (level === 'advanced'))

/** `only` keeps just those fields, in that order; `omit` drops fields; `level` keeps the fields the server marked as
 *  basic or advanced. Used to split a form into Basic and More. */
export function SchemaForm({ props, values, onChange, only, omit, level }: {
  props: Record<string, JsonSchemaProp>
  values: Record<string, unknown>
  onChange: (v: Record<string, unknown>) => void
  only?: string[]
  omit?: string[]
  level?: 'basic' | 'advanced'
}) {
  const set = (k: string, v: unknown) => onChange({ ...values, [k]: v })
  const entries = (only ? only.filter((k) => k in props).map((k) => [k, props[k]] as const)
    : Object.entries(props).filter(([k]) => !omit?.includes(k)))
    .filter(([, p]) => !level || !!p.advanced === (level === 'advanced'))

  return (
    <div className="grid2">
      {entries.map(([k, raw]) => {
        if (raw.const !== undefined) return null // fixed choice: nothing to edit
        const { prop: p, nullable } = base(raw)
        const label = p.description ?? p.title ?? k
        const v = values[k]
        if (p.type === 'boolean') {
          return (
            <label key={k} className="check wide">
              <input type="checkbox" checked={Boolean(v)} onChange={(e) => set(k, e.target.checked)} /> {label}
            </label>
          )
        }
        if (p.enum) {
          return (
            <label key={k}>{label}
              <select value={String(v ?? '')} onChange={(e) => set(k, e.target.value)}>
                {p.enum.map((o) => <option key={o} value={o}>{o}</option>)}
              </select>
            </label>
          )
        }
        if (p.type === 'integer' || p.type === 'number') {
          const min = p.minimum ?? p.exclusiveMinimum
          const max = p.maximum ?? p.exclusiveMaximum
          const step = p.type === 'integer' ? 1 : stepFor(Number(v ?? p.default ?? 0.1))
          return (
            <label key={k} title={min !== undefined || max !== undefined ? `range: ${min ?? '−∞'} to ${max ?? '∞'}` : ''}>
              {label}
              <input type="number" min={min} max={max} step={step}
                value={v === null || v === undefined ? '' : String(v)}
                placeholder={nullable ? 'auto' : ''}
                onChange={(e) => {
                  const t = e.target.value
                  if (t === '') set(k, nullable ? null : p.default ?? 0)
                  else set(k, p.type === 'integer' ? Math.round(Number(t)) : Number(t))
                }} />
            </label>
          )
        }
        return (
          <label key={k}>{label}
            <input value={String(v ?? '')} onChange={(e) => set(k, e.target.value)} />
          </label>
        )
      })}
    </div>
  )
}

function stepFor(v: number): number {
  const a = Math.abs(v)
  if (a === 0) return 0.01
  return 10 ** Math.floor(Math.log10(a))
}
