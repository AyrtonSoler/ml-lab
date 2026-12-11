import type { Activation, InferResult, InferRow, NetGraph, NetLayer } from '../api'
import { col } from '../theme'

// Layer-stack editor: networks here are sequential with optional residual blocks, so an ordered list of cards
// (with nested cards for residual blocks) is clearer than a free node graph. Shapes and parameter counts come
// from the server's shape inference and are shown next to each layer while editing.

const ACTS: Activation[] = ['relu', 'leaky_relu', 'gelu', 'silu', 'tanh', 'sigmoid', 'elu', 'softplus', 'none']

export const LAYER_INFO: Record<string, { name: string; color: string; hint: string }> = {
  dense: { name: 'Dense', color: 'c1', hint: 'Each neuron combines every input: y = act(Wx + b)' },
  conv: { name: 'Convolution', color: 'c3', hint: 'Small filters slide over the image and respond to local patterns' },
  pool: { name: 'Pooling', color: 'c7', hint: 'Shrinks the image by keeping the max or the mean of each window' },
  globalpool: { name: 'Global pooling', color: 'c7', hint: 'One value per channel: the mean (or max) of the whole map' },
  batchnorm: { name: 'BatchNorm', color: 'warn', hint: 'Normalizes activations across the batch, so training is faster and steadier' },
  dropout: { name: 'Dropout', color: 'c8', hint: 'Switches off random neurons during training, which reduces overfitting' },
  flatten: { name: 'Flatten', color: 'axis', hint: 'Turns an image (channels × height × width) into a vector' },
  activation: { name: 'Activation', color: 'c5', hint: 'A nonlinear function applied to each value' },
  residual: { name: 'Residual block', color: 'c6', hint: 'Adds the block input to its output, a shortcut that lets deep networks train' },
  head: { name: 'Output', color: 'text', hint: 'The last dense layer: one neuron per class, or one for regression' },
}

const DEFAULTS: Record<string, NetLayer> = {
  dense: { type: 'dense', units: 64, activation: 'relu' },
  conv: { type: 'conv', filters: 32, kernel: 3, stride: 1, padding: 'same', activation: 'relu' },
  pool: { type: 'pool', mode: 'max', size: 2 },
  globalpool: { type: 'globalpool', mode: 'avg' },
  batchnorm: { type: 'batchnorm' },
  dropout: { type: 'dropout', p: 0.25 },
  flatten: { type: 'flatten' },
  activation: { type: 'activation', activation: 'relu' },
  residual: { type: 'residual', layers: [{ type: 'conv', filters: 32, kernel: 3, stride: 1, padding: 'same', activation: 'relu' }, { type: 'batchnorm' }], activation: 'relu' },
}
const INNER_TYPES = ['dense', 'conv', 'batchnorm', 'dropout', 'activation']

export const PRESETS: { key: string; name: string; for: 'tabular' | 'image' | 'any'; graph: NetGraph; train?: Record<string, unknown> }[] = [
  { key: 'mlp', name: 'MLP for tables', for: 'tabular', graph: { layers: [
    { type: 'dense', units: 64, activation: 'relu' }, { type: 'dropout', p: 0.1 }, { type: 'dense', units: 32, activation: 'relu' }] },
    train: { epochs: 60, batch_size: 32, lr: 0.003 } },
  { key: 'mlp-img', name: 'MLP on pixels', for: 'image', graph: { layers: [
    { type: 'flatten' }, { type: 'dense', units: 256, activation: 'relu' }, { type: 'dropout', p: 0.2 }, { type: 'dense', units: 128, activation: 'relu' }] },
    train: { epochs: 8, batch_size: 128, lr: 0.001 } },
  { key: 'lenet', name: 'LeNet-5 (MNIST)', for: 'image', graph: { layers: [
    { type: 'conv', filters: 6, kernel: 5, stride: 1, padding: 'same', activation: 'relu' }, { type: 'pool', mode: 'max', size: 2 },
    { type: 'conv', filters: 16, kernel: 5, stride: 1, padding: 'valid', activation: 'relu' }, { type: 'pool', mode: 'max', size: 2 },
    { type: 'flatten' }, { type: 'dense', units: 120, activation: 'relu' }, { type: 'dense', units: 84, activation: 'relu' }] },
    train: { epochs: 8, batch_size: 128, lr: 0.001 } },
  { key: 'cnn', name: 'Small CNN (CIFAR)', for: 'image', graph: { layers: [
    { type: 'conv', filters: 32, kernel: 3, stride: 1, padding: 'same', activation: 'relu' }, { type: 'batchnorm' },
    { type: 'conv', filters: 32, kernel: 3, stride: 1, padding: 'same', activation: 'relu' }, { type: 'pool', mode: 'max', size: 2 },
    { type: 'dropout', p: 0.2 },
    { type: 'conv', filters: 64, kernel: 3, stride: 1, padding: 'same', activation: 'relu' }, { type: 'batchnorm' },
    { type: 'conv', filters: 64, kernel: 3, stride: 1, padding: 'same', activation: 'relu' }, { type: 'pool', mode: 'max', size: 2 },
    { type: 'dropout', p: 0.3 }, { type: 'flatten' }, { type: 'dense', units: 128, activation: 'relu' }, { type: 'dropout', p: 0.4 }] },
    train: { epochs: 15, batch_size: 128, lr: 0.001, augment: 'flip_shift' } },
  { key: 'resnet', name: 'Mini-ResNet', for: 'image', graph: { layers: [
    { type: 'conv', filters: 32, kernel: 3, stride: 1, padding: 'same', activation: 'relu' }, { type: 'batchnorm' },
    { type: 'residual', activation: 'relu', layers: [
      { type: 'conv', filters: 32, kernel: 3, stride: 1, padding: 'same', activation: 'relu' }, { type: 'batchnorm' },
      { type: 'conv', filters: 32, kernel: 3, stride: 1, padding: 'same', activation: 'none' }, { type: 'batchnorm' }] },
    { type: 'residual', activation: 'relu', layers: [
      { type: 'conv', filters: 64, kernel: 3, stride: 2, padding: 'same', activation: 'relu' }, { type: 'batchnorm' },
      { type: 'conv', filters: 64, kernel: 3, stride: 1, padding: 'same', activation: 'none' }, { type: 'batchnorm' }] },
    { type: 'residual', activation: 'relu', layers: [
      { type: 'conv', filters: 128, kernel: 3, stride: 2, padding: 'same', activation: 'relu' }, { type: 'batchnorm' },
      { type: 'conv', filters: 128, kernel: 3, stride: 1, padding: 'same', activation: 'none' }, { type: 'batchnorm' }] },
    { type: 'globalpool', mode: 'avg' }] },
    train: { epochs: 15, batch_size: 128, lr: 0.003, optimizer: 'adamw', weight_decay: 0.0005, scheduler: 'onecycle', augment: 'flip_shift' } },
]

export const fmtShape = (s: number[]) => s.join('×')
export const fmtParams = (n: number) => n >= 1e6 ? `${(n / 1e6).toFixed(2)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} k` : String(n)

export function LayerEditor({ graph, onChange, infer }: {
  graph: NetGraph; onChange: (g: NetGraph) => void; infer: InferResult | null
}) {
  const rows = infer?.ok ? infer.layers : []
  const errPath = infer && !infer.ok ? infer.path : null
  return (
    <div className="layers">
      <div className="layer-io muted small">Input {infer ? fmtShape(infer.input) : '…'}</div>
      <LayerList layers={graph.layers} onChange={(layers) => onChange({ layers })} rows={rows} prefix=""
        errPath={errPath} types={Object.keys(DEFAULTS)} />
      {rows.length > 0 && rows[rows.length - 1].type === 'head' && (
        <div className="layer-card head">
          <span className="layer-dot" style={{ background: col(LAYER_INFO.head.color) }} />
          <strong>Output</strong>
          <span className="muted small">{rows[rows.length - 1].flatten ? 'flatten, then ' : ''}dense → {fmtShape(rows[rows.length - 1].shape)}</span>
          <span className="right muted small">{fmtParams(rows[rows.length - 1].params)}</span>
        </div>
      )}
      {infer && !infer.ok && <p className="error">Layer {infer.path}: {infer.error}</p>}
    </div>
  )
}

function LayerList({ layers, onChange, rows, prefix, errPath, types }: {
  layers: NetLayer[]; onChange: (l: NetLayer[]) => void; rows: InferRow[]; prefix: string; errPath: string | null
  types: string[]
}) {
  const set = (i: number, l: NetLayer) => onChange(layers.map((x, j) => (j === i ? l : x)))
  const move = (i: number, d: number) => {
    const j = i + d
    if (j < 0 || j >= layers.length) return
    const next = [...layers]
    ;[next[i], next[j]] = [next[j], next[i]]
    onChange(next)
  }
  const remove = (i: number) => onChange(layers.filter((_, j) => j !== i))
  const add = (t: string, at = layers.length) => {
    const next = [...layers]
    next.splice(at, 0, structuredClone(DEFAULTS[t]))
    onChange(next)
  }
  return (
    <>
      {layers.map((l, i) => {
        const path = prefix ? `${prefix}.${i + 1}` : String(i + 1)
        const row = rows.find((r) => r.path === path)
        const info = LAYER_INFO[l.type]
        return (
          <div key={i} className={`layer-card${errPath === path ? ' bad' : ''}${l.type === 'residual' ? ' residual' : ''}`}>
            <div className="layer-head">
              <span className="layer-dot" style={{ background: col(info.color) }} />
              <strong title={info.hint}>{path} · {info.name}</strong>
              <span className="muted small">{row ? `→ ${fmtShape(row.shape)}` : ''}{row?.projection ? ' (shortcut with projection)' : ''}</span>
              <span className="right muted small">{row && row.params ? fmtParams(row.params) : ''}</span>
              <span className="layer-tools">
                <button className="icon" title="Move up" onClick={() => move(i, -1)} disabled={i === 0}>↑</button>
                <button className="icon" title="Move down" onClick={() => move(i, 1)} disabled={i === layers.length - 1}>↓</button>
                <button className="icon" title="Remove" onClick={() => remove(i)}>✕</button>
              </span>
            </div>
            <LayerFields layer={l} onChange={(x) => set(i, x)} />
            {l.type === 'residual' && (
              <div className="residual-body">
                <LayerList layers={l.layers} onChange={(inner) => set(i, { ...l, layers: inner })}
                  rows={row?.children ?? []} prefix={path} errPath={errPath} types={INNER_TYPES} />
              </div>
            )}
          </div>
        )
      })}
      <AddLayer types={types} onAdd={(t) => add(t)} />
    </>
  )
}

function AddLayer({ types, onAdd }: { types: string[]; onAdd: (t: string) => void }) {
  return (
    <div className="add-layer">
      <span className="muted small">Add a layer:</span>
      {types.map((t) => (
        <button key={t} className="chip" title={LAYER_INFO[t].hint} onClick={() => onAdd(t)}>
          <span className="layer-dot" style={{ background: col(LAYER_INFO[t].color) }} />{LAYER_INFO[t].name}
        </button>
      ))}
    </div>
  )
}

function num(v: string, fallback: number) {
  const n = Number(v)
  return Number.isFinite(n) ? n : fallback
}

function LayerFields({ layer: l, onChange }: { layer: NetLayer; onChange: (l: NetLayer) => void }) {
  const actSel = (value: Activation, set: (a: Activation) => void) => (
    <label>activation
      <select value={value} onChange={(e) => set(e.target.value as Activation)}>
        {ACTS.map((a) => <option key={a}>{a}</option>)}
      </select>
    </label>
  )
  switch (l.type) {
    case 'dense':
      return (
        <div className="layer-fields">
          <label>neurons<input type="number" min={1} max={8192} value={l.units} onChange={(e) => onChange({ ...l, units: num(e.target.value, 64) })} /></label>
          {actSel(l.activation, (a) => onChange({ ...l, activation: a }))}
        </div>
      )
    case 'conv':
      return (
        <div className="layer-fields">
          <label>filters<input type="number" min={1} max={1024} value={l.filters} onChange={(e) => onChange({ ...l, filters: num(e.target.value, 32) })} /></label>
          <label>kernel<input type="number" min={1} max={11} value={l.kernel} onChange={(e) => onChange({ ...l, kernel: num(e.target.value, 3) })} /></label>
          <label>stride<input type="number" min={1} max={4} value={l.stride} onChange={(e) => onChange({ ...l, stride: num(e.target.value, 1) })} /></label>
          <label>padding
            <select value={l.padding} onChange={(e) => onChange({ ...l, padding: e.target.value as 'same' | 'valid' })}>
              <option value="same">same</option><option value="valid">valid</option>
            </select>
          </label>
          {actSel(l.activation, (a) => onChange({ ...l, activation: a }))}
        </div>
      )
    case 'pool':
      return (
        <div className="layer-fields">
          <label>type<select value={l.mode} onChange={(e) => onChange({ ...l, mode: e.target.value as 'max' | 'avg' })}><option>max</option><option>avg</option></select></label>
          <label>window<input type="number" min={2} max={4} value={l.size} onChange={(e) => onChange({ ...l, size: num(e.target.value, 2) })} /></label>
        </div>
      )
    case 'globalpool':
      return (
        <div className="layer-fields">
          <label>type<select value={l.mode} onChange={(e) => onChange({ ...l, mode: e.target.value as 'max' | 'avg' })}><option>avg</option><option>max</option></select></label>
        </div>
      )
    case 'dropout':
      return (
        <div className="layer-fields">
          <label>probability<input type="number" min={0} max={0.9} step={0.05} value={l.p} onChange={(e) => onChange({ ...l, p: num(e.target.value, 0.25) })} /></label>
        </div>
      )
    case 'activation':
      return <div className="layer-fields">{actSel(l.activation, (a) => onChange({ ...l, activation: a }))}</div>
    case 'residual':
      return <div className="layer-fields">{actSel(l.activation, (a) => onChange({ ...l, activation: a }))}<span className="muted small">after adding the shortcut</span></div>
    default:
      return null
  }
}
