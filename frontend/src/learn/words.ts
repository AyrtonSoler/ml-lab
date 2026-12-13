import { mulberry32 } from './figure'

/** Word vectors from co-occurrence counts, for the embeddings figure. A small corpus is generated from sentence
 *  templates; each word gets a vector from the words around it (positive pointwise mutual information, reduced
 *  with an SVD). The categories are only used to color the map: the method never sees them. */

export type Cat = 'animal' | 'food' | 'city' | 'color' | 'number' | 'verb'
export const CATS: Cat[] = ['animal', 'food', 'city', 'color', 'number', 'verb']

const VOCAB: Record<'en' | 'es', Record<Cat, string[]>> = {
  en: {
    animal: ['cat', 'dog', 'horse', 'donkey', 'pig', 'rabbit'],
    food: ['bread', 'rice', 'apples', 'cheese', 'soup', 'carrots'],
    city: ['Paris', 'Tokyo', 'Lima', 'Cairo', 'Oslo', 'Quito'],
    color: ['red', 'blue', 'green', 'yellow', 'black', 'white'],
    number: ['two', 'three', 'four', 'five', 'six', 'seven'],
    verb: ['eats', 'likes', 'wants', 'buys', 'cooks', 'shares'],
  },
  es: {
    animal: ['gato', 'perro', 'caballo', 'burro', 'cerdo', 'conejo'],
    food: ['pan', 'arroz', 'manzanas', 'queso', 'sopa', 'zanahorias'],
    city: ['París', 'Tokio', 'Lima', 'El Cairo', 'Oslo', 'Quito'],
    color: ['rojo', 'azul', 'verde', 'amarillo', 'negro', 'blanco'],
    number: ['dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete'],
    verb: ['come', 'quiere', 'compra', 'cocina', 'comparte', 'prefiere'],
  },
}

type Tpl = (p: (c: Cat) => string) => string[]
const TEMPLATES: Record<'en' | 'es', Tpl[]> = {
  en: [
    (p) => ['the', p('animal'), p('verb'), p('food')],
    (p) => ['my', 'friend', p('verb'), p('food'), 'in', p('city')],
    (p) => ['the', p('animal'), 'sleeps', 'in', p('city')],
    (p) => ['we', 'flew', 'to', p('city'), 'last', 'year'],
    (p) => ['she', 'lives', 'in', p('city')],
    (p) => ['a', p('color'), 'car'],
    (p) => ['the', 'wall', 'is', p('color')],
    (p) => ['she', 'painted', 'it', p('color')],
    (p) => ['I', 'saw', p('number'), 'birds'],
    (p) => ['it', 'costs', p('number'), 'dollars'],
    (p) => ['we', 'waited', p('number'), 'hours'],
    (p) => ['the', p('animal'), 'runs', 'fast'],
  ],
  es: [
    (p) => ['el', p('animal'), p('verb'), p('food')],
    (p) => ['mi', 'amiga', p('verb'), p('food'), 'en', p('city')],
    (p) => ['el', p('animal'), 'duerme', 'en', p('city')],
    (p) => ['volamos', 'a', p('city'), 'el', 'año', 'pasado'],
    (p) => ['ella', 'vive', 'en', p('city')],
    (p) => ['un', 'coche', p('color')],
    (p) => ['el', 'coche', 'es', p('color')],
    (p) => ['lo', 'pintó', 'de', p('color')],
    (p) => ['vi', p('number'), 'pájaros'],
    (p) => ['cuesta', p('number'), 'dólares'],
    (p) => ['esperamos', p('number'), 'horas'],
    (p) => ['el', p('animal'), 'corre', 'rápido'],
  ],
}

/** Templates tied to particular words, so that words inside a category differ too: pets and farm animals, fruit and
 *  dishes, cities by continent, colors with their usual objects, numbers next to their neighbors. */
const SPECIFIC: Record<'en' | 'es', ((r: () => number) => string[])[]> = {
  en: [
    (r) => ['we', 'feed', 'the', pickOf(r, ['cat', 'dog', 'rabbit']), 'at', 'home'],
    (r) => ['the', pickOf(r, ['cat', 'dog', 'rabbit']), 'sleeps', 'on', 'the', 'sofa'],
    (r) => ['the', 'farmer', 'feeds', 'the', pickOf(r, ['horse', 'donkey', 'pig'])],
    (r) => ['the', pickOf(r, ['horse', 'donkey', 'pig']), 'stands', 'in', 'the', 'field'],
    (r) => ['fresh', pickOf(r, ['apples', 'carrots']), 'from', 'the', 'market'],
    (r) => ['hot', pickOf(r, ['soup', 'rice', 'bread']), 'for', 'dinner'],
    (r) => [pickOf(r, ['Paris', 'Oslo']), 'is', 'in', 'Europe'],
    (r) => [pickOf(r, ['Lima', 'Quito']), 'is', 'in', 'South', 'America'],
    (r) => [pickOf(r, ['Tokyo', 'Cairo']), 'is', 'very', 'hot', 'in', 'summer'],
    (r) => { const [c, o] = pickOf(r, [['blue', 'sky'], ['green', 'grass'], ['white', 'snow'], ['black', 'night'], ['red', 'apples'], ['yellow', 'sun']]); return ['the', 'color', 'of', 'the', o, 'is', c] },
    (r) => { const k = Math.floor(r() * 5), n = ['two', 'three', 'four', 'five', 'six', 'seven']; return [n[k], 'or', n[k + 1], 'days'] },
  ],
  es: [
    (r) => ['le', 'damos', 'de', 'comer', 'al', pickOf(r, ['gato', 'perro', 'conejo']), 'en', 'casa'],
    (r) => ['el', pickOf(r, ['gato', 'perro', 'conejo']), 'duerme', 'en', 'el', 'sofá'],
    (r) => ['el', 'granjero', 'alimenta', 'al', pickOf(r, ['caballo', 'burro', 'cerdo'])],
    (r) => ['el', pickOf(r, ['caballo', 'burro', 'cerdo']), 'está', 'en', 'el', 'campo'],
    (r) => [pickOf(r, ['manzanas', 'zanahorias']), 'frescas', 'del', 'mercado'],
    (r) => [pickOf(r, ['sopa', 'arroz', 'pan']), 'caliente', 'para', 'la', 'cena'],
    (r) => [pickOf(r, ['París', 'Oslo']), 'está', 'en', 'Europa'],
    (r) => [pickOf(r, ['Lima', 'Quito']), 'está', 'en', 'Sudamérica'],
    (r) => ['en', pickOf(r, ['Tokio', 'El Cairo']), 'hace', 'mucho', 'calor', 'en', 'verano'],
    (r) => { const [c, a, o] = pickOf(r, [['azul', 'del', 'cielo'], ['verde', 'del', 'pasto'], ['blanco', 'de la', 'nieve'], ['negro', 'de la', 'noche'], ['rojo', 'de las', 'manzanas'], ['amarillo', 'del', 'sol']]); return ['el', 'color', ...a.split(' '), o, 'es', c] },
    (r) => { const k = Math.floor(r() * 5), n = ['dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete']; return [n[k], 'o', n[k + 1], 'días'] },
  ],
}
function pickOf<T>(r: () => number, xs: T[]) { return xs[Math.floor(r() * xs.length)] }

export function corpus(lang: 'en' | 'es', n: number, seed: number) {
  const r = mulberry32(seed), V = VOCAB[lang], T = TEMPLATES[lang], S = SPECIFIC[lang]
  const pick = (c: Cat) => V[c][Math.floor(r() * V[c].length)]
  return Array.from({ length: n }, () => (r() < 0.55 ? T[Math.floor(r() * T.length)](pick) : S[Math.floor(r() * S.length)](r)))
}

export type WordVec = { word: string; cat: Cat; v: number[]; xy: [number, number] }

/** Vectors of `dims` numbers for the category words, from a corpus of `n` sentences, plus a 2D view of them. */
export function wordVectors(lang: 'en' | 'es', n = 3000, dims = 16, seed = 4, window = 2): WordVec[] {
  const sents = corpus(lang, n, seed)
  const ids = new Map<string, number>()
  for (const s of sents) for (const w of s) if (!ids.has(w)) ids.set(w, ids.size)
  const N = ids.size, C = Array.from({ length: N }, () => new Float64Array(N))
  for (const s of sents) s.forEach((w, i) => {
    for (let j = Math.max(0, i - window); j <= Math.min(s.length - 1, i + window); j++) if (j !== i) C[ids.get(w)!][ids.get(s[j])!]++
  })
  const row = C.map((r) => r.reduce((a, b) => a + b, 0)), total = row.reduce((a, b) => a + b, 0)
  const M = C.map((r, i) => Array.from(r, (c, j) => (c > 0 ? Math.max(0, Math.log((c * total) / (row[i] * row[j]))) : 0)))
  const words = CATS.flatMap((c) => VOCAB[lang][c].map((w) => ({ w, c })))
  const X = words.map(({ w }) => M[ids.get(w)!])
  const U = topComponents(X, dims)
  const vecs = X.map((x) => U.map((u) => dot(x, u)))
  const xy = tsne(vecs.map((a) => vecs.map((b) => 1 - cosine(a, b))))
  return words.map(({ w, c }, i) => ({ word: w, cat: c, v: vecs[i], xy: xy[i] }))
}

/** A small t-SNE: places points in 2D so that near neighbors (by the given distances) stay near. */
function tsne(D: number[][], perplexity = 5, iters = 600, seed = 2): [number, number][] {
  const n = D.length, P = Array.from({ length: n }, () => new Float64Array(n))
  for (let i = 0; i < n; i++) {
    let lo = 1e-3, hi = 1e4, beta = 1
    for (let t = 0; t < 60; t++) {
      let sum = 0, H = 0
      for (let j = 0; j < n; j++) if (j !== i) { const p = Math.exp(-D[i][j] * beta); P[i][j] = p; sum += p }
      for (let j = 0; j < n; j++) if (j !== i) { P[i][j] /= sum || 1; if (P[i][j] > 1e-12) H -= P[i][j] * Math.log(P[i][j]) }
      if (H > Math.log(perplexity)) { lo = beta; beta = hi > 1e3 ? beta * 2 : (beta + hi) / 2 } else { hi = beta; beta = (beta + lo) / 2 }
    }
  }
  const Q = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (P[i][j] + P[j][i]) / (2 * n)))
  const r = mulberry32(seed)
  const Y = Array.from({ length: n }, () => [(r() - 0.5) * 1e-2, (r() - 0.5) * 1e-2])
  const vel = Array.from({ length: n }, () => [0, 0])
  for (let it = 0; it < iters; it++) {
    const exag = it < 100 ? 4 : 1
    let Z = 0
    const num = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => {
      if (i === j) return 0
      const v = 1 / (1 + (Y[i][0] - Y[j][0]) ** 2 + (Y[i][1] - Y[j][1]) ** 2); Z += v; return v
    }))
    for (let i = 0; i < n; i++) {
      let gx = 0, gy = 0
      for (let j = 0; j < n; j++) if (j !== i) {
        const m = 4 * (exag * Q[i][j] - num[i][j] / Z) * num[i][j]
        gx += m * (Y[i][0] - Y[j][0]); gy += m * (Y[i][1] - Y[j][1])
      }
      const mom = it < 250 ? 0.5 : 0.8
      vel[i][0] = mom * vel[i][0] - 30 * gx; vel[i][1] = mom * vel[i][1] - 30 * gy
    }
    for (let i = 0; i < n; i++) { Y[i][0] += vel[i][0]; Y[i][1] += vel[i][1] }
  }
  return Y.map(([x, y]) => [x, y])
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s }
/** Top right-singular vectors of X (rows are samples), by power iteration with deflation. */
function topComponents(X: ArrayLike<number>[], k: number) {
  const d = X[0].length, r = mulberry32(1), out: number[][] = []
  for (let c = 0; c < k; c++) {
    let u = Array.from({ length: d }, () => r() - 0.5)
    for (let it = 0; it < 200; it++) {
      const xu = X.map((x) => dot(x, u))
      const next = new Array(d).fill(0)
      X.forEach((x, i) => { for (let j = 0; j < d; j++) next[j] += xu[i] * x[j] })
      for (const p of out) { const pr = dot(next, p); for (let j = 0; j < d; j++) next[j] -= pr * p[j] }
      const norm = Math.hypot(...next) || 1
      u = next.map((v) => v / norm)
    }
    out.push(u)
  }
  return out
}

export const cosine = (a: number[], b: number[]) => dot(a, b) / (Math.hypot(...a) * Math.hypot(...b) || 1)
