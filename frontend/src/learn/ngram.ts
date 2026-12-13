import { mulberry32 } from './figure'

/** A character n-gram language model for the sampling figure: counts which character follows each run of
 *  characters in a short text, and backs off to shorter runs when a context was never seen. */

export const TEXT: Record<'en' | 'es', string> = {
  en: `The town sits at the end of a long road, where the land runs out and the sea begins. In the morning the boats go out before the sun is up, and by noon the harbor is quiet. The old men sit on the wall and talk about the weather. They say the wind will turn, and sometimes it does. The children walk to school along the water, and on the way they count the boats that are still out. When the boats come back in the evening, the whole town comes down to the harbor to see what the sea has given them. Some days it is a lot, and some days it is very little. The baker opens early and closes late. Her bread is the best on the coast, and people come from the next town to buy it. She says the secret is time: the dough sits all night and rises slowly, and slow bread tastes better. In the winter the storms come in from the west, and the waves climb over the wall. Then the boats stay in, the shops close early, and the town waits. In the summer the days are long and the water is warm, and visitors come to sit on the beach and eat fish by the sea. The town is small, but it is never empty. There is always someone on the road, someone at the harbor, someone at the bakery door. The people who live here say they would not live anywhere else. They know the sea is not always kind, but they know it well, and they know the town will still be here when the storm is over.`,
  es: `El pueblo está al final de un camino largo, donde se acaba la tierra y empieza el mar. En la mañana las lanchas salen antes de que salga el sol, y al mediodía el puerto está tranquilo. Los viejos se sientan en el muro y hablan del clima. Dicen que el viento va a cambiar, y a veces cambia. Los niños caminan a la escuela junto al agua, y en el camino cuentan las lanchas que siguen afuera. Cuando las lanchas regresan en la tarde, todo el pueblo baja al puerto a ver lo que el mar les dio. Algunos días es mucho, y algunos días es muy poco. La panadera abre temprano y cierra tarde. Su pan es el mejor de la costa, y la gente viene del pueblo de al lado a comprarlo. Ella dice que el secreto es el tiempo: la masa reposa toda la noche y sube despacio, y el pan lento sabe mejor. En el invierno las tormentas llegan del oeste, y las olas pasan por encima del muro. Entonces las lanchas se quedan, las tiendas cierran temprano, y el pueblo espera. En el verano los días son largos y el agua está tibia, y los visitantes vienen a sentarse en la playa y a comer pescado junto al mar. El pueblo es chico, pero nunca está vacío. Siempre hay alguien en el camino, alguien en el puerto, alguien en la puerta de la panadería. La gente que vive aquí dice que no viviría en ningún otro lugar. Saben que el mar no siempre es amable, pero lo conocen bien, y saben que el pueblo va a seguir aquí cuando pase la tormenta.`,
}

export class NGram {
  order: number
  private counts: Map<string, Map<string, number>>[] = []
  constructor(text: string, order = 4) {
    this.order = order
    for (let k = 0; k < order; k++) {
      const m = new Map<string, Map<string, number>>()
      for (let i = k; i < text.length; i++) {
        const ctx = text.slice(i - k, i), c = text[i]
        if (!m.has(ctx)) m.set(ctx, new Map())
        const row = m.get(ctx)!
        row.set(c, (row.get(c) ?? 0) + 1)
      }
      this.counts.push(m)
    }
  }

  /** Probabilities of the next character after `text`, from the longest context that was seen, most likely first. */
  next(text: string): { probs: [string, number][]; used: number } {
    for (let k = this.order - 1; k >= 0; k--) {
      const row = this.counts[k].get(text.slice(text.length - k))
      if (row && (k === 0 || text.length >= k)) {
        const total = [...row.values()].reduce((a, b) => a + b, 0)
        return { probs: [...row.entries()].map(([c, n]) => [c, n / total] as [string, number]).sort((a, b) => b[1] - a[1]), used: k }
      }
    }
    return { probs: [], used: 0 }
  }
}

/** Apply a temperature and a top-k cut to a list of probabilities (k = 0 keeps everything). */
export function reshape(probs: [string, number][], temperature: number, k: number): [string, number][] {
  const kept = k > 0 ? probs.slice(0, k) : probs
  const w = kept.map(([c, p]) => [c, Math.pow(p, 1 / temperature)] as [string, number])
  const s = w.reduce((a, [, v]) => a + v, 0)
  return w.map(([c, v]) => [c, v / s])
}

export function generate(m: NGram, prompt: string, n: number, temperature: number, k: number, seed: number) {
  const r = mulberry32(seed)
  let out = prompt
  for (let i = 0; i < n; i++) {
    const ps = reshape(m.next(out).probs, temperature, k)
    let u = r(), c = ps[ps.length - 1]?.[0] ?? ' '
    for (const [ch, p] of ps) { if ((u -= p) <= 0) { c = ch; break } }
    out += c
  }
  return out.slice(prompt.length)
}
