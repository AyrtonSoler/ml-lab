import { useEffect } from 'react'
import { LangToggle, tr, useLearnLang } from '../learn/lang'
import { ALL_TOPICS, SYLLABUS, findTopic } from '../learn/syllabus'
import { TOPICS } from '../learn/topics'

// Page names stay in English in both languages: the rest of the app is in English.
const LAB_NAMES: Record<string, string> = {
  data: 'Data', 'experiment/classic': 'Classic ML', 'experiment/nets': 'Neural networks', 'experiment/seq': 'Sequences',
  'play/2d': '2D network', 'play/draw': 'Draw a digit', 'play/latent': 'Latent space', 'play/games': 'Games',
}

/** The Learn section: an index of topics, or one topic. Readable in English or Spanish. */
export function Learn({ topic }: { topic: string }) {
  const lang = useLearnLang()
  if (topic) return <TopicPage slug={topic} />
  const title = (x: { title: string; es: string }) => (lang === 'es' ? x.es : x.title)
  return (
    <div className="learn" lang={lang}>
      <header className="learn-head">
        <div className="learn-title-row"><h1>{tr(lang, 'Learn', 'Aprende')}</h1><LangToggle /></div>
        <p className="muted">{tr(lang,
          'Each topic explains one idea with a figure you can change. Read them in order or jump to what you need.',
          'Cada tema explica una idea con una figura que puedes mover. Léelos en orden o salta al que necesites.')}</p>
      </header>
      <ol className="blocks">
        {SYLLABUS.map((b) => (
          <li key={b.title}>
            <h2>{title(b)}</h2>
            <ul>
              {b.topics.map((t) => (
                <li key={t.slug}>
                  {TOPICS[t.slug]
                    ? <a href={`#/learn/${t.slug}`}>{title(t)}</a>
                    : <span className="muted" title={tr(lang, 'Not written yet', 'Todavía no está escrito')}>{title(t)}</span>}
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
    </div>
  )
}

function TopicPage({ slug }: { slug: string }) {
  const lang = useLearnLang()
  const found = findTopic(slug)
  const Body = TOPICS[slug]
  useEffect(() => { window.scrollTo(0, 0) }, [slug])
  const title = (x: { title: string; es: string }) => (lang === 'es' ? x.es : x.title)
  // Previous and next among the topics that are written.
  const written = ALL_TOPICS.filter((t) => TOPICS[t.slug])
  const at = written.findIndex((t) => t.slug === slug)
  const prev = at > 0 ? written[at - 1] : null
  const next = at >= 0 && at < written.length - 1 ? written[at + 1] : null
  return (
    <article className="learn topic" lang={lang}>
      <div className="learn-title-row">
        <p className="crumbs"><a href="#/learn">{tr(lang, 'Learn', 'Aprende')}</a>{found && <> / {title(found.block)}</>}</p>
        <LangToggle />
      </div>
      <h1>{found ? title(found.topic) : tr(lang, 'Not found', 'No existe')}</h1>
      {Body ? <Body /> : <p className="muted">{tr(lang, 'This topic is not written yet.', 'Este tema todavía no está escrito.')}</p>}
      {(found?.topic.lab || prev || next) && (
        <footer className="topic-foot">
          {found?.topic.lab && (
            <a className="button primary" href={`#/${found.topic.lab}`}>
              {tr(lang, 'Try it in', 'Pruébalo en')} {LAB_NAMES[found.topic.lab] ?? tr(lang, 'the lab', 'el laboratorio')}
            </a>
          )}
          <nav>
            {prev && <a href={`#/learn/${prev.slug}`}>← {title(prev)}</a>}
            {next && <a className="next" href={`#/learn/${next.slug}`}>{title(next)} →</a>}
          </nav>
        </footer>
      )}
    </article>
  )
}
