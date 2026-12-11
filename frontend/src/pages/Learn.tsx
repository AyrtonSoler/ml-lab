import { useEffect } from 'react'
import { ALL_TOPICS, SYLLABUS, findTopic } from '../learn/syllabus'
import { TOPICS } from '../learn/topics'

const LAB_NAMES: Record<string, string> = {
  data: 'Data', 'experiment/classic': 'Classic ML', 'experiment/nets': 'Neural networks', 'experiment/seq': 'Sequences',
  'play/2d': '2D network', 'play/draw': 'Draw a digit', 'play/latent': 'Latent space', 'play/games': 'Games',
}

/** The Learn section: an index of topics, or one topic. */
export function Learn({ topic }: { topic: string }) {
  if (topic) return <TopicPage slug={topic} />
  return (
    <div className="learn">
      <header className="learn-head">
        <h1>Learn</h1>
        <p className="muted">Each topic explains one idea with a figure you can change. Read them in order or jump to
          what you need.</p>
      </header>
      <ol className="blocks">
        {SYLLABUS.map((b) => (
          <li key={b.title}>
            <h2>{b.title}</h2>
            <ul>
              {b.topics.map((t) => (
                <li key={t.slug}>
                  {TOPICS[t.slug]
                    ? <a href={`#/learn/${t.slug}`}>{t.title}</a>
                    : <span className="muted" title="Not written yet">{t.title}</span>}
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
  const found = findTopic(slug)
  const Body = TOPICS[slug]
  useEffect(() => { window.scrollTo(0, 0) }, [slug])
  // Previous and next among the topics that are written.
  const written = ALL_TOPICS.filter((t) => TOPICS[t.slug])
  const at = written.findIndex((t) => t.slug === slug)
  const prev = at > 0 ? written[at - 1] : null
  const next = at >= 0 && at < written.length - 1 ? written[at + 1] : null
  return (
    <article className="learn topic">
      <p className="crumbs"><a href="#/learn">Learn</a>{found && <> / {found.block.title}</>}</p>
      <h1>{found?.topic.title ?? 'Not found'}</h1>
      {Body ? <Body /> : <p className="muted">This topic is not written yet.</p>}
      {(found?.topic.lab || prev || next) && (
        <footer className="topic-foot">
          {found?.topic.lab && (
            <a className="button primary" href={`#/${found.topic.lab}`}>Try it in {LAB_NAMES[found.topic.lab] ?? 'the lab'}</a>
          )}
          <nav>
            {prev && <a href={`#/learn/${prev.slug}`}>← {prev.title}</a>}
            {next && <a className="next" href={`#/learn/${next.slug}`}>{next.title} →</a>}
          </nav>
        </footer>
      )}
    </article>
  )
}
