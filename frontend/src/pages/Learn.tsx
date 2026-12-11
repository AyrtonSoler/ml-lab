import { SYLLABUS, findTopic } from '../learn/syllabus'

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
                  {t.ready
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
  return (
    <div className="learn">
      <p className="crumbs"><a href="#/learn">Learn</a>{found && <> / {found.block.title}</>}</p>
      <h1>{found?.topic.title ?? 'Not found'}</h1>
      <p className="muted">This topic is not written yet.</p>
    </div>
  )
}
