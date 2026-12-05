import { Link } from 'react-router-dom'
import Logo from '../../components/Logo'

const COLUMNS = [
  {
    title: 'Product',
    links: [
      { label: 'Launch application', to: '/app', internal: true },
      { label: 'Features', href: '/#features' },
      { label: 'Limitations', href: '/#limitations' },
      { label: 'Technology', href: '/#technology' },
    ],
  },
  {
    title: 'Documentation',
    links: [
      { label: 'Model card', href: '/docs/AI_MODEL_CARD.md' },
      { label: 'API reference', href: '/api/docs' },
      { label: 'Architecture', href: '/docs/ARCHITECTURE.md' },
      { label: 'Testing report', href: '/docs/TESTING_REPORT.md' },
    ],
  },
  {
    title: 'Legal & privacy',
    links: [
      { label: 'Security & privacy', href: '/docs/SECURITY_AND_PRIVACY.md' },
      { label: 'Third-party notices', href: '/docs/THIRD_PARTY_NOTICES.md' },
      { label: 'Licence (MIT)', href: '/LICENSE' },
    ],
  },
]

export default function Footer() {
  return (
    <footer className="border-t border-line bg-paper-deep/60">
      <div className="container-page py-14">
        <div className="grid gap-10 sm:grid-cols-2 lg:grid-cols-[1.4fr_1fr_1fr_1fr]">
          <div>
            <Logo />
            <p className="mt-4 max-w-[30ch] text-[0.85rem] leading-relaxed text-ink-muted">
              Static hand-gesture recognition with honest confidence and zero-retention live
              inference, running locally on FastAPI and MediaPipe.
            </p>
            <p className="mt-5 font-mono text-[10px] uppercase tracking-[0.12em] text-ink-faint">
              Local inference · zero /predict retention · operator-gated dataset
            </p>
          </div>

          {COLUMNS.map((column) => (
            <nav key={column.title} aria-label={column.title}>
              <h3 className="font-mono text-[10px] uppercase tracking-[0.14em] text-ink-faint">{column.title}</h3>
              <ul className="mt-4 grid gap-2.5">
                {column.links.map((link) =>
                  'to' in link ? (
                    <li key={link.label}>
                      <Link to={link.to!} className="text-[0.85rem] text-ink-soft transition-colors hover:text-forest-600">
                        {link.label}
                      </Link>
                    </li>
                  ) : (
                    <li key={link.label}>
                      <a href={link.href} className="text-[0.85rem] text-ink-soft transition-colors hover:text-forest-600">
                        {link.label}
                      </a>
                    </li>
                  ),
                )}
              </ul>
            </nav>
          ))}
        </div>

        <div className="mt-12 flex flex-col gap-3 border-t border-line pt-6 sm:flex-row sm:items-center sm:justify-between">
          <p className="font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint">
            © {new Date().getFullYear()} Signary · a static-gesture recogniser, not a sign-language translator
          </p>
          <p className="font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint">
            Includes MIT-licensed components · see third-party notices
          </p>
        </div>
      </div>
    </footer>
  )
}

