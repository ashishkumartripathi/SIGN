import { Link } from 'react-router-dom'
import Reveal from '../../components/Reveal'

export default function FinalCTA() {
  return (
    <section className="relative overflow-hidden bg-forest-700 py-20 text-paper-card sm:py-24">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-[0.16]"
        style={{
          backgroundImage:
            'radial-gradient(circle at 22% 28%, rgba(246,244,239,0.9) 0.9px, transparent 1px), radial-gradient(circle at 74% 62%, rgba(246,244,239,0.7) 0.9px, transparent 1px)',
          backgroundSize: '42px 42px, 66px 66px',
        }}
      />
      <div className="container-page relative">
        <div className="flex flex-col items-start justify-between gap-10 lg:flex-row lg:items-end">
          <Reveal className="max-w-[36rem]">
            <span className="eyebrow !text-forest-200">Ready when you are</span>
            <h2 className="mt-4 text-display-lg text-paper-card text-balance">
              Open the camera.
              <br />
              <span className="italic text-forest-100">Start spelling.</span>
            </h2>
            <p className="mt-5 max-w-[46ch] text-[0.98rem] leading-relaxed text-forest-100 text-pretty">
              No account, no upload queue, no cloud round-trip. The application talks to the
              recogniser on your own machine.
            </p>
          </Reveal>

          <Reveal delay={0.08} className="flex flex-col items-start gap-3">
            <Link
              to="/app"
              className="btn group bg-paper text-forest-800 hover:bg-paper-card hover:shadow-lift"
            >
              Launch application
              <svg width="15" height="15" viewBox="0 0 15 15" fill="none" aria-hidden="true" className="transition-transform duration-300 group-hover:translate-x-0.5">
                <path d="M2.5 7.5h9M8 3.5l4 4-4 4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </Link>
            <a
              href="#features"
              className="text-[0.8rem] text-forest-200 underline decoration-forest-400 underline-offset-4 transition-colors hover:text-paper-card"
            >
              or review the feature list first
            </a>
          </Reveal>
        </div>
      </div>
    </section>
  )
}
