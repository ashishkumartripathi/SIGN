import { Suspense } from 'react'
import Reveal from '../components/Reveal'
import { Section, SectionHead } from '../components/Section'
import LiveDemo from './LiveDemo'
import Nav from './Nav'
import Features from './sections/Features'
import FinalCTA from './sections/FinalCTA'
import Footer from './sections/Footer'
import Hero from './sections/Hero'
import HowItWorks from './sections/HowItWorks'
import Limitations from './sections/Limitations'
import Problem from './sections/Problem'
import Solution from './sections/Solution'
import Technology from './sections/Technology'

export default function LandingPage() {
  return (
    <>
      <Nav />
      <main id="main">
        <Hero />
        <Problem />
        <Solution />
        <HowItWorks />

        <Section id="demo" tone="card" className="border-y border-line">
          <div className="grid gap-10 lg:grid-cols-[0.72fr_1.28fr] lg:items-start lg:gap-14">
            <div className="lg:sticky lg:top-28">
              <SectionHead
                eyebrow="Try it now"
                index="04b"
                title={
                  <>
                    The real model,
                    <br />
                    <span className="italic">not a mock-up</span>.
                  </>
                }
                intro="Upload a photograph or switch on your camera. Every result below comes back from the running API — the same endpoints the application uses."
              />
              <ul className="mt-7 grid gap-2.5">
                {[
                  'No bundled sample results, no scripted captions',
                  'Failures are shown as failures',
                  'Rejection reasons are surfaced, not hidden',
                ].map((item) => (
                  <li key={item} className="flex items-start gap-2.5 text-[0.85rem] text-ink-muted">
                    <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-forest-400" aria-hidden="true" />
                    {item}
                  </li>
                ))}
              </ul>
            </div>

            <Reveal delay={0.06}>
              <Suspense fallback={<div className="card h-[360px] animate-pulse bg-paper" />}>
                <LiveDemo />
              </Suspense>
            </Reveal>
          </div>
        </Section>

        <Features />
        <Technology />
        <Limitations />
        <FinalCTA />
      </main>
      <Footer />
    </>
  )
}
