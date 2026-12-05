import Reveal from '../../components/Reveal'
import { Section, SectionHead } from '../../components/Section'

const FEATURES = [
  {
    title: 'Real camera recognition',
    body: 'Frames are classified as you sign — four requests per second to a local model, with the result drawn on the preview.',
    icon: (
      <>
        <rect x="2.5" y="5.5" width="15" height="11" rx="2.5" stroke="currentColor" strokeWidth="1.3" />
        <circle cx="10" cy="11" r="2.6" stroke="currentColor" strokeWidth="1.3" />
      </>
    ),
  },
  {
    title: 'Image upload',
    body: 'Drop a photo and it goes through the identical detector, crop and classifier. Corrupt, oversized or non-image files are rejected with a specific reason.',
    icon: (
      <>
        <path d="M10 14V4m0 0L6.5 7.5M10 4l3.5 3.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M4 13v2.5A1.5 1.5 0 005.5 17h9a1.5 1.5 0 001.5-1.5V13" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
      </>
    ),
  },
  {
    title: 'Confidence you can read',
    body: 'The accepted score, the margin over the runner-up, and the top five candidates are all visible — no single opaque percentage.',
    icon: (
      <>
        <path d="M3 14.5a7 7 0 1114 0" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
        <path d="M10 14.5l3.2-4.4" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
        <circle cx="10" cy="14.5" r="1.2" fill="currentColor" />
      </>
    ),
  },
  {
    title: 'Hand landmark overlay',
    body: 'The 21 landmarks the detector returned are drawn over your preview, so you can see what the model saw before you trust the letter.',
    icon: (
      <>
        <circle cx="6" cy="6" r="1.6" stroke="currentColor" strokeWidth="1.2" />
        <circle cx="14" cy="9" r="1.6" stroke="currentColor" strokeWidth="1.2" />
        <circle cx="8" cy="14.5" r="1.6" stroke="currentColor" strokeWidth="1.2" />
        <path d="M6 6l8 3M14 9l-6 5.5M8 14.5L6 6" stroke="currentColor" strokeWidth="1.1" opacity="0.6" />
      </>
    ),
  },
  {
    title: 'Stability, not spam',
    body: 'Three consecutive matching results are required before a letter is inserted, and a cooldown stops a held hand from repeating it.',
    icon: (
      <>
        <path d="M4 10h4l2-4 2.5 8L15 10h1" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
      </>
    ),
  },
  {
    title: 'Editable transcript',
    body: 'Undo, clear, copy, or type directly into the output. Spaces and deletion are gestures in the vocabulary, not heuristic guesses.',
    icon: (
      <>
        <path d="M4 5.5h12M4 10h12M4 14.5h7" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
      </>
    ),
  },
]

export default function Features() {
  return (
    <Section id="features" tone="card" className="border-y border-line">
      <SectionHead
        eyebrow="Features"
        index="04"
        title={
          <>
            What it actually
            <br />
            <span className="italic">does</span>.
          </>
        }
        intro="Every item below is implemented and exercised by the test suite. Nothing here is planned or hypothetical."
      />

      <div className="mt-14 grid gap-x-8 gap-y-10 sm:grid-cols-2 lg:grid-cols-3">
        {FEATURES.map((feature, i) => (
          <Reveal key={feature.title} delay={(i % 3) * 0.05} className="group">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-paper text-forest-600 transition-colors duration-300 group-hover:border-forest-200 group-hover:bg-forest-50">
              <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                {feature.icon}
              </svg>
            </div>
            <h3 className="mt-4 text-[1.08rem] text-ink">{feature.title}</h3>
            <p className="mt-2 max-w-[38ch] text-[0.9rem] leading-relaxed text-ink-muted text-pretty">{feature.body}</p>
          </Reveal>
        ))}
      </div>
    </Section>
  )
}
