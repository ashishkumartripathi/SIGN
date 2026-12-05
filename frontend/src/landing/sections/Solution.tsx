import Reveal from '../../components/Reveal'
import { Section, SectionHead } from '../../components/Section'

const PILLARS = [
  {
    title: 'One deterministic path',
    body: 'Camera frames and uploaded images enter the same detector, the same crop, the same classifier and the same decision rule. A handshape always maps to exactly one character — never a random pick from a list of synonyms.',
  },
  {
    title: 'Rejection is part of the model',
    body: 'Acceptance requires both a high top score and a clear lead over the runner-up. When either is missing, the result is reported as uncertain or unknown, and nothing is inserted into your text.',
  },
  {
    title: 'The text stays yours',
    body: 'Committed letters are ordinary editable text. Undo, clear, copy, or just type — the transcript is an input box, not a read-only feed.',
  },
]

export default function Solution() {
  return (
    <Section id="solution" tone="card" className="border-y border-line">
      <div className="grid gap-14 lg:grid-cols-[1fr_0.85fr] lg:items-center lg:gap-20">
        <div>
          <SectionHead
            eyebrow="The solution"
            index="02"
            title={
              <>
                A handshape in,
                <br />
                <span className="italic">a character</span> out.
              </>
            }
            intro="Signary recognises static fingerspelling handshapes and builds text from them, one confirmed gesture at a time."
          />

          <dl className="mt-10 grid gap-0">
            {PILLARS.map((pillar, i) => (
              <Reveal key={pillar.title} delay={i * 0.05} className="border-t border-line py-6 first:border-t-0 first:pt-0">
                <dt className="text-[1.05rem] font-medium text-ink">{pillar.title}</dt>
                <dd className="mt-2 max-w-[54ch] text-[0.95rem] leading-relaxed text-ink-muted text-pretty">{pillar.body}</dd>
              </Reveal>
            ))}
          </dl>
        </div>

        <Reveal delay={0.1}>
          <figure className="relative">
            <div className="card overflow-hidden p-6 sm:p-7">
              <div className="flex items-center justify-between">
                <span className="label-mono">Recognition → transcript</span>
                <span className="rounded-full border border-line bg-paper px-2 py-0.5 font-mono text-[9px] uppercase tracking-[0.12em] text-ink-faint">
                  Illustration
                </span>
              </div>

              <div className="mt-6 flex items-end gap-2.5">
                {['A', 'M', 'I', 'R'].map((letter, i) => (
                  <div
                    key={letter}
                    className={`flex h-14 w-12 items-center justify-center rounded-xl border text-[1.4rem] ${
                      i === 3
                        ? 'border-forest-300 bg-forest-50 text-forest-700 shadow-card'
                        : 'border-line bg-paper text-ink-soft'
                    }`}
                    style={{ fontFamily: 'var(--font-display, serif)' }}
                  >
                    {letter}
                  </div>
                ))}
                <div className="ml-1 flex h-14 flex-1 items-center gap-1.5 rounded-xl border border-dashed border-line-strong px-3">
                  <span className="h-1.5 w-1.5 rounded-full bg-forest-400" />
                  <span className="h-1.5 w-1.5 rounded-full bg-forest-300" />
                  <span className="h-1.5 w-1.5 rounded-full bg-line-strong" />
                </div>
              </div>

              <div className="mt-3 flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.12em] text-ink-faint">
                <span>frame 042 · M · conf 0.94</span>
                <span className="text-forest-500">2 / 3 to commit</span>
              </div>

              <div className="mt-6 rounded-xl border border-line bg-paper p-4">
                <span className="label-mono">Transcript</span>
                <p className="mt-2 min-h-[2.75rem] text-[1.05rem] leading-relaxed tracking-[0.04em] text-ink">
                  A M I R<span className="ml-0.5 inline-block h-[1.1em] w-[2px] translate-y-[2px] animate-breathe bg-forest-500 align-middle" />
                </p>
              </div>

              <p className="mt-4 text-[0.78rem] leading-relaxed text-ink-faint">
                A drawn example of the interface, not a live prediction. Try the real recogniser below.
              </p>
            </div>
          </figure>
        </Reveal>
      </div>
    </Section>
  )
}
