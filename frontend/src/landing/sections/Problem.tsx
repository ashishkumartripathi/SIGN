import Reveal from '../../components/Reveal'
import { Section, SectionHead } from '../../components/Section'

const POINTS = [
  {
    n: '01',
    title: 'Fingerspelling fills the gaps — and it is the part most people cannot read',
    body: 'Signed languages fingerspell proper nouns, acronyms and technical terms that have no established sign. Fluent signers produce it quickly. Most hearing people never learn to read it, so the exchange often ends in a written note or a phone screen.',
  },
  {
    n: '02',
    title: 'Most hand-gesture demos do not recognise anything',
    body: 'Live camera panes are frequently painted video with scripted captions behind them. If the confidence number moves but no frame is ever classified, the product is a video player. Ours sends real frames to a real model, and every number you see came back from it.',
  },
  {
    n: '03',
    title: 'A confident wrong answer is worse than an honest gap',
    body: 'A thirty-class classifier will always produce a winner. Without a rejection rule it will label an empty room as a letter. Recognising when to stay silent is a feature, not a limitation — so uncertainty is shown, never hidden.',
  },
]

export default function Problem() {
  return (
    <Section id="problem">
      <div className="grid gap-12 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
        <div className="lg:sticky lg:top-28 lg:self-start">
          <SectionHead
            eyebrow="The problem"
            index="01"
            title={
              <>
                Communication breaks
                <br />
                at the <span className="italic">handshape</span>.
              </>
            }
            intro="Not because signed languages are unclear, but because the people on either side of a conversation rarely share the same vocabulary — and almost no tooling closes that gap honestly."
          />
        </div>

        <ul className="grid gap-0">
          {POINTS.map((point, i) => (
            <Reveal as="li" key={point.n} delay={i * 0.06} className="group border-t border-line py-7 first:border-t-0 first:pt-0 lg:first:pt-2">
              <div className="flex gap-5">
                <span className="mt-1 font-mono text-[11px] tracking-[0.14em] text-signal">{point.n}</span>
                <div>
                  <h3 className="max-w-[34ch] text-[1.28rem] leading-snug text-ink">{point.title}</h3>
                  <p className="mt-2.5 max-w-[52ch] text-[0.95rem] leading-relaxed text-ink-muted text-pretty">{point.body}</p>
                </div>
              </div>
            </Reveal>
          ))}
        </ul>
      </div>
    </Section>
  )
}
