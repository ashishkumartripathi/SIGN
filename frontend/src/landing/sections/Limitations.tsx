import Reveal from '../../components/Reveal'
import { Section, SectionHead } from '../../components/Section'

const ITEMS = [
  {
    tag: 'Scope',
    title: 'Static handshapes only',
    body: 'The model sees a single frame at a time. Anything whose meaning depends on movement is outside what it can observe.',
  },
  {
    tag: 'Scope',
    title: 'J and Z are approximations',
    body: 'In ASL both letters are produced with motion. Signary recognises a static handshape that resembles them, and flags both as low-reliability in the vocabulary rather than pretending otherwise.',
  },
  {
    tag: 'Scope',
    title: 'Not a sign language translator',
    body: 'There is no grammar, syntax, spatial reference or non-manual marking. The output is a sequence of letters — fingerspelling — not a translation of a signed sentence.',
  },
  {
    tag: 'Model',
    title: 'Inherited ASL CNN failed evaluation (3.85% top-1)',
    body: 'The inherited 64 × 64 Keras CNN (signary-cnn-v1) scored 1/26 (chance-level) on an external evaluation corpus across 18 preprocessing variants. It is marked unusable in the registry and blocked from promotion.',
  },
  {
    tag: 'Model',
    title: 'Active baseline uses deterministic geometric rules',
    body: 'The default landmark_core engine classifies 12 static gestures from normalized 21-landmark angles and ratios. It is deterministic geometry—not a trained ML model—and has not yet been evaluated on a large human webcam corpus.',
  },
  {
    tag: 'Model',
    title: 'One hand at a time',
    body: 'If two hands are visible, the detector keeps the one it is most confident about. Two-handed signs are not supported.',
  },
  {
    tag: 'Environment',
    title: 'Confidence is not a probability of being right',
    body: 'The score is a softmax output. Thresholds were selected on validation data to trade false accepts against rejections; they will not be optimal for every camera, room or hand.',
  },
  {
    tag: 'Responsibility',
    title: 'Not an assistive or medical device',
    body: 'Signary is a recognition tool. It is not certified for emergency, medical, legal or safety-critical communication, and it should not be the only channel in those situations.',
  },
]

const TAG_TONE: Record<string, string> = {
  Scope: 'text-forest-600 border-forest-200 bg-forest-50',
  Model: 'text-warn border-warn/25 bg-warn-soft',
  Environment: 'text-ink-muted border-line bg-paper-deep',
  Responsibility: 'text-danger border-danger/20 bg-danger-soft',
}

export default function Limitations() {
  return (
    <Section id="limitations">
      <SectionHead
        eyebrow="Limitations & transparency"
        index="06"
        title={
          <>
            What this product
            <br />
            <span className="italic">cannot</span> do.
          </>
        }
        intro="A recogniser is only trustworthy if its edges are documented. These are the boundaries of the current build, stated before you rely on it rather than after."
      />

      <div className="mt-12 grid gap-x-10 gap-y-9 sm:grid-cols-2">
        {ITEMS.map((item, i) => (
          <Reveal key={item.title} delay={(i % 2) * 0.04} className="flex gap-4">
            <span
              className={`mt-0.5 h-fit shrink-0 rounded border px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-[0.1em] ${TAG_TONE[item.tag]}`}
            >
              {item.tag}
            </span>
            <div>
              <h3 className="text-[1rem] font-medium leading-snug text-ink">{item.title}</h3>
              <p className="mt-1.5 max-w-[48ch] text-[0.88rem] leading-relaxed text-ink-muted text-pretty">{item.body}</p>
            </div>
          </Reveal>
        ))}
      </div>

      <Reveal delay={0.1} className="mt-12">
        <div className="flex flex-col gap-3 rounded-xl2 border border-forest-200 bg-forest-50 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="max-w-[62ch] text-[0.88rem] leading-relaxed text-forest-800">
            The full model card documents the training provenance, measured per-class performance,
            rejection behaviour and the exact evaluation protocol used for these numbers.
          </p>
          <a href="/docs/AI_MODEL_CARD.md" className="link-underline shrink-0 text-[0.85rem] font-medium">
            Read the model card
          </a>
        </div>
      </Reveal>
    </Section>
  )
}
