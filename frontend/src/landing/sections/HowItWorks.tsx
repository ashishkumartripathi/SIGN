import Reveal from '../../components/Reveal'
import { Section, SectionHead } from '../../components/Section'

const STEPS = [
  {
    n: '01',
    title: 'Capture',
    body: 'The browser samples the camera into a canvas four times a second and encodes a JPEG. Frames never leave the machine except as that encoded image sent to the local API.',
    spec: '4 fps · ≤640 px · JPEG q0.72',
  },
  {
    n: '02',
    title: 'Detect the hand',
    body: 'MediaPipe Hands locates the hand and returns 21 landmarks with a handedness label. If nothing is found, the pipeline stops here and reports “no hand” instead of classifying background.',
    spec: '21 landmarks · handedness · score',
  },
  {
    n: '03',
    title: 'Normalize & frame',
    body: 'Landmarks are translated to the wrist and scaled by palm size so detection is invariant to camera distance and hand placement. For diagnostic CNN inspection, an expanded square crop (+28%) is used instead.',
    spec: '21 normalized landmarks · optional +28% crop',
  },
  {
    n: '04',
    title: 'Classify',
    body: 'The active landmark_core engine evaluates deterministic anatomical rules over finger extension and thumb/pinky geometry for 12 static gestures. Operator-trained landmark_ml or diagnostic asl_cnn (3.85%, disabled by default) can also be queried explicitly.',
    spec: 'landmark_core (12 rules) · landmark_ml · asl_cnn (diag)',
  },
  {
    n: '05',
    title: 'Decide',
    body: 'Two gates decide whether the answer may be used: the top score must clear a threshold, and it must lead the runner-up by a margin. Otherwise the result is uncertain or unknown.',
    spec: 'confidence ≥ 0.55 · margin ≥ 0.20',
  },
  {
    n: '06',
    title: 'Confirm, then insert',
    body: 'The same gesture must appear in three consecutive results before a character is committed. A cooldown prevents a held hand from repeating a letter by accident.',
    spec: '3 stable frames · 1.1 s repeat cooldown',
  },
]

export default function HowItWorks() {
  return (
    <Section id="how-it-works">
      <SectionHead
        eyebrow="How it works"
        index="03"
        title={
          <>
            Six steps, none of them
            <br />
            <span className="italic">skipped</span>.
          </>
        }
        intro="This is the pipeline exactly as it runs in the product, with the parameters the server is currently configured to use."
      />

      <ol className="mt-14 grid gap-x-14 gap-y-10 md:grid-cols-2 lg:grid-cols-3">
        {STEPS.map((step, i) => (
          <Reveal as="li" key={step.n} delay={(i % 3) * 0.06} className="relative border-t border-line pt-6">
            <span className="absolute -top-[5px] left-0 h-[9px] w-[9px] rounded-full border border-forest-300 bg-paper" aria-hidden="true" />
            <div className="flex items-baseline justify-between gap-3">
              <h3 className="text-[1.15rem] text-ink">{step.title}</h3>
              <span className="font-mono text-[10px] tracking-[0.14em] text-ink-faint">{step.n}</span>
            </div>
            <p className="mt-2.5 text-[0.9rem] leading-relaxed text-ink-muted text-pretty">{step.body}</p>
            <p className="mt-3 font-mono text-[10px] uppercase tracking-[0.1em] text-forest-500">{step.spec}</p>
          </Reveal>
        ))}
      </ol>
    </Section>
  )
}
