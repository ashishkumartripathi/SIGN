import Reveal from '../../components/Reveal'
import { Section, SectionHead } from '../../components/Section'

const LAYERS = [
  {
    layer: 'Interface',
    items: ['React 18', 'TypeScript 5', 'Vite 5', 'Tailwind CSS 3', 'three.js + React Three Fiber', 'Framer Motion'],
    note: 'Three.js is used only for the hero landmark graph and is lazy-loaded, so the recognition app never pays for it.',
  },
  {
    layer: 'API',
    items: ['FastAPI', 'Pydantic v2', 'Uvicorn', 'OpenAPI 3.1'],
    note: 'Versioned routes, typed request bodies, bounded uploads and an OpenAPI document generated from the running app.',
  },
  {
    layer: 'Vision',
    items: ['MediaPipe Hands', 'OpenCV', 'Pillow', 'NumPy'],
    note: 'Detection and cropping run before classification, so an empty frame costs a detector call and nothing more.',
  },
  {
    layer: 'Model',
    items: ['Geometric Rules (landmark_core)', 'scikit-learn (landmark_ml)', 'TensorFlow / Keras / NumPy (diagnostic CNN)'],
    note: 'landmark_core runs deterministic 21-landmark rules by default; the inherited asl_cnn is SHA-256 verified yet flagged unusable (3.85% eval) and blocked from promotion.',
  },
]

const FLOW = [
  { label: 'Browser', detail: 'canvas → JPEG' },
  { label: 'API', detail: 'validate · route' },
  { label: 'Vision', detail: '21 landmarks · normalize' },
  { label: 'Engine', detail: 'landmark_core · 12 rules' },
  { label: 'Decision', detail: 'confidence · margin' },
]

export default function Technology() {
  return (
    <Section id="technology">
      <SectionHead
        eyebrow="Technology"
        index="05"
        title={
          <>
            A small stack,
            <br />
            <span className="italic">chosen</span> on purpose.
          </>
        }
        intro="Four layers, each with one job. Nothing is included because it is fashionable; every dependency either does work the product needs or it is not in the list."
      />

      <Reveal delay={0.05} className="mt-12">
        <div className="card overflow-hidden">
          <div className="flex flex-wrap items-stretch">
            {FLOW.map((node, i) => (
              <div key={node.label} className="relative flex flex-1 flex-col justify-center gap-1 border-b border-line px-4 py-4 md:border-b-0 md:border-r last:border-r-0 sm:min-w-[150px]">
                <span className="font-mono text-[9px] uppercase tracking-[0.14em] text-ink-faint">
                  0{i + 1}
                </span>
                <span className="text-[0.92rem] font-medium text-ink">{node.label}</span>
                <span className="font-mono text-[10px] text-ink-muted">{node.detail}</span>
                {i < FLOW.length - 1 && (
                  <svg
                    width="12"
                    height="12"
                    viewBox="0 0 12 12"
                    fill="none"
                    aria-hidden="true"
                    className="absolute -right-[6px] top-1/2 hidden -translate-y-1/2 text-line-strong md:block"
                  >
                    <path d="M2 6h8M7 3l3 3-3 3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                )}
              </div>
            ))}
          </div>
        </div>
      </Reveal>

      <div className="mt-12 grid gap-x-10 gap-y-8 sm:grid-cols-2">
        {LAYERS.map((layer, i) => (
          <Reveal key={layer.layer} delay={(i % 2) * 0.05} className="border-t border-line pt-5">
            <h3 className="text-[1.05rem] text-ink">{layer.layer}</h3>
            <ul className="mt-3 flex flex-wrap gap-1.5">
              {layer.items.map((item) => (
                <li
                  key={item}
                  className="rounded-md border border-line bg-paper-card px-2 py-1 font-mono text-[10.5px] text-ink-soft"
                >
                  {item}
                </li>
              ))}
            </ul>
            <p className="mt-3 max-w-[46ch] text-[0.86rem] leading-relaxed text-ink-muted text-pretty">{layer.note}</p>
          </Reveal>
        ))}
      </div>
    </Section>
  )
}
