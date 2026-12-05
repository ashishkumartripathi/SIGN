import { useState } from 'react'
import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Camera,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  FileImage,
  Layers,
  Lock,
  Hand,
  ShieldCheck,
  Sparkles,
  Type,
  Volume2,
} from 'lucide-react'
import { Footer, Navbar } from '../components/BrandMark'
import { HandScene3D, SHOWCASE_POSES, type ShowcasePoseId } from '../components/HandScene3D'

const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'Frame / Image Capture',
    detail: 'Throttled webcam frames or uploaded JPEG/PNG/WebP images enter a validated decoder (size & dimension bounded).',
    icon: Camera,
  },
  {
    step: '02',
    title: 'Hand Detection',
    detail: 'MediaPipe HandLandmarker verifies whether a real hand is present. Empty frames return no_hand immediately.',
    icon: Eye,
  },
  {
    step: '03',
    title: 'Invariant Normalization',
    detail: '21 3D landmarks are centered on the wrist, scaled by palm size, aligned to palm axis, and checked for edge clipping.',
    icon: Hand,
  },
  {
    step: '04',
    title: 'Mode Classification',
    detail: 'Routes to 12-class Landmark Core geometry, custom Landmark ML, or Hand-ROI-cropped ASL CNN.',
    icon: Cpu,
  },
  {
    step: '05',
    title: 'Uncertainty & OOD Gate',
    detail: 'Evaluates calibrated confidence and top-2 score margin so ambiguous or unsupported poses are rejected explicitly.',
    icon: ShieldCheck,
  },
  {
    step: '06',
    title: 'Stabilized Text Output',
    detail: 'Temporal frame confirmation prevents repeated triggers and appends clean tokens into an editable text composer.',
    icon: Type,
  },
]

const REAL_FEATURES = [
  {
    title: 'Genuine Throttled Camera Inference',
    description:
      'Captures webcam frames at a controlled interval with an in-flight request lock so slow hardware never queues stale frames.',
    icon: Camera,
  },
  {
    title: 'Unified Image Upload Pipeline',
    description:
      'Uploaded images flow through the exact same hand detection, landmark normalization, and rejection checks as live video.',
    icon: FileImage,
  },
  {
    title: 'Live 21-Landmark Overlay',
    description:
      'Inspect detected wrist, knuckle, and fingertip coordinates directly over your video or uploaded image.',
    icon: Activity,
  },
  {
    title: 'Temporal Text Composer & Voice',
    description:
      'Requires consecutive matching frames before committing a gesture, with Space, Backspace, Undo, Clear, and optional Web Speech.',
    icon: Volume2,
  },
  {
    title: 'Explicit Rejection States',
    description:
      'Clearly separates no hand, hand stabilizing, recognized, uncertain, unsupported, and API/permission errors.',
    icon: AlertTriangle,
  },
  {
    title: 'Consent-Gated Dataset & Registry',
    description:
      'Collect labeled local samples, run group-aware train/val/test splits, inspect F1 & confusion matrices, and promote or roll back models.',
    icon: Database,
  },
]

const TECH_STACK = [
  {
    layer: 'Frontend & 3D',
    items: 'React 18 · TypeScript · Tailwind CSS · Three.js / React Three Fiber',
    note: 'Route-split SPA keeping WebGL isolated to the landing showcase.',
  },
  {
    layer: 'API & Validation',
    items: 'Python · Flask Blueprints (/api/v1/*) · Pillow Verification',
    note: 'Strict MIME/dimension caps, restricted CORS, and sanitized errors.',
  },
  {
    layer: 'Computer Vision',
    items: 'MediaPipe HandLandmarker · OpenCV · NumPy',
    note: '21-point 3D landmark extraction, palm normalization, and ROI cropping.',
  },
  {
    layer: 'Classification & Training',
    items: 'Scikit-learn (ExtraTrees/RF/SVM) · TensorFlow/Keras CNN',
    note: 'Versioned artifacts with SHA-256 hashes and validation gates.',
  },
]

export default function LandingPage() {
  const [activePose, setActivePose] = useState<ShowcasePoseId>('open_palm')

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF9F6] text-[#111827]">
      <Navbar />

      <main className="flex-1">
        {/* 1. HERO SECTION */}
        <section className="relative overflow-hidden bg-architectural-grid border-b border-gray-200/80">
          <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8 lg:py-24">
            <div className="grid items-center gap-12 lg:grid-cols-12">
              <motion.div
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45 }}
                className="lg:col-span-6"
              >
                <div className="inline-flex items-center gap-2 rounded-full border border-[#1D4ED8]/20 bg-white px-3.5 py-1.5 text-xs font-semibold text-[#1D4ED8] shadow-xs">
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>Local-First Static Hand Gesture Recognition</span>
                </div>

                <h1 className="mt-6 font-display text-4xl font-extrabold tracking-tight text-[#111827] sm:text-5xl lg:text-[3.35rem] lg:leading-[1.08]">
                  Precision hand-gesture recognition, built for real text composition.
                </h1>

                <p className="mt-5 max-w-xl text-base text-[#4B5563] sm:text-lg leading-relaxed">
                  SignScribe transforms a clearly defined vocabulary of static hand gestures into
                  readable text and optional speech using MediaPipe 21-landmark geometry, audited
                  neural inference, and explicit uncertainty rejection.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-3.5">
                  <Link
                    to="/app"
                    className="inline-flex items-center gap-2 rounded-xl bg-[#1D4ED8] px-6 py-3.5 text-sm font-semibold text-white shadow-md shadow-[#1D4ED8]/20 transition hover:bg-[#1E40AF] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1D4ED8] focus-visible:ring-offset-2"
                  >
                    Launch Application
                    <ArrowRight className="h-4 w-4" />
                  </Link>
                  <a
                    href="#features"
                    className="inline-flex items-center gap-2 rounded-xl border border-gray-300 bg-white px-5 py-3.5 text-sm font-semibold text-[#111827] transition hover:bg-gray-50"
                  >
                    Explore Features
                  </a>
                </div>

                <div className="mt-10 grid grid-cols-3 gap-4 border-t border-gray-200/90 pt-6">
                  <div>
                    <div className="font-mono text-lg font-bold text-[#111827]">21 Points</div>
                    <div className="text-xs text-[#6B7280]">3D Hand Landmarks</div>
                  </div>
                  <div>
                    <div className="font-mono text-lg font-bold text-[#111827]">12 + 28</div>
                    <div className="text-xs text-[#6B7280]">Core & ASL Modes</div>
                  </div>
                  <div>
                    <div className="font-mono text-lg font-bold text-[#0D9488]">100% Local</div>
                    <div className="text-xs text-[#6B7280]">Zero Cloud Uploads</div>
                  </div>
                </div>
              </motion.div>

              <motion.div
                initial={{ opacity: 0, scale: 0.98 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ duration: 0.5, delay: 0.08 }}
                className="lg:col-span-6"
              >
                <HandScene3D activePoseId={activePose} onSelectPose={setActivePose} />
              </motion.div>
            </div>
          </div>
        </section>

        {/* 2. THE PROBLEM & 3. THE SOLUTION */}
        <section className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
          <div className="grid gap-8 lg:grid-cols-2">
            <div className="rounded-3xl border border-gray-200 bg-white p-8 sm:p-10">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[#D97706]">
                01 · The Problem
              </span>
              <h2 className="mt-3 font-display text-2xl font-bold text-[#111827] sm:text-3xl">
                Why typical gesture prototypes break outside ideal demos
              </h2>
              <p className="mt-4 text-sm sm:text-base text-[#4B5563] leading-relaxed">
                Assistive communication tools fail when models force a confident prediction on an
                empty room, break whenever a hand rotates or moves away from the lens, or confuse
                static handshape classification with full sign-language grammar.
              </p>
              <ul className="mt-6 space-y-3 text-sm text-[#4B5563]">
                <li className="flex items-start gap-2.5">
                  <span className="mt-1 h-2 w-2 shrink-0 rounded-full bg-[#D97706]" />
                  <span>Unconstrained image classifiers label walls and faces as alphabet letters.</span>
                </li>
                <li className="flex items-start gap-2.5">
                  <span className="mt-1 h-2 w-2 shrink-0 rounded-full bg-[#D97706]" />
                  <span>Raw coordinate rules fail across left/right hands, tilt, and camera distance.</span>
                </li>
                <li className="flex items-start gap-2.5">
                  <span className="mt-1 h-2 w-2 shrink-0 rounded-full bg-[#D97706]" />
                  <span>Per-frame predictions spam duplicate tokens without temporal stabilization.</span>
                </li>
              </ul>
            </div>

            <div className="rounded-3xl border border-[#1D4ED8]/20 bg-white p-8 sm:p-10 shadow-sm">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[#1D4ED8]">
                02 · The Solution
              </span>
              <h2 className="mt-3 font-display text-2xl font-bold text-[#111827] sm:text-3xl">
                Landmark-grounded inference with calibrated rejection
              </h2>
              <p className="mt-4 text-sm sm:text-base text-[#4B5563] leading-relaxed">
                SignScribe gates every prediction on genuine hand detection, normalizes 21 3D
                landmarks for scale and palm orientation, and enforces confidence and top-2 margin
                thresholds before confirming a gesture token into text.
              </p>
              <ul className="mt-6 space-y-3 text-sm text-[#4B5563]">
                <li className="flex items-start gap-2.5">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#059669]" />
                  <span>No hand in frame returns an explicit <code className="text-xs bg-gray-100 px-1.5 py-0.5 rounded">no_hand</code> state.</span>
                </li>
                <li className="flex items-start gap-2.5">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#059669]" />
                  <span>Ambiguous or out-of-vocabulary poses surface as <code className="text-xs bg-gray-100 px-1.5 py-0.5 rounded">uncertain</code> or <code className="text-xs bg-gray-100 px-1.5 py-0.5 rounded">unsupported</code>.</span>
                </li>
                <li className="flex items-start gap-2.5">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#059669]" />
                  <span>Confirmed gestures compose clean text with undo, space, edit, and voice output.</span>
                </li>
              </ul>
            </div>
          </div>
        </section>

        {/* 4. HOW IT WORKS */}
        <section id="how-it-works" className="border-y border-gray-200 bg-white py-20">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="max-w-2xl">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[#0D9488]">
                03 · How It Works
              </span>
              <h2 className="mt-2 font-display text-3xl font-bold text-[#111827]">
                Six deterministic stages from camera frame to text
              </h2>
              <p className="mt-3 text-[#4B5563]">
                Both live webcam frames and uploaded images pass through the exact same backend
                computer vision pipeline.
              </p>
            </div>

            <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
              {PIPELINE_STEPS.map((item) => {
                const Icon = item.icon
                return (
                  <div
                    key={item.step}
                    className="rounded-2xl border border-gray-200 bg-[#FAF9F6] p-6 transition hover:border-[#1D4ED8]/40"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-bold text-[#1D4ED8]">
                        STAGE {item.step}
                      </span>
                      <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-white border border-gray-200 text-[#111827]">
                        <Icon className="h-4 w-4" />
                      </div>
                    </div>
                    <h3 className="mt-4 font-display text-lg font-bold text-[#111827]">
                      {item.title}
                    </h3>
                    <p className="mt-2 text-sm text-[#4B5563] leading-relaxed">{item.detail}</p>
                  </div>
                )
              })}
            </div>
          </div>
        </section>

        {/* 5. FEATURES */}
        <section id="features" className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
          <div className="max-w-2xl">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[#1D4ED8]">
              04 · Implemented Capabilities
            </span>
            <h2 className="mt-2 font-display text-3xl font-bold text-[#111827]">
              Engineered features — no simulated shortcuts
            </h2>
            <p className="mt-3 text-[#4B5563]">
              Every capability listed below is wired to live backend endpoints and verified in tests.
            </p>
          </div>

          <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
            {REAL_FEATURES.map((feat) => {
              const Icon = feat.icon
              return (
                <div
                  key={feat.title}
                  className="rounded-2xl border border-gray-200 bg-white p-6 shadow-2xs"
                >
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#1D4ED8]/10 text-[#1D4ED8]">
                    <Icon className="h-5 w-5" />
                  </div>
                  <h3 className="mt-4 font-display text-lg font-bold text-[#111827]">
                    {feat.title}
                  </h3>
                  <p className="mt-2 text-sm text-[#4B5563] leading-relaxed">{feat.description}</p>
                </div>
              )
            })}
          </div>
        </section>

        {/* 6. INTERACTIVE DEMONSTRATION (CLEARLY LABELED ILLUSTRATIVE EXPLORER + REAL APP LINK) */}
        <section className="border-y border-gray-200 bg-white py-20">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="grid items-center gap-10 lg:grid-cols-12">
              <div className="lg:col-span-5">
                <span className="inline-flex items-center gap-1.5 rounded-md bg-amber-50 border border-amber-200 px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-800">
                  ILLUSTRATIVE GEOMETRY EXPLORER
                </span>
                <h2 className="mt-3 font-display text-3xl font-bold text-[#111827]">
                  Inspect how landmark geometry maps to vocabulary tokens
                </h2>
                <p className="mt-3 text-sm sm:text-base text-[#4B5563] leading-relaxed">
                  Select any reference gesture below to inspect its 21-landmark configuration in the
                  3D viewport above, or open the Recognition Studio to test real webcam and uploaded
                  image inference against the backend model.
                </p>

                <div className="mt-6 space-y-2.5">
                  {SHOWCASE_POSES.map((pose) => {
                    const selected = pose.id === activePose
                    return (
                      <button
                        key={pose.id}
                        type="button"
                        onClick={() => setActivePose(pose.id)}
                        className={`flex w-full items-center justify-between rounded-xl border px-4 py-3 text-left transition ${
                          selected
                            ? 'border-[#1D4ED8] bg-[#1D4ED8]/5 text-[#111827]'
                            : 'border-gray-200 bg-[#FAF9F6] text-[#4B5563] hover:border-gray-300'
                        }`}
                      >
                        <span className="font-semibold text-sm">{pose.label}</span>
                        <span className="font-mono text-xs font-semibold text-[#1D4ED8]">
                          Token: {pose.meaning}
                        </span>
                      </button>
                    )
                  })}
                </div>
              </div>

              <div className="lg:col-span-7">
                <div className="rounded-3xl border border-gray-200 bg-[#FAF9F6] p-8">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="font-display text-xl font-bold text-[#111827]">
                        Ready for real computer vision inference?
                      </h3>
                      <p className="mt-1 text-sm text-[#4B5563]">
                        The Recognition Studio connects directly to <code className="font-mono text-xs bg-white px-1.5 py-0.5 rounded border border-gray-200">/api/v1/predict/*</code>.
                      </p>
                    </div>
                    <Layers className="h-8 w-8 text-[#1D4ED8] hidden sm:block" />
                  </div>

                  <div className="mt-6 grid gap-4 sm:grid-cols-2">
                    <div className="rounded-2xl border border-gray-200 bg-white p-5">
                      <div className="font-mono text-xs font-semibold text-[#0D9488]">
                        MODE A · DEFAULT
                      </div>
                      <div className="mt-1 font-display text-base font-bold text-[#111827]">
                        Landmark Core (12 Gestures)
                      </div>
                      <p className="mt-2 text-xs text-[#4B5563] leading-relaxed">
                        Scale- and tilt-invariant MediaPipe geometry for Open Palm, Thumbs Up/Down,
                        OK, Peace, Pointing, ILY, Call, Fist, 3/4, and L-Space.
                      </p>
                    </div>

                    <div className="rounded-2xl border border-gray-200 bg-white p-5">
                      <div className="font-mono text-xs font-semibold text-[#1D4ED8]">
                        MODE B · AUDITED CNN
                      </div>
                      <div className="mt-1 font-display text-base font-bold text-[#111827]">
                        ASL Fingerspelling (28 Classes)
                      </div>
                      <p className="mt-2 text-xs text-[#4B5563] leading-relaxed">
                        Reuses the upstream Keras CNN strictly inside MediaPipe hand-ROI crops with{' '}
                        <code className="font-mono">A_aug</code> cleanup and uncertainty gating.
                      </p>
                    </div>
                  </div>

                  <div className="mt-6 flex flex-wrap gap-3">
                    <Link
                      to="/app"
                      className="inline-flex items-center gap-2 rounded-xl bg-[#1D4ED8] px-5 py-3 text-sm font-semibold text-white hover:bg-[#1E40AF]"
                    >
                      Open Recognition Studio
                      <ArrowRight className="h-4 w-4" />
                    </Link>
                    <Link
                      to="/dataset"
                      className="inline-flex items-center gap-2 rounded-xl border border-gray-300 bg-white px-5 py-3 text-sm font-semibold text-[#111827] hover:bg-gray-50"
                    >
                      Open Dataset Studio
                    </Link>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 7. TECHNOLOGY */}
        <section className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
          <div className="max-w-2xl">
            <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[#1D4ED8]">
              05 · Technology & Architecture
            </span>
            <h2 className="mt-2 font-display text-3xl font-bold text-[#111827]">
              Modular open-source stack built for maintainability
            </h2>
          </div>

          <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {TECH_STACK.map((t) => (
              <div key={t.layer} className="rounded-2xl border border-gray-200 bg-white p-6">
                <div className="font-mono text-xs font-semibold uppercase tracking-wider text-[#0D9488]">
                  {t.layer}
                </div>
                <div className="mt-2 font-display text-base font-bold text-[#111827]">
                  {t.items}
                </div>
                <p className="mt-2 text-xs text-[#4B5563] leading-relaxed">{t.note}</p>
              </div>
            ))}
          </div>
        </section>

        {/* 8. LIMITATIONS & TRANSPARENCY */}
        <section id="limitations" className="border-t border-gray-200 bg-white py-20">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
            <div className="rounded-3xl border border-gray-200 bg-[#FAF9F6] p-8 sm:p-12">
              <div className="flex items-start gap-3">
                <Lock className="mt-1 h-6 w-6 shrink-0 text-[#1D4ED8]" />
                <div>
                  <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[#1D4ED8]">
                    06 · Limitations & Transparency
                  </span>
                  <h2 className="mt-1 font-display text-2xl font-bold text-[#111827] sm:text-3xl">
                    Honest scope boundaries and operating conditions
                  </h2>
                </div>
              </div>

              <div className="mt-8 grid gap-6 md:grid-cols-3">
                <div className="rounded-2xl border border-gray-200 bg-white p-5">
                  <h3 className="font-display text-sm font-bold text-[#111827]">
                    Static Gestures Only
                  </h3>
                  <p className="mt-2 text-xs text-[#4B5563] leading-relaxed">
                    SignScribe recognizes single-hand static poses and fingerspelling frames. It
                    does not interpret full sign language grammar, facial expressions, or motion-path
                    signs.
                  </p>
                </div>

                <div className="rounded-2xl border border-gray-200 bg-white p-5">
                  <h3 className="font-display text-sm font-bold text-[#111827]">
                    Lighting & Occlusion Sensitivity
                  </h3>
                  <p className="mt-2 text-xs text-[#4B5563] leading-relaxed">
                    Severe backlighting, motion blur, or fingers hidden behind the palm reduce
                    landmark accuracy. Border-clipped hands trigger an explicit warning.
                  </p>
                </div>

                <div className="rounded-2xl border border-gray-200 bg-white p-5">
                  <h3 className="font-display text-sm font-bold text-[#111827]">
                    Legacy CNN Provenance Notice
                  </h3>
                  <p className="mt-2 text-xs text-[#4B5563] leading-relaxed">
                    The optional <code className="font-mono">asl_cnn</code> mode reuses upstream
                    weights trained externally without published dataset splits; evaluate with your
                    own samples in Dataset Studio before production reliance.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 9. FINAL CTA */}
        <section className="mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:px-8">
          <div className="flex flex-col items-start justify-between gap-6 rounded-3xl bg-[#111827] px-8 py-12 text-white sm:flex-row sm:items-center sm:px-12">
            <div className="max-w-xl">
              <h2 className="font-display text-2xl font-bold sm:text-3xl">
                Start recognizing gestures with SignScribe Studio
              </h2>
              <p className="mt-2 text-sm text-gray-300">
                Activate your webcam, upload a test image, or collect custom samples to train a
                versioned landmark model locally.
              </p>
            </div>
            <div className="flex flex-wrap gap-3">
              <Link
                to="/app"
                className="inline-flex items-center gap-2 rounded-xl bg-[#1D4ED8] px-6 py-3.5 text-sm font-semibold text-white hover:bg-[#1E40AF]"
              >
                Launch Application
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </div>
        </section>
      </main>

      <Footer />
    </div>
  )
}
