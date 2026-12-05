import { motion, useMotionValueEvent, useReducedMotion, useScroll, useTransform } from 'framer-motion'
import { useRef } from 'react'
import { Link } from 'react-router-dom'
import ApiStatus from '../../components/ApiStatus'
import HandField from '../HandField'

const FACTS = [
  '12 core geometric gestures · 21 landmarks',
  'Inherited CNN flagged unusable (3.85%)',
  'Runs locally · no cloud API',
]

export default function Hero() {
  const reduce = useReducedMotion()
  const { scrollY } = useScroll()
  const opacity = useTransform(scrollY, [0, 420], [1, 0.25])
  // Scroll position is handed to the WebGL loop as a ref: the scene needs it every
  // frame, React does not.
  const scrollRef = useRef(0)
  useMotionValueEvent(scrollY, 'change', (value) => {
    scrollRef.current = Math.max(0, Math.min(1, value / 700))
  })

  return (
    <section className="relative overflow-hidden pt-[68px]" aria-labelledby="hero-heading">
      {/* A single hairline grid, very low contrast: structure without decoration. */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-[0.55]"
        style={{
          backgroundImage:
            'linear-gradient(to right, rgba(18,20,23,0.045) 1px, transparent 1px), linear-gradient(to bottom, rgba(18,20,23,0.045) 1px, transparent 1px)',
          backgroundSize: '96px 96px',
          maskImage: 'radial-gradient(ellipse 78% 60% at 50% 34%, black 28%, transparent 76%)',
          WebkitMaskImage: 'radial-gradient(ellipse 78% 60% at 50% 34%, black 28%, transparent 76%)',
        }}
      />

      <div className="container-page relative grid items-center gap-y-10 pb-14 pt-12 lg:grid-cols-[1.02fr_0.98fr] lg:gap-x-8 lg:pb-20 lg:pt-16">
        <div className="max-w-[36rem]">
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
            className="flex items-center gap-3"
          >
            <span className="h-px w-8 bg-line-strong" />
            <span className="eyebrow">Static hand gestures · closed 12-gesture vocabulary</span>
          </motion.div>

          <motion.h1
            id="hero-heading"
            initial={reduce ? false : { opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.85, delay: 0.06, ease: [0.22, 1, 0.36, 1] }}
            className="mt-5 text-display-xl text-ink text-balance"
          >
            Your hands,
            <br />
            <span className="italic text-forest-600">spelled out.</span>
          </motion.h1>

          <motion.p
            initial={reduce ? false : { opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.14, ease: [0.22, 1, 0.36, 1] }}
            className="mt-6 max-w-[46ch] text-[1.0625rem] leading-relaxed text-ink-soft text-pretty"
          >
            Signary reads 12 static hand gestures from 21 MediaPipe landmarks on your camera or
            uploaded images and turns them into editable text. It exposes its confidence and says
            when it does not know — and keeps the unverified legacy ASL CNN disabled by default.
          </motion.p>

          <motion.div
            initial={reduce ? false : { opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="mt-9 flex flex-wrap items-center gap-3"
          >
            <Link to="/app" className="btn-primary group">
              Launch application
              <svg width="15" height="15" viewBox="0 0 15 15" fill="none" aria-hidden="true" className="transition-transform duration-300 group-hover:translate-x-0.5">
                <path d="M2.5 7.5h9M8 3.5l4 4-4 4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </Link>
            <a href="#features" className="btn-ghost">
              Explore features
            </a>
          </motion.div>

          <motion.ul
            className="mt-10 flex flex-wrap items-center gap-x-5 gap-y-2"
            style={reduce ? undefined : { opacity }}
          >
            {FACTS.map((fact) => (
              <li key={fact} className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.1em] text-ink-muted">
                <span className="h-1 w-1 rounded-full bg-forest-300" aria-hidden="true" />
                {fact}
              </li>
            ))}
          </motion.ul>
        </div>

        <div className="relative">
          <div className="relative mx-auto aspect-[1/1] w-full max-w-[520px]">
            <HandField className="h-full w-full" scrollRef={scrollRef} />
          </div>
          <div className="mt-2 flex items-center justify-between gap-4 border-t border-line pt-3">
            <p className="max-w-[24ch] font-mono text-[10px] uppercase leading-relaxed tracking-[0.12em] text-ink-faint">
              21-landmark graph · reference pose
            </p>
            <ApiStatus />
          </div>
        </div>
      </div>
    </section>
  )
}
