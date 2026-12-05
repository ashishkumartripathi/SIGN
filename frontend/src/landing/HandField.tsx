import { Suspense, lazy, useEffect, useMemo, useState } from 'react'
import { EDGES, FINGERTIPS, LANDMARKS, project2D } from '../lib/handLandmarks'

const HandField3D = lazy(() => import('./HandField3D'))

function supportsWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas')
    const context =
      canvas.getContext('webgl2') ??
      canvas.getContext('webgl') ??
      canvas.getContext('experimental-webgl')
    return Boolean(context)
  } catch {
    return false
  }
}

/** Static 2D rendering of the same landmark graph. Used when WebGL is absent or
 *  the visitor has asked for reduced motion — the section is never empty and the
 *  page never janks. */
function HandFieldFallback({ className }: { className?: string }) {
  const nodes = useMemo(() => LANDMARKS.map((lm) => project2D(lm)), [])
  return (
    <div className={className}>
      <div className="flex h-full w-full items-center justify-center">
        <svg viewBox="0 0 100 100" role="img" aria-label="Diagram of the 21-point hand landmark graph" className="h-full max-h-[520px] w-full max-w-[520px]">
          <circle cx="50" cy="50" r="42" fill="#E7E1D6" opacity="0.55" />
          {EDGES.map(([a, b], i) => (
            <line
              key={i}
              x1={nodes[a][0]}
              y1={nodes[a][1]}
              x2={nodes[b][0]}
              y2={nodes[b][1]}
              stroke="#8FA9A2"
              strokeWidth="0.55"
              strokeLinecap="round"
            />
          ))}
          {nodes.map(([x, y], i) => (
            <circle
              key={i}
              cx={x}
              cy={y}
              r={FINGERTIPS.has(i) ? 1.9 : 1.3}
              fill={FINGERTIPS.has(i) ? '#D9542B' : '#1F4B43'}
            />
          ))}
        </svg>
      </div>
    </div>
  )
}

export interface HandFieldProps {
  className?: string
  scrollRef?: React.MutableRefObject<number>
}

/**
 * Chooses between the WebGL scene and the static diagram without ever blocking
 * first paint: the three.js chunk is fetched lazily and only if the device can
 * actually use it.
 */
export default function HandField({ className, scrollRef }: HandFieldProps) {
  const [mode, setMode] = useState<'checking' | 'webgl' | 'fallback'>('checking')

  useEffect(() => {
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches ?? false
    // Also skip WebGL on very small screens where the scene adds cost but little
    // information; the diagram reads better under ~420px anyway.
    const tiny = window.innerWidth < 420
    setMode(!reduce && !tiny && supportsWebGL() ? 'webgl' : 'fallback')
  }, [])

  if (mode === 'webgl') {
    return (
      <Suspense fallback={<HandFieldFallback className={className} />}>
        <HandField3D className={className} scrollRef={scrollRef} />
      </Suspense>
    )
  }

  return <HandFieldFallback className={className} />
}
