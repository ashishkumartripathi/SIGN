import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { GestureEntry } from '../lib/types'

/**
 * The supported vocabulary, read from the API rather than hard-coded in the UI so
 * the two can never drift apart. The currently recognised gesture is highlighted;
 * nothing here is clickable, because a vocabulary list is reference material, not
 * a set of controls.
 */
export default function VocabularyStrip({ activeLabel }: { activeLabel?: string | null }) {
  const [gestures, setGestures] = useState<GestureEntry[] | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let cancelled = false
    api
      .vocabulary()
      .then((data) => {
        if (!cancelled) setGestures(data.gestures)
      })
      .catch(() => {
        if (!cancelled) setFailed(true)
      })
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <section className="rounded-xl2 border border-line bg-paper-card px-4 py-3.5 shadow-card" aria-label="Supported gestures">
      <div className="flex items-center justify-between gap-3">
        <span className="label-mono">Vocabulary</span>
        <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint">
          {gestures ? `${gestures.length} gestures · static only` : failed ? 'unavailable' : 'loading…'}
        </span>
      </div>

      {gestures && (
        <ul className="mt-2.5 flex flex-wrap gap-1">
          {gestures.map((gesture) => {
            const isActive = activeLabel != null && gesture.label === activeLabel
            const isControl = gesture.kind !== 'letter'
            return (
              <li key={gesture.id}>
                <span
                  title={`${gesture.meaning}${gesture.handConfiguration ? ` — ${gesture.handConfiguration}` : ''}`}
                  className={`inline-flex h-7 min-w-[1.75rem] items-center justify-center rounded border px-1.5 font-mono text-[11px] transition-colors ${
                    isActive
                      ? 'border-forest-500 bg-forest-600 text-paper-card'
                      : isControl
                        ? 'border-line bg-paper text-ink-muted'
                        : 'border-line bg-paper-card text-ink-soft'
                  }`}
                >
                  {isControl ? gesture.label : gesture.display}
                </span>
              </li>
            )
          })}
        </ul>
      )}

      {failed && (
        <p className="mt-2 text-[11px] text-ink-muted">
          Vocabulary could not be loaded from the API. Recognition may still work.
        </p>
      )}
    </section>
  )
}
