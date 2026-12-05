import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { HealthResponse } from '../lib/types'

type Phase = 'checking' | 'online' | 'degraded' | 'offline'

/**
 * Shows whether a real recognition backend is reachable.
 *
 * This exists because several things on the landing page depend on the API being
 * alive. Displaying a green "online" badge only when `/api/v1/health` actually
 * returns ok is the difference between a product and a mock-up.
 */
export default function ApiStatus({ className = '' }: { className?: string }) {
  const [phase, setPhase] = useState<Phase>('checking')
  const [detail, setDetail] = useState<HealthResponse | null>(null)

  useEffect(() => {
    let cancelled = false
    let timer: number | undefined

    const check = async () => {
      try {
        const health = await api.health({ timeoutMs: 3500 })
        if (cancelled) return
        setDetail(health)
        setPhase(health.status === 'ok' ? 'online' : 'degraded')
      } catch {
        if (cancelled) return
        setPhase('offline')
        setDetail(null)
      }
      timer = window.setTimeout(check, 20000)
    }

    void check()
    return () => {
      cancelled = true
      if (timer) window.clearTimeout(timer)
    }
  }, [])

  const label =
    phase === 'online'
      ? `Recogniser online${detail?.model ? ` · ${detail.model.id} v${detail.model.version}` : ''}`
      : phase === 'degraded'
        ? 'Recogniser degraded — model not loaded'
        : phase === 'offline'
          ? 'Recogniser offline — start the API server'
          : 'Checking recogniser…'

  const dot =
    phase === 'online'
      ? 'bg-forest-400'
      : phase === 'degraded'
        ? 'bg-warn'
        : phase === 'offline'
          ? 'bg-danger'
          : 'bg-ink-faint'

  return (
    <span className={`inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.12em] text-ink-muted ${className}`}>
      <span className="relative flex h-1.5 w-1.5">
        <span className={`absolute inline-flex h-full w-full rounded-full ${dot} ${phase === 'online' ? 'animate-breathe' : ''}`} />
        <span className={`relative inline-flex h-1.5 w-1.5 rounded-full ${dot}`} />
      </span>
      {label}
    </span>
  )
}
