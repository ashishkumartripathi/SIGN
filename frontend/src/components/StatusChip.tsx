import { STATUS_META } from '../lib/status'
import type { RecognitionStatus } from '../lib/types'

const TONES: Record<string, string> = {
  ok: 'border-forest-200 bg-forest-50 text-forest-700',
  hold: 'border-warn/25 bg-warn-soft text-warn',
  warn: 'border-danger/20 bg-danger-soft text-danger',
  idle: 'border-line bg-paper-deep text-ink-muted',
}

const DOTS: Record<string, string> = {
  ok: 'bg-forest-500',
  hold: 'bg-warn',
  warn: 'bg-danger',
  idle: 'bg-ink-faint',
}

export default function StatusChip({
  status,
  className = '',
  size = 'md',
}: {
  status: RecognitionStatus
  className?: string
  size?: 'sm' | 'md'
}) {
  const meta = STATUS_META[status]
  const padding = size === 'sm' ? 'px-2.5 py-1 text-[10px]' : 'px-3 py-1.5 text-[11px]'
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-mono uppercase tracking-[0.1em] ${padding} ${TONES[meta.tone]} ${className}`}
      role="status"
      aria-live="polite"
    >
      <span className={`h-1.5 w-1.5 rounded-full ${DOTS[meta.tone]}`} aria-hidden="true" />
      {meta.label}
    </span>
  )
}
