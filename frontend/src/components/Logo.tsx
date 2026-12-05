interface LogoProps {
  size?: number
  withWordmark?: boolean
  className?: string
  tone?: 'dark' | 'light'
}

/**
 * Signary mark: a palm with four fingers, one fingertip in signal orange — the
 * single point where a handshape becomes a character. Drawn from scratch on a
 * 32-unit grid so it stays legible down to 20px and at favicon size.
 */
export function Mark({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <rect width="32" height="32" rx="9" fill="#1F4B43" />
      <g fill="#F6F4EF">
        <rect x="8.6" y="19.2" width="16.7" height="7" rx="3.2" />
        <rect x="9.5" y="9.6" width="3.4" height="12" rx="1.7" />
        <rect x="13.7" y="7" width="3.4" height="14.6" rx="1.7" />
        <rect x="17.9" y="8.8" width="3.4" height="12.8" rx="1.7" />
        <rect x="22.1" y="12.4" width="3.4" height="9.2" rx="1.7" />
      </g>
      <rect
        x="5.6"
        y="16.2"
        width="3.2"
        height="7.4"
        rx="1.6"
        fill="#F6F4EF"
        transform="rotate(-34 7.2 19.9)"
      />
      <circle cx="15.4" cy="7.9" r="1.9" fill="#D9542B" />
    </svg>
  )
}

export default function Logo({ size = 30, withWordmark = true, className = '', tone = 'dark' }: LogoProps) {
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <Mark size={size} />
      {withWordmark && (
        <span
          className={`font-display text-[1.35rem] leading-none tracking-[-0.01em] ${
            tone === 'dark' ? 'text-ink' : 'text-paper-card'
          }`}
        >
          Signary
        </span>
      )}
    </span>
  )
}
