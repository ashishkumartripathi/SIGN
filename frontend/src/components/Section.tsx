import type { ReactNode } from 'react'
import Reveal from './Reveal'

export function Section({
  id,
  children,
  className = '',
  tone = 'paper',
}: {
  id?: string
  children: ReactNode
  className?: string
  tone?: 'paper' | 'card' | 'forest'
}) {
  const bg = tone === 'forest' ? 'bg-forest-700 text-paper-card' : tone === 'card' ? 'bg-paper-card' : ''
  return (
    <section id={id} className={`relative scroll-mt-[68px] py-20 sm:py-24 lg:py-28 ${bg} ${className}`}>
      <div className="container-page">{children}</div>
    </section>
  )
}

export function SectionHead({
  eyebrow,
  title,
  intro,
  align = 'left',
  invert = false,
  index,
}: {
  eyebrow: string
  title: ReactNode
  intro?: ReactNode
  align?: 'left' | 'center'
  invert?: boolean
  index?: string
}) {
  return (
    <Reveal className={align === 'center' ? 'mx-auto max-w-[46rem] text-center' : 'max-w-[46rem]'}>
      <div className={`flex items-center gap-3 ${align === 'center' ? 'justify-center' : ''}`}>
        <span className={`h-px w-8 ${invert ? 'bg-forest-300' : 'bg-line-strong'}`} />
        <span className={`eyebrow ${invert ? '!text-forest-200' : ''}`}>{eyebrow}</span>
        {index && (
          <span className={`font-mono text-[10px] tracking-[0.14em] ${invert ? 'text-forest-300' : 'text-ink-faint'}`}>
            {index}
          </span>
        )}
      </div>
      <h2
        className={`mt-4 text-display-md text-balance ${invert ? 'text-paper-card' : 'text-ink'}`}
      >
        {title}
      </h2>
      {intro && (
        <p
          className={`mt-4 max-w-[52ch] text-[1.0125rem] leading-relaxed text-pretty ${
            align === 'center' ? 'mx-auto' : ''
          } ${invert ? 'text-forest-100' : 'text-ink-soft'}`}
        >
          {intro}
        </p>
      )}
    </Reveal>
  )
}
