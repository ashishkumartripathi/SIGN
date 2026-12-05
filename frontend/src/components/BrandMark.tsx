import { Link, useLocation } from 'react-router-dom'
import { ArrowUpRight, Database, Hand } from 'lucide-react'

export function SignScribeLogo({ size = 32 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect width="36" height="36" rx="9" fill="#1D4ED8" />
      <path
        d="M11 21V13.5M15.5 21V10.5M20 21V11.5M24.5 21V15"
        stroke="#FFFFFF"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
      <circle cx="11" cy="13.5" r="1.6" fill="#93C5FD" />
      <circle cx="15.5" cy="10.5" r="1.6" fill="#93C5FD" />
      <circle cx="20" cy="11.5" r="1.6" fill="#93C5FD" />
      <circle cx="24.5" cy="15" r="1.6" fill="#93C5FD" />
      <path
        d="M9.5 25.5H26.5"
        stroke="#5EEAD4"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
    </svg>
  )
}

export function Navbar() {
  const { pathname } = useLocation()

  const linkClass = (active: boolean) =>
    `text-sm font-medium transition-colors px-3 py-1.5 rounded-lg ${
      active
        ? 'bg-[#1D4ED8]/10 text-[#1D4ED8]'
        : 'text-[#4B5563] hover:text-[#111827] hover:bg-black/5'
    }`

  return (
    <header className="sticky top-0 z-40 border-b border-gray-200/80 bg-[#FAF9F6]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6 lg:px-8">
        <Link to="/" className="flex items-center gap-2.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1D4ED8] rounded-lg">
          <SignScribeLogo size={32} />
          <div className="flex flex-col">
            <span className="font-display text-lg font-bold tracking-tight text-[#111827] leading-none">
              SignScribe
            </span>
            <span className="text-[11px] font-medium text-[#6B7280] tracking-wide">
              STATIC GESTURE STUDIO
            </span>
          </div>
        </Link>

        <nav aria-label="Primary Navigation" className="hidden md:flex items-center gap-2">
          <Link to="/" className={linkClass(pathname === '/')}>
            Overview
          </Link>
          <a href="/#how-it-works" className={linkClass(false)}>
            Pipeline
          </a>
          <a href="/#limitations" className={linkClass(false)}>
            Transparency
          </a>
          <Link to="/dataset" className={linkClass(pathname === '/dataset')}>
            <span className="inline-flex items-center gap-1.5">
              <Database className="h-3.5 w-3.5" />
              Dataset Studio
            </span>
          </Link>
        </nav>

        <div className="flex items-center gap-2.5">
          <Link
            to="/dataset"
            className="md:hidden inline-flex items-center gap-1 rounded-lg border border-gray-200 bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] hover:bg-gray-50"
          >
            Dataset
          </Link>
          {pathname !== '/app' ? (
            <Link
              to="/app"
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#1D4ED8] px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-[#1E40AF] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1D4ED8] focus-visible:ring-offset-2"
            >
              <Hand className="h-4 w-4" />
              Launch App
              <ArrowUpRight className="h-4 w-4" />
            </Link>
          ) : (
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 rounded-xl border border-gray-200 bg-white px-3.5 py-2 text-sm font-semibold text-[#111827] hover:bg-gray-50"
            >
              Product Home
            </Link>
          )}
        </div>
      </div>
    </header>
  )
}

export function Footer() {
  return (
    <footer className="border-t border-gray-200 bg-white">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
        <div className="grid gap-8 md:grid-cols-4">
          <div className="md:col-span-2">
            <div className="flex items-center gap-2.5">
              <SignScribeLogo size={28} />
              <span className="font-display text-base font-bold text-[#111827]">SignScribe</span>
            </div>
            <p className="mt-3 max-w-md text-sm text-[#4B5563] leading-relaxed">
              Accessible static hand-gesture recognition powered by MediaPipe 21-landmark geometry,
              audited CNN classification, and explicit uncertainty rejection. Runs locally without
              paid external AI APIs.
            </p>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#6B7280]">
              Product
            </h3>
            <ul className="mt-3 space-y-2 text-sm text-[#4B5563]">
              <li>
                <Link to="/app" className="hover:text-[#1D4ED8]">
                  Recognition Studio
                </Link>
              </li>
              <li>
                <Link to="/dataset" className="hover:text-[#1D4ED8]">
                  Dataset & Training Studio
                </Link>
              </li>
              <li>
                <a href="/#limitations" className="hover:text-[#1D4ED8]">
                  Scope & Limitations
                </a>
              </li>
            </ul>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#6B7280]">
              Privacy & Attribution
            </h3>
            <ul className="mt-3 space-y-2 text-sm text-[#4B5563]">
              <li>Zero implicit frame storage</li>
              <li>Consent-gated local dataset capture</li>
              <li>
                Upstream MIT basis: 314Harsh/Sign-Language-Translator (see{' '}
                <code className="text-xs bg-gray-100 px-1 py-0.5 rounded">THIRD_PARTY_NOTICES.md</code>)
              </li>
            </ul>
          </div>
        </div>

        <div className="mt-10 flex flex-col items-start justify-between gap-4 border-t border-gray-100 pt-6 text-xs text-[#6B7280] sm:flex-row sm:items-center">
          <p>© {new Date().getFullYear()} SignScribe. Built for transparent accessible computing.</p>
          <p className="font-mono">API v1 · Local-First Inference</p>
        </div>
      </div>
    </footer>
  )
}
