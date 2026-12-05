import { lazy, Suspense, useEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'
import LandingPage from './landing/LandingPage'

// The recognition application is a separate route chunk: a visitor who only reads
// the landing page never downloads the camera/transcript code.
const RecognitionApp = lazy(() => import('./app/RecognitionApp'))
const DatasetStudio = lazy(() => import('./pages/DatasetStudio'))

function ScrollToTop() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    if (hash) {
      const el = document.querySelector(hash)
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' })
        return
      }
    }
    window.scrollTo({ top: 0, behavior: 'auto' })
  }, [pathname, hash])
  return null
}

function NotFound() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center gap-4 px-6 text-center">
      <span className="eyebrow">404</span>
      <h1 className="text-display-md">This page does not exist.</h1>
      <p className="max-w-[38ch] text-sm text-ink-muted">
        The address may be mistyped, or the page may have moved.
      </p>
      <a href="/" className="btn-primary mt-2">
        Back to Signary
      </a>
    </div>
  )
}

export default function App() {
  return (
    <>
      <ScrollToTop />
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-[60] focus:rounded-lg focus:bg-forest-600 focus:px-4 focus:py-2 focus:text-sm focus:text-paper-card"
      >
        Skip to content
      </a>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route
          path="/app"
          element={
            <Suspense
              fallback={
                <div className="flex min-h-screen items-center justify-center">
                  <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-ink-faint">
                    Loading application…
                  </span>
                </div>
              }
            >
              <RecognitionApp />
            </Suspense>
          }
        />
        <Route
          path="/dataset"
          element={
            <Suspense
              fallback={
                <div className="flex min-h-screen items-center justify-center">
                  <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-ink-faint">
                    Loading dataset studio…
                  </span>
                </div>
              }
            >
              <DatasetStudio />
            </Suspense>
          }
        />
        <Route path="*" element={<NotFound />} />
      </Routes>
    </>
  )
}
