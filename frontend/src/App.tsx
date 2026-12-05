import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'

const LandingPage = lazy(() => import('./pages/LandingPage'))
const AppStudio = lazy(() => import('./pages/AppStudio'))
const DatasetStudio = lazy(() => import('./pages/DatasetStudio'))

function PageFallback() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-[#FAF9F6] text-sm font-medium text-[#4B5563]">
      Loading SignScribe...
    </div>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={<PageFallback />}>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/app" element={<AppStudio />} />
          <Route path="/dataset" element={<DatasetStudio />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </BrowserRouter>
  )
}
