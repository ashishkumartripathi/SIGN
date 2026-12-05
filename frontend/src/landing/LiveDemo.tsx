import { useCallback, useEffect, useRef, useState } from 'react'
import ApiStatus from '../components/ApiStatus'
import StatusChip from '../components/StatusChip'
import { ApiError, api } from '../lib/api'
import { rejectionReason } from '../lib/status'
import type { Prediction } from '../lib/types'
import { useCamera } from '../lib/useCamera'
import { useRecognition } from '../lib/useRecognition'

type Mode = 'upload' | 'camera'
type Phase = 'idle' | 'working' | 'done' | 'error'

/**
 * The landing page's live demonstration.
 *
 * It calls the same `/api/v1/predict/{image,frame}` endpoints the application
 * uses. When the API is not running the panel says so and disables the controls —
 * it never falls back to a scripted result.
 */
export default function LiveDemo() {
  const [mode, setMode] = useState<Mode>('upload')
  const [phase, setPhase] = useState<Phase>('idle')
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [fileName, setFileName] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const camera = useCamera()
  const loop = useRecognition({
    videoRef: camera.videoRef,
    enabled: mode === 'camera' && camera.state === 'active',
    fps: 4,
    onResult: (result) => {
      setPrediction(result)
      setPhase('done')
      setError(null)
    },
  })

  const runUpload = useCallback(async (file: File) => {
    if (!file.type.startsWith('image/')) {
      setError('That file is not an image. Use PNG, JPEG, WebP or BMP.')
      setPhase('error')
      return
    }
    if (file.size > 8 * 1024 * 1024) {
      setError('That image is larger than 8 MB. Resize it and try again.')
      setPhase('error')
      return
    }
    setFileName(file.name)
    setPhase('working')
    setError(null)
    try {
      const result = await api.predictImage(file)
      setPrediction(result)
      setPhase('done')
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Recognition failed.')
      setPhase('error')
    }
  }, [])

  const onDrop = (event: React.DragEvent) => {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files?.[0]
    if (file) void runUpload(file)
  }

  useEffect(() => {
    if (mode === 'camera') {
      void camera.start()
    } else {
      camera.stop()
    }
    // Intentionally keyed on mode only: re-running on every camera state change
    // would restart the device on each transition.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode])

  const active = mode === 'camera' ? loop.prediction : prediction
  const busy = phase === 'working' || loop.isBusy

  return (
    <div className="card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4 sm:px-6">
        <div className="flex items-center gap-3">
          <span className="label-mono">Live recogniser</span>
          <span className="hidden h-3 w-px bg-line sm:block" />
          <div className="flex rounded-full border border-line bg-paper p-0.5" role="tablist" aria-label="Demo input mode">
            {(['upload', 'camera'] as Mode[]).map((value) => (
              <button
                key={value}
                type="button"
                role="tab"
                aria-selected={mode === value}
                onClick={() => {
                  setMode(value)
                  setError(null)
                  setPhase('idle')
                }}
                className={`rounded-full px-3 py-1 text-[11px] font-medium capitalize transition-colors ${
                  mode === value ? 'bg-forest-600 text-paper-card' : 'text-ink-muted hover:text-ink'
                }`}
              >
                {value === 'upload' ? 'Upload' : 'Camera'}
              </button>
            ))}
          </div>
        </div>
        <ApiStatus />
      </div>

      <div className="grid gap-0 md:grid-cols-[1.05fr_0.95fr]">
        <div className="border-b border-line p-5 sm:p-6 md:border-b-0 md:border-r">
          {mode === 'upload' ? (
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              className={`flex h-full min-h-[232px] flex-col items-center justify-center rounded-xl border border-dashed px-6 py-8 text-center transition-colors ${
                dragging ? 'border-forest-400 bg-forest-50' : 'border-line-strong bg-paper/60'
              }`}
            >
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" aria-hidden="true" className="text-forest-500">
                <rect x="3" y="4" width="18" height="16" rx="3" stroke="currentColor" strokeWidth="1.3" />
                <circle cx="9" cy="10" r="1.7" stroke="currentColor" strokeWidth="1.3" />
                <path d="M3.5 17l4.8-4.6 3.4 3.2 3.2-3 5.6 5.4" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <p className="mt-3 text-sm text-ink">
                Drop a hand photograph, or{' '}
                <button type="button" onClick={() => inputRef.current?.click()} className="link-underline font-medium">
                  choose a file
                </button>
              </p>
              <p className="mt-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint">
                PNG · JPEG · WebP · BMP · max 8 MB
              </p>
              {fileName && <p className="mt-3 max-w-full truncate text-[11px] text-ink-muted">{fileName}</p>}
              <input
                ref={inputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/bmp"
                className="sr-only"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) void runUpload(file)
                  e.target.value = ''
                }}
              />
            </div>
          ) : (
            <div className="flex h-full min-h-[232px] flex-col">
              <div className="relative flex-1 overflow-hidden rounded-xl border border-line bg-ink">
                <video
                  ref={camera.videoRef}
                  playsInline
                  muted
                  autoPlay
                  className="h-full w-full scale-x-[-1] object-cover"
                  aria-label="Camera preview"
                />
                {camera.state !== 'active' && (
                  <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-ink/90 px-6 text-center">
                    <p className="max-w-[32ch] text-[0.8rem] leading-relaxed text-paper-deep">
                      {camera.message ?? 'Camera is off.'}
                    </p>
                    <button type="button" onClick={() => void camera.start()} className="rounded-full bg-paper px-4 py-1.5 text-xs font-medium text-ink">
                      {camera.state === 'requesting' ? 'Requesting…' : 'Enable camera'}
                    </button>
                  </div>
                )}
              </div>
              <div className="mt-3 flex items-center justify-between">
                <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint">
                  {loop.framesSent} frames · {loop.latencyMs ?? '—'} ms
                </span>
                <button type="button" onClick={camera.stop} className="btn-quiet !text-[11px]">
                  Stop camera
                </button>
              </div>
            </div>
          )}
        </div>

        <div className="flex flex-col justify-between p-5 sm:p-6">
          <div>
            <div className="flex items-center justify-between gap-3">
              <span className="label-mono">Result</span>
              {active && <StatusChip status={active.status} size="sm" />}
            </div>

            <div className="mt-4 flex items-baseline gap-3">
              <span className="font-display text-[3.4rem] leading-none text-ink">
                {active?.gesture?.display?.trim() || '—'}
              </span>
              <div className="pb-1">
                <div className="font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint">
                  {active ? `${Math.round(active.confidence * 100)}% · margin ${(active.margin * 100).toFixed(0)}` : 'no result yet'}
                </div>
                <div className="mt-1 text-[11px] text-ink-muted">
                  {active?.gesture?.meaning ?? (busy ? 'Classifying…' : 'Upload an image or enable the camera')}
                </div>
              </div>
            </div>

            {active && (
              <div className="mt-4 h-1 w-full overflow-hidden rounded-full bg-line">
                <div
                  className="h-full rounded-full bg-forest-500 transition-[width] duration-500 ease-out"
                  style={{ width: `${Math.round(active.confidence * 100)}%` }}
                />
              </div>
            )}

            {active && active.alternatives.length > 1 && (
              <div className="mt-4 flex flex-wrap gap-1.5">
                {active.alternatives.slice(0, 4).map((alt) => (
                  <span
                    key={alt.id}
                    className="rounded-md border border-line bg-paper px-1.5 py-0.5 font-mono text-[10px] text-ink-muted"
                  >
                    {alt.display} {Math.round(alt.confidence * 100)}
                  </span>
                ))}
              </div>
            )}

            {(error || (active && active.status !== 'recognized' && active.rejection.reason)) && (
              <p className="mt-4 rounded-lg border border-line bg-paper px-3 py-2 text-[11.5px] leading-relaxed text-ink-muted">
                {error ?? rejectionReason(active?.rejection.reason)}
              </p>
            )}
          </div>

          <p className="mt-5 border-t border-line pt-3 font-mono text-[9.5px] uppercase leading-relaxed tracking-[0.1em] text-ink-faint">
            Real inference via POST /api/v1/predict · nothing simulated
          </p>
        </div>
      </div>
    </div>
  )
}
