import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { EDGES, FINGERTIPS } from '../lib/handLandmarks'
import { rejectionReason } from '../lib/status'
import type { Prediction } from '../lib/types'
import type { CameraController } from '../lib/useCamera'
import StatusChip from '../components/StatusChip'

interface StageProps {
  camera: CameraController
  prediction: Prediction | null
  mode: 'camera' | 'upload'
  paused: boolean
  uploadedPreview: string | null
  uploading: boolean
  error: string | null
  onTogglePause: () => void
  onPickFile: () => void
  onClearUpload: () => void
  onRequestCamera: () => void
}

/** Draws the landmarks the server returned, mapped onto the actual object-contain
 *  rendered frame rect so portrait, square, and widescreen inputs align pixel-accurately. */
function LandmarkOverlay({ prediction, mirrored }: { prediction: Prediction | null; mirrored: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const boxRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })

  useLayoutEffect(() => {
    const element = boxRef.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize({ w: Math.round(width), h: Math.round(height) })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || size.w === 0) return
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    canvas.width = size.w * dpr
    canvas.height = size.h * dpr
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, size.w, size.h)

    const landmarks = prediction?.hand?.landmarks
    if (!landmarks || landmarks.length !== 21) return

    const frameW = prediction?.frame?.width || size.w
    const frameH = prediction?.frame?.height || size.h
    const containerAspect = size.w / Math.max(1, size.h)
    const contentAspect = frameW / Math.max(1, frameH)
    let drawW = size.w
    let drawH = size.h
    let offsetX = 0
    let offsetY = 0
    if (contentAspect > containerAspect) {
      drawH = size.w / contentAspect
      offsetY = (size.h - drawH) / 2
    } else if (contentAspect < containerAspect) {
      drawW = size.h * contentAspect
      offsetX = (size.w - drawW) / 2
    }

    const point = (index: number): [number, number] => {
      const [x, y] = landmarks[index]
      return [offsetX + (mirrored ? (1 - x) * drawW : x * drawW), offsetY + y * drawH]
    }

    ctx.lineCap = 'round'
    ctx.strokeStyle = 'rgba(246, 244, 239, 0.62)'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    for (const [a, b] of EDGES) {
      const [x1, y1] = point(a)
      const [x2, y2] = point(b)
      ctx.moveTo(x1, y1)
      ctx.lineTo(x2, y2)
    }
    ctx.stroke()

    for (let i = 0; i < 21; i += 1) {
      const [x, y] = point(i)
      const tip = FINGERTIPS.has(i)
      ctx.beginPath()
      ctx.arc(x, y, tip ? 4.2 : 2.6, 0, Math.PI * 2)
      ctx.fillStyle = tip ? '#D9542B' : 'rgba(246, 244, 239, 0.92)'
      ctx.fill()
    }

    // Bounding box: faint, so it reads as instrumentation rather than chrome.
    const box = prediction?.hand?.bbox
    if (box) {
      const x = offsetX + (mirrored ? 1 - box.x - box.w : box.x) * drawW
      ctx.strokeStyle = 'rgba(246, 244, 239, 0.32)'
      ctx.lineWidth = 1
      ctx.setLineDash([4, 5])
      ctx.strokeRect(x, offsetY + box.y * drawH, box.w * drawW, box.h * drawH)
      ctx.setLineDash([])
    }
  }, [prediction, size, mirrored])

  return (
    <div ref={boxRef} className="pointer-events-none absolute inset-0">
      <canvas ref={canvasRef} style={{ width: '100%', height: '100%' }} aria-hidden="true" />
    </div>
  )
}

export default function Stage({
  camera,
  prediction,
  mode,
  paused,
  uploadedPreview,
  uploading,
  error,
  onTogglePause,
  onPickFile,
  onClearUpload,
  onRequestCamera,
}: StageProps) {
  const [aspect, setAspect] = useState(4 / 3)

  const onMetadata = useCallback(() => {
    const video = camera.videoRef.current
    if (video && video.videoWidth > 0) setAspect(video.videoWidth / video.videoHeight)
  }, [camera.videoRef])

  const showVideo = mode === 'camera'
  const active = Boolean(prediction)

  return (
    <div className="overflow-hidden rounded-xl2 border border-line bg-paper-card shadow-card">
      <div className="relative bg-ink" style={{ aspectRatio: String(aspect) }}>
        {showVideo ? (
          <>
            <video
              ref={camera.videoRef}
              playsInline
              muted
              autoPlay
              onLoadedMetadata={onMetadata}
              className="h-full w-full scale-x-[-1] object-contain"
              aria-label="Live camera preview"
            />
            {camera.state === 'active' && <LandmarkOverlay prediction={prediction} mirrored />}

            {camera.state !== 'active' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 px-8 text-center">
                <div className="flex h-11 w-11 items-center justify-center rounded-full border border-paper/25">
                  <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true" className="text-paper/80">
                    <rect x="2.5" y="5.5" width="15" height="10" rx="2.5" stroke="currentColor" strokeWidth="1.3" />
                    <circle cx="10" cy="10.5" r="2.4" stroke="currentColor" strokeWidth="1.3" />
                  </svg>
                </div>
                <p className="max-w-[36ch] text-[0.82rem] leading-relaxed text-paper/75">
                  {camera.message ??
                    'Camera is off. Enable it to recognise handshapes live, or upload a still image instead.'}
                </p>
                <div className="flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    onClick={onRequestCamera}
                    className="rounded-full bg-paper px-4 py-2 text-xs font-medium text-ink transition-colors hover:bg-paper-card"
                    disabled={camera.state === 'requesting'}
                  >
                    {camera.state === 'requesting' ? 'Requesting access…' : 'Enable camera'}
                  </button>
                  <button
                    type="button"
                    onClick={onPickFile}
                    className="rounded-full border border-paper/25 px-4 py-2 text-xs font-medium text-paper/85 transition-colors hover:border-paper/50"
                  >
                    Upload image
                  </button>
                </div>
              </div>
            )}
          </>
        ) : (
          <div className="absolute inset-0 flex items-center justify-center">
            {uploadedPreview ? (
              <img src={uploadedPreview} alt="Uploaded hand sign" className="h-full w-full object-contain" />
            ) : (
              <p className="px-8 text-center text-[0.82rem] text-paper/60">No image selected.</p>
            )}
            {uploadedPreview && <LandmarkOverlay prediction={prediction} mirrored={false} />}
          </div>
        )}

        {/* State ribbon: unmistakable about what the system currently believes. */}
        <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2">
          {showVideo && camera.state === 'active' ? (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-ink/70 px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.1em] text-paper/90 backdrop-blur">
              <span className={`h-1.5 w-1.5 rounded-full ${paused ? 'bg-warn' : 'animate-breathe bg-signal'}`} />
              {paused ? 'Paused' : 'Live'}
            </span>
          ) : null}
          {prediction && <StatusChip status={prediction.status} size="sm" className="bg-paper-card/95 backdrop-blur" />}
        </div>

        {uploading && (
          <div className="absolute inset-0 flex items-center justify-center bg-ink/55 backdrop-blur-[2px]">
            <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-paper">Classifying…</span>
          </div>
        )}

        {!active && !uploading && showVideo && camera.state === 'active' && (
          <div className="pointer-events-none absolute inset-x-0 bottom-0 flex justify-center pb-4">
            <span className="rounded-full bg-ink/60 px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-paper/80 backdrop-blur">
              {paused ? 'Recognition paused — press Resume when ready' : 'Waiting for a hand'}
            </span>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-4 py-3">
        <div className="flex items-center gap-2">
          {showVideo ? (
            camera.state === 'active' ? (
              <>
                <button type="button" onClick={onTogglePause} className="btn-quiet !px-3 !py-1.5 !text-[12px]">
                  {paused ? 'Resume' : 'Pause'}
                </button>
                <button type="button" onClick={camera.stop} className="btn-quiet !px-3 !py-1.5 !text-[12px]">
                  Stop camera
                </button>
              </>
            ) : (
              <button type="button" onClick={onRequestCamera} className="btn-quiet !px-3 !py-1.5 !text-[12px]">
                Start camera
              </button>
            )
          ) : (
            <>
              <button type="button" onClick={onPickFile} className="btn-quiet !px-3 !py-1.5 !text-[12px]">
                {uploadedPreview ? 'Choose another' : 'Upload image'}
              </button>
              {uploadedPreview && (
                <button type="button" onClick={onClearUpload} className="btn-quiet !px-3 !py-1.5 !text-[12px]">
                  Remove
                </button>
              )}
            </>
          )}
        </div>

        <p className="font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint">
          {mode === 'camera'
            ? paused
              ? 'recognition paused'
              : prediction
                ? `${prediction.timing.total.toFixed(0)} ms round-trip`
                : camera.state === 'active'
                  ? 'streaming · 4 fps'
                  : 'camera idle'
            : prediction
              ? `${prediction.timing.total.toFixed(0)} ms · ${prediction.frame.width}×${prediction.frame.height}`
              : 'awaiting image'}
        </p>
      </div>

      {(error || (prediction && prediction.status !== 'recognized' && prediction.rejection.reason)) && (
        <div className="border-t border-line bg-paper px-4 py-2.5">
          <p className="text-[11.5px] leading-relaxed text-ink-muted">
            {error ?? rejectionReason(prediction?.rejection.reason)}
          </p>
        </div>
      )}
    </div>
  )
}
