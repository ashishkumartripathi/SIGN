import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, api } from './api'
import type { Prediction, RecognitionEngineName } from './types'

export interface RecognitionLoopOptions {
  videoRef: React.RefObject<HTMLVideoElement>
  enabled: boolean
  paused?: boolean
  engine?: RecognitionEngineName
  /** Target inference rate. 4 Hz is enough for a stability window of 3 frames
   *  (~0.75 s to confirm) while keeping one CPU core cool. */
  fps?: number
  /** Longest edge sent to the server. Larger costs bandwidth, not accuracy:
   *  normalized landmarks are resolution-independent for normal framing. */
  maxEdge?: number
  onResult?: (prediction: Prediction) => void
}

export interface RecognitionLoop {
  prediction: Prediction | null
  error: string | null
  latencyMs: number | null
  framesSent: number
  isBusy: boolean
}

const sleep = (ms: number) => new Promise<void>((resolve) => window.setTimeout(resolve, ms))

export function useRecognition({
  videoRef,
  enabled,
  paused = false,
  engine = 'landmark_core',
  fps = 4,
  maxEdge = 640,
  onResult,
}: RecognitionLoopOptions): RecognitionLoop {
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [latencyMs, setLatencyMs] = useState<number | null>(null)
  const [framesSent, setFramesSent] = useState(0)
  const [isBusy, setIsBusy] = useState(false)

  // Kept in refs so the loop body never needs to be re-created mid-flight.
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const generationRef = useRef(0)
  const onResultRef = useRef(onResult)
  onResultRef.current = onResult
  const busyRef = useRef(false)
  const failuresRef = useRef(0)

  const capture = useCallback((): string | null => {
    const video = videoRef.current
    if (!video || video.readyState < 2 || video.videoWidth === 0) return null
    const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight))
    const width = Math.round(video.videoWidth * scale)
    const height = Math.round(video.videoHeight * scale)

    if (!canvasRef.current) canvasRef.current = document.createElement('canvas')
    const canvas = canvasRef.current
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    const ctx = canvas.getContext('2d', { alpha: false })
    if (!ctx) return null
    ctx.drawImage(video, 0, 0, width, height)
    // 0.72 keeps hand edges legible at ~40-70 KB; 0.5 visibly blurs fingers.
    return canvas.toDataURL('image/jpeg', 0.72)
  }, [maxEdge, videoRef])

  useEffect(() => {
    generationRef.current += 1
    const myGen = generationRef.current

    if (!enabled || paused) {
      abortRef.current?.abort()
      abortRef.current = null
      busyRef.current = false
      setIsBusy(false)
      if (!enabled) {
        setPrediction(null)
        setError(null)
      }
      return
    }

    let cancelled = false
    const interval = Math.max(120, Math.round(1000 / fps))

    const loop = async () => {
      while (!cancelled && generationRef.current === myGen) {
        const started = performance.now()

        // Hidden tab: do not spend CPU or bandwidth on frames nobody sees.
        if (document.visibilityState !== 'visible') {
          await sleep(500)
          continue
        }
        if (busyRef.current) {
          await sleep(interval)
          continue
        }

        const frame = capture()
        if (!frame) {
          await sleep(interval)
          continue
        }

        busyRef.current = true
        setIsBusy(true)
        const controller = new AbortController()
        abortRef.current = controller
        try {
          const result = await api.predictFrame(frame, {
            signal: controller.signal,
            timeoutMs: 9000,
            engine,
          })
          if (cancelled || generationRef.current !== myGen) break
          failuresRef.current = 0
          setPrediction(result)
          setError(null)
          setLatencyMs(Math.round(performance.now() - started))
          setFramesSent((n) => n + 1)
          onResultRef.current?.(result)
        } catch (err) {
          if (cancelled || generationRef.current !== myGen || (err as DOMException)?.name === 'AbortError') break
          failuresRef.current += 1
          const message =
            err instanceof ApiError
              ? err.code === 'inference_busy'
                ? 'The recogniser is busy — slowing down.'
                : err.message
              : 'Recognition request failed.'
          setError(message)
          // Exponential backoff on repeated failure, capped at 3 s, so a down
          // backend does not spin the browser at 4 requests per second.
          if (failuresRef.current >= 3) {
            await sleep(Math.min(3000, 400 * failuresRef.current))
          }
        } finally {
          busyRef.current = false
          setIsBusy(false)
          abortRef.current = null
        }

        const elapsed = performance.now() - started
        const wait = Math.max(0, interval - elapsed)
        await sleep(wait)
      }
    }

    void loop()

    return () => {
      cancelled = true
      abortRef.current?.abort()
      abortRef.current = null
      busyRef.current = false
    }
  }, [capture, enabled, paused, engine, fps])

  return { prediction, error, latencyMs, framesSent, isBusy }
}
