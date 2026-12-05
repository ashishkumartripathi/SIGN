import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  BookOpen,
  Camera,
  CameraOff,
  CheckCircle2,
  Copy,
  Delete,
  Eye,
  HelpCircle,
  History,
  RotateCcw,
  Hand,
  Space,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
} from 'lucide-react'
import { Navbar, Footer } from '../components/BrandMark'
import {
  ApiError,
  fetchGestures,
  fetchHealth,
  predictFrame,
  predictImageFile,
} from '../lib/api'
import type {
  GestureDefinition,
  HealthResponse,
  PredictionResponse,
  RecognitionMode,
  RecognitionStatus,
} from '../types/api'

interface HistoryEntry {
  id: string
  time: string
  gestureName: string
  meaning: string
  confidence: number
  margin: number
  mode: RecognitionMode
  source: 'camera' | 'upload'
}

const STATUS_META: Record<
  RecognitionStatus,
  { label: string; pillClass: string; borderClass: string }
> = {
  camera_off: {
    label: 'Camera Not Connected',
    pillClass: 'bg-gray-100 text-gray-700 border-gray-200',
    borderClass: 'border-gray-200',
  },
  no_hand: {
    label: 'No Hand Detected',
    pillClass: 'bg-slate-100 text-slate-700 border-slate-300',
    borderClass: 'border-slate-300',
  },
  hand_detected: {
    label: 'Hand Detected — Stabilizing',
    pillClass: 'bg-blue-50 text-blue-700 border-blue-200',
    borderClass: 'border-blue-300',
  },
  recognized: {
    label: 'Gesture Recognized',
    pillClass: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    borderClass: 'border-emerald-300',
  },
  uncertain: {
    label: 'Gesture Uncertain',
    pillClass: 'bg-amber-50 text-amber-800 border-amber-200',
    borderClass: 'border-amber-300',
  },
  unsupported: {
    label: 'Unsupported Gesture',
    pillClass: 'bg-orange-50 text-orange-800 border-orange-200',
    borderClass: 'border-orange-300',
  },
  error: {
    label: 'Model / Camera Error',
    pillClass: 'bg-red-50 text-red-700 border-red-200',
    borderClass: 'border-red-300',
  },
}

function LandmarkOverlay({
  prediction,
  mirrored,
}: {
  prediction: PredictionResponse | null
  mirrored: boolean
}) {
  if (!prediction || !prediction.hand_detected || prediction.landmarks.length !== 21) {
    return null
  }
  const pts = prediction.landmarks
  const mx = (x: number) => (mirrored ? 1 - x : x)

  return (
    <svg
      viewBox="0 0 1 1"
      preserveAspectRatio="none"
      className="pointer-events-none absolute inset-0 h-full w-full"
      aria-hidden="true"
    >
      {prediction.bbox && (
        <rect
          x={mirrored ? 1 - prediction.bbox.x_max : prediction.bbox.x_min}
          y={prediction.bbox.y_min}
          width={prediction.bbox.x_max - prediction.bbox.x_min}
          height={prediction.bbox.y_max - prediction.bbox.y_min}
          fill="none"
          stroke={prediction.status === 'recognized' ? '#059669' : '#0D9488'}
          strokeWidth="0.004"
          strokeDasharray="0.014 0.01"
          rx="0.01"
        />
      )}
      {prediction.connections.map(([a, b], idx) => {
        const pa = pts[a]
        const pb = pts[b]
        if (!pa || !pb) return null
        return (
          <line
            key={idx}
            x1={mx(pa.x)}
            y1={pa.y}
            x2={mx(pb.x)}
            y2={pb.y}
            stroke="#0D9488"
            strokeWidth="0.0045"
            strokeOpacity="0.85"
          />
        )
      })}
      {pts.map((pt, idx) => (
        <circle
          key={idx}
          cx={mx(pt.x)}
          cy={pt.y}
          r={idx === 0 ? 0.012 : [4, 8, 12, 16, 20].includes(idx) ? 0.01 : 0.007}
          fill={idx === 0 ? '#111827' : [4, 8, 12, 16, 20].includes(idx) ? '#1D4ED8' : '#FFFFFF'}
          stroke="#0D9488"
          strokeWidth="0.003"
        />
      ))}
    </svg>
  )
}

export default function AppStudio() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [mode, setMode] = useState<RecognitionMode>('landmark_core')
  const [vocabulary, setVocabulary] = useState<GestureDefinition[]>([])
  const [showVocab, setShowVocab] = useState(false)

  // Camera & upload state
  const [cameraActive, setCameraActive] = useState(false)
  const [mirrored, setMirrored] = useState(true)
  const [throttleMs, setThrottleMs] = useState(450)
  const [confirmTarget, setConfirmTarget] = useState(3)
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState<string | null>(null)

  // Inference state
  const [uiStatus, setUiStatus] = useState<RecognitionStatus>('camera_off')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [stabilityCount, setStabilityCount] = useState(0)

  // Text composition & speech
  const [composedText, setComposedText] = useState('')
  const [undoStack, setUndoStack] = useState<string[]>([])
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [autoSpeak, setAutoSpeak] = useState(false)
  const [speechRate, setSpeechRate] = useState(1.0)
  const [copied, setCopied] = useState(false)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const inFlightRef = useRef(false)
  const stabilityRef = useRef<{ gestureId: string | null; count: number; lastCommittedId: string | null; cooldownUntil: number }>({
    gestureId: null,
    count: 0,
    lastCommittedId: null,
    cooldownUntil: 0,
  })

  // Load backend health & vocabulary
  useEffect(() => {
    fetchHealth()
      .then((h) => setHealth(h))
      .catch(() => setErrorMessage('Unable to reach SignScribe backend at /api/v1/health.'))
  }, [])

  useEffect(() => {
    const vocabMode = mode === 'asl_cnn' ? 'asl_cnn' : 'landmark_core'
    fetchGestures(vocabMode)
      .then(setVocabulary)
      .catch(() => setVocabulary([]))
  }, [mode])

  const speakPhrase = useCallback(
    (text: string) => {
      if (!text.trim() || typeof window === 'undefined' || !('speechSynthesis' in window)) {
        return
      }
      window.speechSynthesis.cancel()
      const utter = new SpeechSynthesisUtterance(text)
      utter.rate = speechRate
      window.speechSynthesis.speak(utter)
    },
    [speechRate],
  )

  const applyGestureToText = useCallback(
    (pred: PredictionResponse, source: 'camera' | 'upload') => {
      if (!pred.gesture_id || !pred.meaning) return

      setComposedText((prev) => {
        setUndoStack((u) => [...u.slice(-24), prev])
        if (pred.action === 'delete') {
          return prev.slice(0, -1)
        }
        if (pred.action === 'space') {
          return prev.endsWith(' ') || prev.length === 0 ? prev : `${prev} `
        }
        if (pred.action === 'append_char') {
          return `${prev}${pred.text_token ?? pred.meaning ?? ''}`
        }
        const token = pred.text_token ?? pred.meaning ?? ''
        if (!prev) return token
        return prev.endsWith(' ') ? `${prev}${token}` : `${prev} ${token}`
      })

      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          time: new Date().toLocaleTimeString(),
          gestureName: pred.display_name ?? pred.gesture_id ?? 'Unknown',
          meaning: pred.meaning ?? '',
          confidence: pred.confidence,
          margin: pred.margin,
          mode: pred.mode,
          source,
        },
        ...prev.slice(0, 29),
      ])

      if (autoSpeak && pred.action !== 'delete' && pred.action !== 'space') {
        speakPhrase(pred.meaning)
      }
    },
    [autoSpeak, speakPhrase],
  )

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setCameraActive(false)
    setStabilityCount(0)
    stabilityRef.current = { gestureId: null, count: 0, lastCommittedId: null, cooldownUntil: 0 }
    if (!uploadedPreviewUrl) {
      setUiStatus('camera_off')
      setPrediction(null)
    }
  }, [uploadedPreviewUrl])

  const startCamera = useCallback(async () => {
    setErrorMessage(null)
    setUploadedPreviewUrl(null)
    if (!navigator.mediaDevices?.getUserMedia) {
      setUiStatus('error')
      setErrorMessage('Camera API (navigator.mediaDevices.getUserMedia) is unavailable in this browser.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraActive(true)
      setUiStatus('no_hand')
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Camera permission denied or device unavailable.'
      setUiStatus('error')
      setErrorMessage(`Camera unavailable: ${msg}`)
      setCameraActive(false)
    }
  }, [])

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop())
      }
    }
  }, [])

  // Controlled throttled frame loop
  useEffect(() => {
    if (!cameraActive) return

    const timer = window.setInterval(async () => {
      if (document.hidden || inFlightRef.current) return
      const video = videoRef.current
      if (!video || video.readyState < 2 || video.videoWidth === 0) return

      const canvas = captureCanvasRef.current ?? document.createElement('canvas')
      captureCanvasRef.current = canvas
      const targetW = Math.min(640, video.videoWidth)
      const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW)
      canvas.width = targetW
      canvas.height = targetH
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.drawImage(video, 0, 0, targetW, targetH)
      const dataUrl = canvas.toDataURL('image/jpeg', 0.82)

      inFlightRef.current = true
      try {
        const res = await predictFrame(dataUrl, mode)
        setPrediction(res)
        setErrorMessage(null)

        if (!res.hand_detected) {
          stabilityRef.current = {
            gestureId: null,
            count: 0,
            lastCommittedId: null,
            cooldownUntil: 0,
          }
          setStabilityCount(0)
          setUiStatus('no_hand')
          return
        }

        if (res.status !== 'recognized' || !res.gesture_id) {
          stabilityRef.current.gestureId = null
          stabilityRef.current.count = 0
          setStabilityCount(0)
          setUiStatus(res.status === 'unsupported' ? 'unsupported' : 'uncertain')
          return
        }

        // Temporal confirmation window
        const st = stabilityRef.current
        if (st.gestureId === res.gesture_id) {
          st.count += 1
        } else {
          st.gestureId = res.gesture_id
          st.count = 1
        }
        setStabilityCount(Math.min(st.count, confirmTarget))

        const now = Date.now()
        if (st.count < confirmTarget) {
          setUiStatus('hand_detected')
        } else {
          setUiStatus('recognized')
          const sameAsLast = st.lastCommittedId === res.gesture_id
          if (!sameAsLast || now >= st.cooldownUntil) {
            applyGestureToText(res, 'camera')
            st.lastCommittedId = res.gesture_id
            st.cooldownUntil = now + 2000
          }
        }
      } catch (err) {
        const msg = err instanceof ApiError ? err.message : 'Inference request failed.'
        setUiStatus('error')
        setErrorMessage(msg)
      } finally {
        inFlightRef.current = false
      }
    }, throttleMs)

    return () => window.clearInterval(timer)
  }, [applyGestureToText, cameraActive, confirmTarget, mode, throttleMs])

  const handleImageUpload = async (file: File) => {
    if (cameraActive) {
      stopCamera()
    }
    setErrorMessage(null)
    if (file.size > 5 * 1024 * 1024) {
      setUiStatus('error')
      setErrorMessage('File exceeds 5 MB upload limit.')
      return
    }

    const url = URL.createObjectURL(file)
    setUploadedPreviewUrl(url)
    setUiStatus('hand_detected')

    try {
      const res = await predictImageFile(file, mode)
      setPrediction(res)
      if (!res.hand_detected) {
        setUiStatus('no_hand')
      } else if (res.status === 'recognized') {
        setUiStatus('recognized')
        applyGestureToText(res, 'upload')
      } else {
        setUiStatus(res.status)
      }
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Image upload failed.'
      setUiStatus('error')
      setErrorMessage(msg)
    }
  }

  const handleUndo = () => {
    if (undoStack.length === 0) return
    const prev = undoStack[undoStack.length - 1]
    setUndoStack((u) => u.slice(0, -1))
    setComposedText(prev)
  }

  const handleClearText = () => {
    if (!composedText) return
    setUndoStack((u) => [...u.slice(-24), composedText])
    setComposedText('')
  }

  const handleCopy = async () => {
    if (!composedText) return
    await navigator.clipboard.writeText(composedText)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  const statusMeta = STATUS_META[uiStatus]
  const mlAvailable = Boolean(health?.modes?.landmark_ml?.available)

  const modeSummary = useMemo(() => {
    if (mode === 'landmark_core') return '12-gesture normalized MediaPipe geometry'
    if (mode === 'landmark_ml') return 'Custom trained scikit-learn landmark model'
    return 'MediaPipe ROI crop + audited Keras ASL CNN (28 classes)'
  }, [mode])

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF9F6] text-[#111827]">
      <Navbar />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6 lg:px-8">
        {/* Top Control Bar */}
        <div className="flex flex-col gap-4 rounded-2xl border border-gray-200 bg-white p-5 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="font-display text-2xl font-bold text-[#111827]">
                Recognition Studio
              </h1>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${statusMeta.pillClass}`}
                role="status"
                aria-live="polite"
              >
                <span className="h-2 w-2 rounded-full bg-current" />
                {statusMeta.label}
              </span>
            </div>
            <p className="mt-1 text-xs text-[#6B7280]">{modeSummary}</p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <label className="text-xs font-semibold text-[#4B5563]" htmlFor="mode-select">
              Engine Mode:
            </label>
            <select
              id="mode-select"
              value={mode}
              onChange={(e) => setMode(e.target.value as RecognitionMode)}
              className="rounded-xl border border-gray-300 bg-[#FAF9F6] px-3 py-2 text-xs font-semibold text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
            >
              <option value="landmark_core">Landmark Core (12 Gestures)</option>
              <option value="landmark_ml" disabled={!mlAvailable}>
                Landmark ML {mlAvailable ? '(Trained Active)' : '(Train in Dataset Studio)'}
              </option>
              <option value="asl_cnn">ASL Fingerspelling (Audited CNN)</option>
            </select>

            <button
              type="button"
              onClick={() => setShowVocab((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-gray-200 bg-white px-3 py-2 text-xs font-semibold text-[#111827] hover:bg-gray-50"
            >
              <BookOpen className="h-3.5 w-3.5 text-[#1D4ED8]" />
              {showVocab ? 'Hide Vocabulary' : `Vocabulary (${vocabulary.length})`}
            </button>
          </div>
        </div>

        {/* Error Alert */}
        {errorMessage && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-3 rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{errorMessage}</span>
          </div>
        )}

        {/* Vocabulary Drawer */}
        {showVocab && (
          <section className="mt-4 rounded-2xl border border-gray-200 bg-white p-5">
            <h2 className="font-display text-sm font-bold text-[#111827]">
              Documented Vocabulary ({mode === 'asl_cnn' ? 'ASL Fingerspelling' : 'Landmark Core'})
            </h2>
            <div className="mt-3 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
              {vocabulary.map((g) => (
                <div key={g.gesture_id} className="rounded-xl border border-gray-200 bg-[#FAF9F6] p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-xs text-[#111827]">{g.display_name}</span>
                    <span className="rounded bg-[#1D4ED8]/10 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[#1D4ED8]">
                      {g.meaning}
                    </span>
                  </div>
                  <p className="mt-1.5 text-[11px] text-[#4B5563] leading-snug">
                    {g.hand_configuration}
                  </p>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Main 2-Column Workspace */}
        <div className="mt-6 grid gap-6 lg:grid-cols-12">
          {/* LEFT: Video / Image Input + Landmark Overlay */}
          <section className="lg:col-span-6 space-y-4">
            <div className={`rounded-3xl border-2 bg-white p-5 transition-colors ${statusMeta.borderClass}`}>
              <div className="flex items-center justify-between mb-3">
                <span className="font-display text-sm font-bold text-[#111827]">
                  Visual Input & Landmark Overlay
                </span>
                {prediction && (
                  <span className="font-mono text-[11px] text-[#6B7280]">
                    {prediction.latency_ms} ms · {prediction.model_version}
                  </span>
                )}
              </div>

              <div className="relative aspect-[4/3] w-full overflow-hidden rounded-2xl bg-[#111827]">
                <video
                  ref={videoRef}
                  muted
                  playsInline
                  className={`h-full w-full object-cover ${cameraActive ? 'block' : 'hidden'} ${
                    mirrored ? '-scale-x-100' : ''
                  }`}
                />

                {!cameraActive && uploadedPreviewUrl && (
                  <img
                    src={uploadedPreviewUrl}
                    alt="Uploaded gesture preview"
                    className="h-full w-full object-contain bg-gray-950"
                  />
                )}

                {!cameraActive && !uploadedPreviewUrl && (
                  <div className="flex h-full flex-col items-center justify-center px-6 text-center text-gray-300">
                    <Hand className="h-12 w-12 text-gray-400" />
                    <p className="mt-3 font-display text-base font-semibold text-white">
                      Camera is inactive
                    </p>
                    <p className="mt-1 max-w-xs text-xs text-gray-400">
                      Click Start Camera for throttled real-time inference or upload a static hand
                      image below.
                    </p>
                  </div>
                )}

                <LandmarkOverlay
                  prediction={prediction}
                  mirrored={cameraActive ? mirrored : false}
                />

                {prediction?.edge_clipped && (
                  <div className="absolute bottom-3 left-3 rounded-lg bg-amber-950/90 px-2.5 py-1 text-[11px] font-medium text-amber-200">
                    Hand near frame border — center your hand for higher accuracy
                  </div>
                )}
                {prediction && prediction.hand_count > 1 && (
                  <div className="absolute top-3 left-3 rounded-lg bg-slate-900/90 px-2.5 py-1 text-[11px] font-medium text-slate-200">
                    {prediction.hand_count} hands detected — tracking largest hand
                  </div>
                )}
              </div>

              {/* Camera & Upload Controls */}
              <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  {!cameraActive ? (
                    <button
                      type="button"
                      onClick={startCamera}
                      className="inline-flex items-center gap-2 rounded-xl bg-[#1D4ED8] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#1E40AF]"
                    >
                      <Camera className="h-4 w-4" />
                      Start Camera
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={stopCamera}
                      className="inline-flex items-center gap-2 rounded-xl bg-red-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-red-700"
                    >
                      <CameraOff className="h-4 w-4" />
                      Stop Camera
                    </button>
                  )}

                  <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-gray-300 bg-white px-4 py-2.5 text-sm font-semibold text-[#111827] hover:bg-gray-50">
                    <Upload className="h-4 w-4 text-[#1D4ED8]" />
                    Upload Image
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/webp,image/bmp"
                      className="sr-only"
                      onChange={(e) => {
                        const file = e.target.files?.[0]
                        if (file) void handleImageUpload(file)
                        e.currentTarget.value = ''
                      }}
                    />
                  </label>
                </div>

                {cameraActive && (
                  <label className="inline-flex items-center gap-2 text-xs font-medium text-[#4B5563] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={mirrored}
                      onChange={(e) => setMirrored(e.target.checked)}
                      className="rounded border-gray-300 text-[#1D4ED8]"
                    />
                    Mirror Preview
                  </label>
                )}
              </div>

              {/* Throttling & Stability Controls */}
              <div className="mt-4 grid gap-4 rounded-2xl bg-[#FAF9F6] p-4 sm:grid-cols-2 border border-gray-100">
                <div>
                  <div className="flex justify-between text-xs font-medium text-[#4B5563]">
                    <span>Frame Interval</span>
                    <span className="font-mono">{throttleMs} ms</span>
                  </div>
                  <input
                    type="range"
                    min={300}
                    max={1000}
                    step={50}
                    value={throttleMs}
                    onChange={(e) => setThrottleMs(Number(e.target.value))}
                    className="mt-1.5 w-full accent-[#1D4ED8]"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs font-medium text-[#4B5563]">
                    <span>Confirmation Window</span>
                    <span className="font-mono">
                      {stabilityCount} / {confirmTarget} frames
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={5}
                    step={1}
                    value={confirmTarget}
                    onChange={(e) => setConfirmTarget(Number(e.target.value))}
                    className="mt-1.5 w-full accent-[#0D9488]"
                  />
                </div>
              </div>
            </div>

            {/* Inference Telemetry Card */}
            <div className="rounded-3xl border border-gray-200 bg-white p-5">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-sm font-bold text-[#111827]">
                  Live Inference Telemetry
                </h2>
                {prediction?.handedness && (
                  <span className="font-mono text-xs text-[#0D9488]">
                    {prediction.handedness} Hand
                  </span>
                )}
              </div>

              {prediction ? (
                <div className="mt-3 space-y-3">
                  <div className="flex items-center justify-between rounded-2xl bg-[#FAF9F6] p-4 border border-gray-100">
                    <div>
                      <div className="text-xs text-[#6B7280]">Current Output</div>
                      <div className="mt-0.5 font-display text-2xl font-bold text-[#111827]">
                        {prediction.status === 'recognized'
                          ? `${prediction.display_name} → ${prediction.meaning}`
                          : prediction.status === 'no_hand'
                            ? 'No hand in frame'
                            : `Rejected (${prediction.rejection_reason ?? prediction.status})`}
                      </div>
                    </div>
                    <div className="text-right font-mono">
                      <div className="text-sm font-bold text-[#1D4ED8]">
                        {(prediction.confidence * 100).toFixed(1)}%
                      </div>
                      <div className="text-[11px] text-[#6B7280]">
                        margin {(prediction.margin * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>

                  {prediction.top_candidates.length > 0 && (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {prediction.top_candidates.map((cand) => (
                        <div
                          key={cand.gesture_id}
                          className="rounded-xl border border-gray-200 bg-white px-3 py-2 text-xs"
                        >
                          <div className="truncate font-semibold text-[#111827]">
                            {cand.display_name}
                          </div>
                          <div className="font-mono text-[11px] text-[#6B7280]">
                            {(cand.probability * 100).toFixed(1)}%
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <p className="mt-2 text-xs text-[#6B7280] flex items-center gap-1.5">
                  <HelpCircle className="h-3.5 w-3.5" />
                  Start camera or upload an image to inspect confidence, margin, and 21 landmarks.
                </p>
              )}
            </div>
          </section>

          {/* RIGHT: Text Construction & Session History */}
          <section className="lg:col-span-6 space-y-4">
            <div className="rounded-3xl border border-gray-200 bg-white p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-display text-lg font-bold text-[#111827]">
                  Text Composition Pad
                </h2>
                <div className="flex items-center gap-3">
                  <label className="inline-flex items-center gap-1.5 text-xs font-medium text-[#4B5563] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={autoSpeak}
                      onChange={(e) => setAutoSpeak(e.target.checked)}
                      className="rounded border-gray-300 text-[#1D4ED8]"
                    />
                    Auto-Speak
                  </label>
                  <div className="flex items-center gap-1.5 text-xs text-[#6B7280]">
                    <span>Rate</span>
                    <input
                      type="range"
                      min={0.7}
                      max={1.6}
                      step={0.1}
                      value={speechRate}
                      onChange={(e) => setSpeechRate(Number(e.target.value))}
                      className="w-16 accent-[#1D4ED8]"
                    />
                  </div>
                </div>
              </div>

              <textarea
                value={composedText}
                onChange={(e) => setComposedText(e.target.value)}
                rows={5}
                placeholder="Confirmed gestures append here. You can also type or edit text directly..."
                aria-label="Composed gesture text"
                className="mt-3 w-full rounded-2xl border border-gray-200 bg-[#FAF9F6] p-4 font-sans text-base text-[#111827] placeholder:text-gray-400 focus:border-[#1D4ED8] focus:bg-white focus:outline-none"
              />

              <div className="mt-3 flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setUndoStack((u) => [...u.slice(-24), composedText])
                    setComposedText((p) => (p.endsWith(' ') ? p : `${p} `))
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-gray-200 bg-white px-3 py-2 text-xs font-semibold text-[#111827] hover:bg-gray-50"
                >
                  <Space className="h-3.5 w-3.5" />
                  Space
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (!composedText) return
                    setUndoStack((u) => [...u.slice(-24), composedText])
                    setComposedText((p) => p.slice(0, -1))
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-gray-200 bg-white px-3 py-2 text-xs font-semibold text-[#111827] hover:bg-gray-50"
                >
                  <Delete className="h-3.5 w-3.5" />
                  Backspace
                </button>
                <button
                  type="button"
                  onClick={handleUndo}
                  disabled={undoStack.length === 0}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-gray-200 bg-white px-3 py-2 text-xs font-semibold text-[#111827] hover:bg-gray-50 disabled:opacity-40"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Undo
                </button>
                <button
                  type="button"
                  onClick={handleClearText}
                  disabled={!composedText}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-gray-200 bg-white px-3 py-2 text-xs font-semibold text-red-600 hover:bg-red-50 disabled:opacity-40"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear
                </button>

                <div className="ml-auto flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleCopy}
                    disabled={!composedText}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-gray-200 bg-white px-3 py-2 text-xs font-semibold text-[#111827] hover:bg-gray-50 disabled:opacity-40"
                  >
                    {copied ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                    {copied ? 'Copied' : 'Copy'}
                  </button>
                  <button
                    type="button"
                    onClick={() => speakPhrase(composedText)}
                    disabled={!composedText.trim()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#0D9488] px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-40"
                  >
                    <Volume2 className="h-3.5 w-3.5" />
                    Speak
                  </button>
                  <button
                    type="button"
                    onClick={() => window.speechSynthesis?.cancel()}
                    className="inline-flex items-center gap-1 rounded-xl border border-gray-200 bg-white px-2.5 py-2 text-xs font-semibold text-[#4B5563] hover:bg-gray-50"
                    title="Stop speech"
                  >
                    <VolumeX className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </div>

            {/* Session History */}
            <div className="rounded-3xl border border-gray-200 bg-white p-5">
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <History className="h-4 w-4 text-[#1D4ED8]" />
                  <h2 className="font-display text-sm font-bold text-[#111827]">
                    Session Recognition History
                  </h2>
                </div>
                {history.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setHistory([])}
                    className="text-xs font-medium text-[#6B7280] hover:text-red-600"
                  >
                    Clear History
                  </button>
                )}
              </div>

              {history.length === 0 ? (
                <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-gray-200 bg-[#FAF9F6] py-10 text-center">
                  <Eye className="h-6 w-6 text-gray-400" />
                  <p className="mt-2 text-xs text-[#6B7280]">
                    No confirmed detections yet in this session.
                  </p>
                </div>
              ) : (
                <ul className="max-h-72 space-y-2 overflow-y-auto pr-1">
                  {history.map((item) => (
                    <li
                      key={item.id}
                      className="flex items-center justify-between rounded-xl border border-gray-100 bg-[#FAF9F6] px-3.5 py-2.5 text-xs"
                    >
                      <div>
                        <span className="font-semibold text-[#111827]">{item.gestureName}</span>
                        <span className="mx-1.5 text-gray-400">→</span>
                        <span className="font-mono font-semibold text-[#1D4ED8]">{item.meaning}</span>
                        <div className="mt-0.5 text-[11px] text-[#6B7280]">
                          {item.time} · {item.source} · {item.mode}
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[11px] font-semibold text-[#059669]">
                          {(item.confidence * 100).toFixed(0)}%
                        </span>
                        <button
                          type="button"
                          onClick={() => speakPhrase(item.meaning)}
                          className="rounded-lg p-1.5 text-[#4B5563] hover:bg-white hover:text-[#1D4ED8]"
                          aria-label={`Speak ${item.meaning}`}
                        >
                          <Volume2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>
        </div>
      </main>

      <Footer />
    </div>
  )
}
