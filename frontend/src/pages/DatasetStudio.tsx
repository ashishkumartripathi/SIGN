import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  Camera,
  CameraOff,
  CheckCircle2,
  Database,
  Play,
  RotateCcw,
  ShieldCheck,
  Upload,
} from 'lucide-react'
import { Footer, Navbar } from '../components/BrandMark'
import {
  ApiError,
  fetchDatasets,
  fetchGestures,
  fetchModels,
  promoteModelVersion,
  rollbackModelFamily,
  saveDatasetSample,
  trainDatasetModel,
} from '../lib/api'
import type { DatasetSummary, GestureDefinition, ModelRegistryResponse } from '../types/api'

export default function DatasetStudio() {
  const [consentGranted, setConsentGranted] = useState(false)
  const [datasetId, setDatasetId] = useState('local_custom')
  const [label, setLabel] = useState('open_palm')
  const [subjectId, setSubjectId] = useState('user_1')
  const [sessionId, setSessionId] = useState('session_1')

  const [gestures, setGestures] = useState<GestureDefinition[]>([])
  const [datasets, setDatasets] = useState<DatasetSummary[]>([])
  const [registry, setRegistry] = useState<ModelRegistryResponse | null>(null)
  const [cameraActive, setCameraActive] = useState(false)
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null)
  const [trainingReport, setTrainingReport] = useState<Record<string, unknown> | null>(null)
  const [isTraining, setIsTraining] = useState(false)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)

  const refreshAll = useCallback(async () => {
    try {
      const [ds, reg, g] = await Promise.all([
        fetchDatasets(),
        fetchModels(),
        fetchGestures('landmark_core'),
      ])
      setDatasets(ds)
      setRegistry(reg)
      setGestures(g)
    } catch {
      setFeedback({ kind: 'err', text: 'Failed to load dataset/registry state from backend.' })
    }
  }, [])

  useEffect(() => {
    void refreshAll()
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop())
      }
    }
  }, [refreshAll])

  const toggleCamera = async () => {
    if (cameraActive) {
      streamRef.current?.getTracks().forEach((t) => t.stop())
      streamRef.current = null
      setCameraActive(false)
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
    } catch {
      setFeedback({ kind: 'err', text: 'Could not open webcam for sample capture.' })
    }
  }

  const submitBase64Sample = async (b64: string) => {
    setFeedback(null)
    try {
      const res = await saveDatasetSample({
        dataset_id: datasetId,
        label,
        subject_id: subjectId,
        session_id: sessionId,
        consent_granted: consentGranted,
        image_base64: b64,
      })
      setFeedback({
        kind: 'ok',
        text: `Saved ${res.saved.sample_id} (${res.saved.handedness} hand) to '${datasetId}'.`,
      })
      await refreshAll()
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Sample capture failed.'
      setFeedback({ kind: 'err', text: msg })
    }
  }

  const handleCaptureFrame = async () => {
    const video = videoRef.current
    if (!video || video.readyState < 2) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0)
    await submitBase64Sample(canvas.toDataURL('image/png'))
  }

  const handleUploadSample = async (file: File) => {
    const reader = new FileReader()
    reader.onload = async () => {
      if (typeof reader.result === 'string') {
        await submitBase64Sample(reader.result)
      }
    }
    reader.readAsDataURL(file)
  }

  const handleTrain = async () => {
    setIsTraining(true)
    setFeedback(null)
    try {
      const res = await trainDatasetModel(datasetId, { min_test_f1: 0.7, auto_promote: false })
      setTrainingReport(res.metrics)
      setFeedback({
        kind: res.validated ? 'ok' : 'err',
        text: res.validated
          ? 'Training complete. Validation gate passed — review metrics and promote when ready.'
          : 'Training complete, but model did NOT pass the F1 validation gate and cannot be promoted.',
      })
      await refreshAll()
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Training failed.'
      setFeedback({ kind: 'err', text: msg })
    } finally {
      setIsTraining(false)
    }
  }

  const currentDataset = datasets.find((d) => d.dataset_id === datasetId)

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF9F6] text-[#111827]">
      <Navbar />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6 lg:px-8 space-y-6">
        <div className="rounded-3xl border border-gray-200 bg-white p-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-[#0D9488]">
                Controlled Dataset & Model Versioning
              </span>
              <h1 className="mt-1 font-display text-2xl font-bold text-[#111827]">
                Dataset Collection & Training Studio
              </h1>
              <p className="mt-1 text-sm text-[#4B5563]">
                Capture validated hand samples locally, split by subject/session to prevent leakage,
                evaluate F1 & OOD false acceptance, and manage model versions.
              </p>
            </div>
            <Database className="h-8 w-8 text-[#1D4ED8] hidden sm:block" />
          </div>

          <label className="mt-5 flex items-start gap-3 rounded-2xl border border-[#1D4ED8]/20 bg-[#FAF9F6] p-4 cursor-pointer">
            <input
              type="checkbox"
              checked={consentGranted}
              onChange={(e) => setConsentGranted(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-gray-300 text-[#1D4ED8]"
            />
            <span className="text-xs sm:text-sm text-[#111827]">
              <strong>Local Storage Consent:</strong> I explicitly consent to saving captured hand
              images and extracted landmark vectors locally under{' '}
              <code className="font-mono text-xs bg-white px-1 py-0.5 rounded border border-gray-200">
                backend/data/raw/
              </code>{' '}
              for dataset curation and training. Nothing is uploaded externally.
            </span>
          </label>
        </div>

        {feedback && (
          <div
            role="status"
            className={`flex items-center gap-2.5 rounded-2xl border px-4 py-3 text-sm ${
              feedback.kind === 'ok'
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border-red-200 bg-red-50 text-red-800'
            }`}
          >
            {feedback.kind === 'ok' ? (
              <CheckCircle2 className="h-4 w-4 shrink-0" />
            ) : (
              <AlertCircle className="h-4 w-4 shrink-0" />
            )}
            <span>{feedback.text}</span>
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-12">
          {/* Capture Panel */}
          <section className="lg:col-span-6 rounded-3xl border border-gray-200 bg-white p-6 space-y-4">
            <h2 className="font-display text-lg font-bold text-[#111827]">
              1. Controlled Sample Capture
            </h2>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-semibold text-[#4B5563]">Dataset ID</label>
                <input
                  value={datasetId}
                  onChange={(e) => setDatasetId(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-gray-300 px-3 py-2 text-sm font-mono"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#4B5563]">Gesture Label</label>
                <select
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-gray-300 px-3 py-2 text-sm"
                >
                  {gestures.map((g) => (
                    <option key={g.gesture_id} value={g.gesture_id}>
                      {g.display_name} ({g.gesture_id})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#4B5563]">Subject ID (Group)</label>
                <input
                  value={subjectId}
                  onChange={(e) => setSubjectId(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-gray-300 px-3 py-2 text-sm font-mono"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#4B5563]">Session ID</label>
                <input
                  value={sessionId}
                  onChange={(e) => setSessionId(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-gray-300 px-3 py-2 text-sm font-mono"
                />
              </div>
            </div>

            <div className="relative aspect-[4/3] w-full overflow-hidden rounded-2xl bg-[#111827]">
              <video
                ref={videoRef}
                muted
                playsInline
                className={`h-full w-full object-cover ${cameraActive ? 'block' : 'hidden'}`}
              />
              {!cameraActive && (
                <div className="flex h-full items-center justify-center text-xs text-gray-400">
                  Start camera to capture live samples or upload a file below
                </div>
              )}
            </div>

            <div className="flex flex-wrap gap-2.5">
              <button
                type="button"
                onClick={toggleCamera}
                className="inline-flex items-center gap-2 rounded-xl border border-gray-300 bg-white px-4 py-2.5 text-sm font-semibold text-[#111827] hover:bg-gray-50"
              >
                {cameraActive ? <CameraOff className="h-4 w-4" /> : <Camera className="h-4 w-4" />}
                {cameraActive ? 'Stop Camera' : 'Start Camera'}
              </button>

              <button
                type="button"
                disabled={!cameraActive || !consentGranted}
                onClick={handleCaptureFrame}
                className="inline-flex items-center gap-2 rounded-xl bg-[#1D4ED8] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-40"
              >
                Capture Validated Sample
              </button>

              <label
                className={`inline-flex items-center gap-2 rounded-xl border border-gray-300 px-4 py-2.5 text-sm font-semibold ${
                  consentGranted
                    ? 'cursor-pointer bg-white text-[#111827] hover:bg-gray-50'
                    : 'cursor-not-allowed bg-gray-100 text-gray-400'
                }`}
              >
                <Upload className="h-4 w-4" />
                Upload Sample
                <input
                  type="file"
                  disabled={!consentGranted}
                  accept="image/png,image/jpeg,image/webp,image/bmp"
                  className="sr-only"
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) void handleUploadSample(f)
                    e.currentTarget.value = ''
                  }}
                />
              </label>
            </div>
          </section>

          {/* Dataset Summary & Training Panel */}
          <section className="lg:col-span-6 space-y-6">
            <div className="rounded-3xl border border-gray-200 bg-white p-6">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-lg font-bold text-[#111827]">
                  2. Dataset Organization & Training
                </h2>
                <button
                  type="button"
                  disabled={isTraining || !currentDataset || currentDataset.total_samples < 6}
                  onClick={handleTrain}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#0D9488] px-4 py-2 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-40"
                >
                  <Play className="h-3.5 w-3.5" />
                  {isTraining ? 'Training...' : 'Train & Evaluate'}
                </button>
              </div>

              {currentDataset && currentDataset.total_samples > 0 ? (
                <div className="mt-4 space-y-3">
                  <div className="flex gap-4 font-mono text-xs text-[#4B5563]">
                    <span>Total Samples: {currentDataset.total_samples}</span>
                    <span>Subjects: {currentDataset.subject_count}</span>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {Object.entries(currentDataset.class_counts).map(([cls, count]) => (
                      <span
                        key={cls}
                        className="rounded-lg border border-gray-200 bg-[#FAF9F6] px-2.5 py-1 font-mono text-xs"
                      >
                        {cls}: <strong>{count}</strong>
                      </span>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="mt-3 text-xs text-[#6B7280]">
                  No samples recorded yet for <code className="font-mono">{datasetId}</code>. Collect
                  at least 2 classes (6+ total samples) to run leakage-resistant training.
                </p>
              )}

              {trainingReport && (
                <div className="mt-4 rounded-2xl border border-gray-200 bg-[#FAF9F6] p-4 text-xs font-mono space-y-1">
                  <div>Test Accuracy: {String(trainingReport.accuracy ?? 'n/a')}</div>
                  <div>Macro F1: {String(trainingReport.macro_f1 ?? 'n/a')}</div>
                  <div>OOD False Acceptance: {String(trainingReport.ood_false_acceptance_rate ?? 'n/a')}</div>
                  <div>Median Latency: {String(trainingReport.median_latency_ms ?? 'n/a')} ms</div>
                </div>
              )}
            </div>

            {/* Model Registry */}
            <div className="rounded-3xl border border-gray-200 bg-white p-6">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-[#1D4ED8]" />
                  <h2 className="font-display text-lg font-bold text-[#111827]">
                    3. Versioned Model Registry
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    try {
                      await rollbackModelFamily('landmark_ml')
                      setFeedback({ kind: 'ok', text: 'Rolled back landmark_ml to previous validated version.' })
                      await refreshAll()
                    } catch (err) {
                      setFeedback({ kind: 'err', text: err instanceof ApiError ? err.message : 'Rollback unavailable.' })
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-gray-200 px-2.5 py-1.5 text-xs font-semibold text-[#4B5563] hover:bg-gray-50"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Rollback ML
                </button>
              </div>

              <div className="mt-4 space-y-2.5">
                {registry?.models.map((m) => (
                  <div
                    key={m.version}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-gray-200 bg-[#FAF9F6] p-3.5 text-xs"
                  >
                    <div>
                      <div className="font-mono font-bold text-[#111827]">{m.version}</div>
                      <div className="mt-0.5 text-[11px] text-[#6B7280]">
                        {m.model_family} · SHA-256: <code className="font-mono">{m.sha256.slice(0, 12)}...</code> ·{' '}
                        <span className={m.validated ? 'text-emerald-700' : 'text-red-600'}>
                          {m.validated ? 'Validated' : 'Failed Gate'}
                        </span>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                          m.status === 'active'
                            ? 'bg-emerald-100 text-emerald-800'
                            : 'bg-gray-200 text-gray-700'
                        }`}
                      >
                        {m.status}
                      </span>
                      {m.status !== 'active' && m.validated && (
                        <button
                          type="button"
                          onClick={async () => {
                            await promoteModelVersion(m.version)
                            setFeedback({ kind: 'ok', text: `Promoted ${m.version} to active.` })
                            await refreshAll()
                          }}
                          className="rounded-lg bg-[#1D4ED8] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#1E40AF]"
                        >
                          Promote
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>
        </div>
      </main>

      <Footer />
    </div>
  )
}
