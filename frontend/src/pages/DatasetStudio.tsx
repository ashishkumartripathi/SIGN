import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import Logo from '../components/Logo'
import { ApiError, api } from '../lib/api'
import type { DatasetSummary, GestureEntry, ModelRegistryManifest } from '../lib/types'

export default function DatasetStudio() {
  const [consentGranted, setConsentGranted] = useState(false)
  const [operatorToken, setOperatorToken] = useState('')
  const [datasetId, setDatasetId] = useState('local_custom')
  const [label, setLabel] = useState('open_palm')
  const [subjectId, setSubjectId] = useState('user_1')
  const [sessionId, setSessionId] = useState('session_1')

  const [gestures, setGestures] = useState<GestureEntry[]>([])
  const [datasets, setDatasets] = useState<DatasetSummary[]>([])
  const [manifest, setManifest] = useState<ModelRegistryManifest | null>(null)
  const [captureEnabled, setCaptureEnabled] = useState(true)
  const [cameraActive, setCameraActive] = useState(false)
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null)
  const [trainingReport, setTrainingReport] = useState<Record<string, unknown> | null>(null)
  const [isTraining, setIsTraining] = useState(false)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)

  const refreshAll = useCallback(async () => {
    try {
      const [reg, vocab] = await Promise.all([
        api.models(),
        api.vocabulary({ engine: 'landmark_core' }),
      ])
      setManifest(reg)
      setGestures(vocab.gestures)
    } catch {
      setFeedback({ kind: 'err', text: 'Failed to load model registry and vocabulary.' })
    }

    try {
      const ds = await api.listDatasets({ operatorToken: operatorToken || undefined })
      setDatasets(ds.datasets)
      setCaptureEnabled(true)
    } catch (err) {
      if (err instanceof ApiError && err.code === 'dataset_capture_disabled') {
        setCaptureEnabled(false)
      } else if (err instanceof ApiError && err.code === 'operator_auth_required') {
        setFeedback({ kind: 'err', text: err.message })
      }
    }
  }, [operatorToken])

  useEffect(() => {
    void refreshAll()
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop())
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
      const res = await api.saveDatasetSample(
        {
          dataset_id: datasetId,
          label,
          subject_id: subjectId,
          session_id: sessionId,
          consent_granted: consentGranted,
          image_base64: b64,
        },
        { operatorToken: operatorToken || undefined },
      )
      setFeedback({
        kind: 'ok',
        text: `Saved ${res.saved.sample_id} (${res.saved.handedness} hand) to '${datasetId}'.`,
      })
      await refreshAll()
    } catch (err) {
      setFeedback({
        kind: 'err',
        text: err instanceof ApiError ? err.message : 'Sample capture failed.',
      })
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

  const handleUploadSample = (file: File) => {
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        void submitBase64Sample(reader.result)
      }
    }
    reader.readAsDataURL(file)
  }

  const handleTrain = async () => {
    setIsTraining(true)
    setFeedback(null)
    try {
      const res = await api.trainDataset(
        datasetId,
        { min_test_f1: 0.7, auto_promote: false },
        { operatorToken: operatorToken || undefined },
      )
      setTrainingReport(res.metrics)
      setFeedback({
        kind: res.validated ? 'ok' : 'err',
        text: res.validated
          ? 'Training complete. Validation gate passed — review metrics before promoting.'
          : 'Training complete, but model failed the F1 gate and cannot be promoted.',
      })
      await refreshAll()
    } catch (err) {
      setFeedback({
        kind: 'err',
        text: err instanceof ApiError ? err.message : 'Training failed.',
      })
    } finally {
      setIsTraining(false)
    }
  }

  const currentDataset = datasets.find((d) => d.dataset_id === datasetId)

  return (
    <div className="min-h-screen bg-paper text-ink">
      <header className="sticky top-0 z-40 border-b border-line bg-paper/85 backdrop-blur-md">
        <div className="container-page flex h-14 items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Link to="/" aria-label="Signary home">
              <Logo size={26} />
            </Link>
            <span className="hidden h-4 w-px bg-line sm:block" aria-hidden="true" />
            <span className="hidden font-mono text-[10px] uppercase tracking-[0.14em] text-ink-muted sm:block">
              Dataset & Model Registry
            </span>
          </div>
          <div className="flex items-center gap-2">
            <Link to="/app" className="btn-quiet !px-2.5 !py-1.5 !text-[11.5px]">
              Recogniser
            </Link>
            <Link to="/" className="btn-quiet !px-2.5 !py-1.5 !text-[11.5px]">
              Home
            </Link>
          </div>
        </div>
      </header>

      <main id="main" className="container-page space-y-6 py-8">
        <section className="rounded-xl2 border border-line bg-paper-card p-6 shadow-card">
          <span className="eyebrow">Operator-Gated Local Curation</span>
          <h1 className="mt-2 font-display text-3xl text-ink">Dataset Collection & Registry</h1>
          <p className="mt-2 max-w-[68ch] text-sm text-ink-muted">
            Dataset capture and training endpoints are disabled by default (
            <code>SIGNARY_ENABLE_DATA_CAPTURE=false</code>) and restricted to loopback or an
            authenticated operator token. Live recognition never persists camera frames.
          </p>

          {!captureEnabled && (
            <div className="mt-4 rounded-xl border border-warn/30 bg-warn-soft px-4 py-3 text-xs text-warn">
              <strong>Dataset capture disabled on server:</strong> Restart the backend with{' '}
              <code>SIGNARY_ENABLE_DATA_CAPTURE=true</code> (and optionally{' '}
              <code>SIGNARY_OPERATOR_TOKEN</code> for non-local operators) to collect samples or train.
              Read-only model registry inspection remains available below.
            </div>
          )}

          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            <label className="flex items-start gap-2.5 rounded-xl border border-line bg-paper p-3.5 text-xs text-ink-soft cursor-pointer">
              <input
                type="checkbox"
                checked={consentGranted}
                onChange={(e) => setConsentGranted(e.target.checked)}
                className="mt-0.5 rounded border-line-strong text-forest-600"
              />
              <span>
                <strong>Explicit local consent:</strong> I consent to storing captured hand samples
                locally under <code>backend/data/raw/</code> for dataset curation and evaluation.
              </span>
            </label>

            <div className="rounded-xl border border-line bg-paper p-3.5">
              <label className="block font-mono text-[10px] uppercase tracking-[0.12em] text-ink-muted">
                Operator Bearer Token (optional on localhost)
              </label>
              <input
                type="password"
                value={operatorToken}
                onChange={(e) => setOperatorToken(e.target.value)}
                placeholder="SIGNARY_OPERATOR_TOKEN"
                className="mt-1.5 w-full rounded-lg border border-line bg-paper-card px-3 py-1.5 font-mono text-xs"
              />
            </div>
          </div>
        </section>

        {feedback && (
          <div
            role="status"
            className={`rounded-xl border px-4 py-3 text-xs ${
              feedback.kind === 'ok'
                ? 'border-forest-200 bg-forest-50 text-forest-800'
                : 'border-danger/30 bg-danger-soft text-danger'
            }`}
          >
            {feedback.text}
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-2">
          <section className="space-y-4 rounded-xl2 border border-line bg-paper-card p-6 shadow-card">
            <h2 className="font-display text-xl text-ink">1. Controlled Sample Capture</h2>
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="label-mono">Dataset ID</label>
                <input
                  value={datasetId}
                  onChange={(e) => setDatasetId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-line bg-paper px-3 py-2 font-mono text-xs"
                />
              </div>
              <div>
                <label className="label-mono">Gesture Label</label>
                <select
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-line bg-paper px-3 py-2 text-xs"
                >
                  {gestures.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.label} ({g.id})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="label-mono">Subject ID</label>
                <input
                  value={subjectId}
                  onChange={(e) => setSubjectId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-line bg-paper px-3 py-2 font-mono text-xs"
                />
              </div>
              <div>
                <label className="label-mono">Session ID</label>
                <input
                  value={sessionId}
                  onChange={(e) => setSessionId(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-line bg-paper px-3 py-2 font-mono text-xs"
                />
              </div>
            </div>

            <div className="aspect-[4/3] w-full overflow-hidden rounded-xl border border-line bg-ink">
              <video
                ref={videoRef}
                muted
                playsInline
                className={`h-full w-full object-cover ${cameraActive ? 'block' : 'hidden'}`}
              />
              {!cameraActive && (
                <div className="flex h-full items-center justify-center text-xs text-paper-deep">
                  Camera off — start camera or upload a sample image below
                </div>
              )}
            </div>

            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={toggleCamera} className="btn-quiet">
                {cameraActive ? 'Stop camera' : 'Start camera'}
              </button>
              <button
                type="button"
                disabled={!cameraActive || !consentGranted || !captureEnabled}
                onClick={handleCaptureFrame}
                className="btn-primary disabled:opacity-40"
              >
                Capture sample
              </button>
              <label
                className={`btn-quiet ${
                  consentGranted && captureEnabled ? 'cursor-pointer' : 'cursor-not-allowed opacity-40'
                }`}
              >
                Upload sample
                <input
                  type="file"
                  disabled={!consentGranted || !captureEnabled}
                  accept="image/png,image/jpeg,image/webp,image/bmp"
                  className="sr-only"
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) handleUploadSample(f)
                    e.currentTarget.value = ''
                  }}
                />
              </label>
            </div>
          </section>

          <section className="space-y-6">
            <div className="rounded-xl2 border border-line bg-paper-card p-6 shadow-card">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-xl text-ink">2. Group-Split Training</h2>
                <button
                  type="button"
                  disabled={
                    isTraining ||
                    !captureEnabled ||
                    !currentDataset ||
                    currentDataset.total_samples < 6
                  }
                  onClick={handleTrain}
                  className="btn-primary !px-4 !py-2 !text-xs disabled:opacity-40"
                >
                  {isTraining ? 'Training…' : 'Train & evaluate'}
                </button>
              </div>
              {currentDataset && currentDataset.total_samples > 0 ? (
                <div className="mt-3 space-y-2 text-xs">
                  <div className="font-mono text-ink-muted">
                    Samples: {currentDataset.total_samples} · Subjects: {currentDataset.subject_count}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {Object.entries(currentDataset.class_counts).map(([cls, count]) => (
                      <span key={cls} className="rounded border border-line bg-paper px-2 py-0.5 font-mono">
                        {cls}: {count}
                      </span>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="mt-3 text-xs text-ink-muted">
                  No local samples recorded for <code>{datasetId}</code>.
                </p>
              )}
              {trainingReport && (
                <div className="mt-3 rounded-xl border border-line bg-paper p-3 font-mono text-[11px]">
                  <div>Accuracy: {String(trainingReport.accuracy ?? 'n/a')}</div>
                  <div>Macro F1: {String(trainingReport.macro_f1 ?? 'n/a')}</div>
                  <div>OOD FAR: {String(trainingReport.ood_false_acceptance_rate ?? 'n/a')}</div>
                </div>
              )}
            </div>

            <div className="rounded-xl2 border border-line bg-paper-card p-6 shadow-card">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-display text-xl text-ink">3. Model Registry</h2>
                <button
                  type="button"
                  disabled={!captureEnabled}
                  onClick={async () => {
                    try {
                      await api.rollbackModel('landmark_ml', {
                        operatorToken: operatorToken || undefined,
                      })
                      setFeedback({ kind: 'ok', text: 'Rolled back landmark_ml.' })
                      await refreshAll()
                    } catch (err) {
                      setFeedback({
                        kind: 'err',
                        text: err instanceof ApiError ? err.message : 'Rollback unavailable.',
                      })
                    }
                  }}
                  className="btn-quiet !text-xs disabled:opacity-40"
                >
                  Rollback ML
                </button>
              </div>

              <div className="mt-4 space-y-2.5">
                {manifest?.models.map((m) => (
                  <div
                    key={m.id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-line bg-paper p-3 text-xs"
                  >
                    <div>
                      <div className="font-mono font-semibold text-ink">{m.id}</div>
                      <div className="mt-0.5 text-[11px] text-ink-muted">
                        {m.engineType} ·{' '}
                        <span className={m.usable ? 'text-forest-600' : 'text-danger'}>
                          {m.usable ? 'Usable' : 'Unusable / Blocked'}
                        </span>{' '}
                        · {m.status}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      {m.status !== 'active' && m.usable && m.validated && captureEnabled && (
                        <button
                          type="button"
                          onClick={async () => {
                            await api.promoteModel(m.id, {
                              operatorToken: operatorToken || undefined,
                            })
                            await refreshAll()
                          }}
                          className="btn-primary !px-3 !py-1 !text-[11px]"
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
    </div>
  )
}
