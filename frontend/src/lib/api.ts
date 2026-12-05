import type {
  DatasetSummary,
  GestureDefinition,
  HealthResponse,
  ModelRegistryResponse,
  PredictionResponse,
  RecognitionMode,
} from '../types/api'

export class ApiError extends Error {
  code: string
  status: number

  constructor(code: string, message: string, status: number) {
    super(message)
    this.code = code
    this.status = status
  }
}

async function parseJsonOrThrow<T>(res: Response): Promise<T> {
  const text = await res.text()
  let payload: unknown = null
  try {
    payload = text ? JSON.parse(text) : {}
  } catch {
    throw new ApiError('invalid_response', 'Server returned non-JSON response.', res.status)
  }

  if (!res.ok) {
    const errObj = (payload as { error?: { code?: string; message?: string } })?.error
    throw new ApiError(
      errObj?.code ?? 'request_failed',
      errObj?.message ?? `Request failed with HTTP ${res.status}`,
      res.status,
    )
  }
  return payload as T
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/v1/health')
  return parseJsonOrThrow<HealthResponse>(res)
}

export async function fetchGestures(mode?: 'landmark_core' | 'asl_cnn'): Promise<GestureDefinition[]> {
  const qs = mode ? `?mode=${encodeURIComponent(mode)}` : ''
  const res = await fetch(`/api/v1/gestures${qs}`)
  const data = await parseJsonOrThrow<{ gestures: GestureDefinition[] }>(res)
  return data.gestures
}

export async function predictFrame(
  imageBase64: string,
  mode: RecognitionMode,
): Promise<PredictionResponse> {
  const res = await fetch('/api/v1/predict/frame', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_base64: imageBase64, mode }),
  })
  return parseJsonOrThrow<PredictionResponse>(res)
}

export async function predictImageFile(
  file: File,
  mode: RecognitionMode,
): Promise<PredictionResponse> {
  const form = new FormData()
  form.append('image', file)
  form.append('mode', mode)
  const res = await fetch('/api/v1/predict/image', {
    method: 'POST',
    body: form,
  })
  return parseJsonOrThrow<PredictionResponse>(res)
}

export async function fetchDatasets(): Promise<DatasetSummary[]> {
  const res = await fetch('/api/v1/dataset')
  const data = await parseJsonOrThrow<{ datasets: DatasetSummary[] }>(res)
  return data.datasets
}

export async function saveDatasetSample(payload: {
  dataset_id: string
  label: string
  subject_id: string
  session_id: string
  consent_granted: boolean
  image_base64: string
}): Promise<{ saved: { sample_id: string; label: string; handedness: string } }> {
  const res = await fetch('/api/v1/dataset/samples', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return parseJsonOrThrow(res)
}

export async function trainDatasetModel(
  datasetId: string,
  options: { min_test_f1?: number; auto_promote?: boolean } = {},
): Promise<{
  validated: boolean
  auto_promoted: boolean
  metrics: Record<string, unknown>
}> {
  const res = await fetch(`/api/v1/dataset/${encodeURIComponent(datasetId)}/train`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(options),
  })
  return parseJsonOrThrow(res)
}

export async function fetchModels(): Promise<ModelRegistryResponse> {
  const res = await fetch('/api/v1/models')
  return parseJsonOrThrow<ModelRegistryResponse>(res)
}

export async function promoteModelVersion(version: string): Promise<void> {
  const res = await fetch(`/api/v1/models/${encodeURIComponent(version)}/promote`, {
    method: 'POST',
  })
  await parseJsonOrThrow(res)
}

export async function rollbackModelFamily(model_family = 'landmark_ml'): Promise<void> {
  const res = await fetch('/api/v1/models/rollback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_family }),
  })
  await parseJsonOrThrow(res)
}
