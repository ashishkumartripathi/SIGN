import type {
  DatasetSummary,
  HealthResponse,
  ModelInfoResponse,
  ModelRegistryManifest,
  Prediction,
  RecognitionEngineName,
  VocabularyResponse,
} from './types'

/**
 * Same-origin by default: the FastAPI process serves both the built SPA and the
 * API, and Vite proxies `/api` in development. Set VITE_API_BASE only when the
 * API is deployed separately.
 */
const BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? ''
const API = `${BASE}/api/v1`

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly requestId?: string

  constructor(status: number, code: string, message: string, requestId?: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.requestId = requestId
  }

  /** True when retrying the same request could plausibly succeed. */
  get retryable(): boolean {
    return this.status === 429 || this.status === 503 || this.status === 0
  }
}

interface RequestOptions {
  signal?: AbortSignal
  timeoutMs?: number
  operatorToken?: string
  engine?: RecognitionEngineName
}

async function request<T>(path: string, init: RequestInit, options: RequestOptions = {}): Promise<T> {
  const { signal, timeoutMs = 15000, operatorToken } = options
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(new DOMException('timeout', 'TimeoutError')), timeoutMs)
  const onAbort = () => controller.abort(signal?.reason)
  signal?.addEventListener('abort', onAbort, { once: true })

  const headers = new Headers(init.headers)
  if (operatorToken) {
    headers.set('Authorization', `Bearer ${operatorToken}`)
  }

  let response: Response
  try {
    response = await fetch(`${API}${path}`, { ...init, headers, signal: controller.signal })
  } catch (error) {
    if (controller.signal.aborted && signal?.aborted) throw error
    if (controller.signal.aborted) {
      throw new ApiError(0, 'timeout', 'The recognition service did not respond in time.')
    }
    throw new ApiError(0, 'network_error', 'Cannot reach the recognition service.')
  } finally {
    window.clearTimeout(timer)
    signal?.removeEventListener('abort', onAbort)
  }

  if (!response.ok) {
    let code = 'http_error'
    let message = `Request failed with status ${response.status}.`
    let requestId: string | undefined
    try {
      const body = (await response.json()) as {
        error?: { code?: string; message?: string; requestId?: string }
      }
      if (body?.error) {
        code = body.error.code ?? code
        message = body.error.message ?? message
        requestId = body.error.requestId
      }
    } catch {
      /* non-JSON error body: keep the generic message */
    }
    throw new ApiError(response.status, code, message, requestId)
  }

  return (await response.json()) as T
}

export const api = {
  health(options?: RequestOptions): Promise<HealthResponse> {
    return request<HealthResponse>('/health', { method: 'GET' }, { ...options, timeoutMs: 4000 })
  },

  vocabulary(options?: RequestOptions): Promise<VocabularyResponse> {
    const qs = options?.engine ? `?engine=${encodeURIComponent(options.engine)}` : ''
    return request<VocabularyResponse>(`/gestures${qs}`, { method: 'GET' }, options)
  },

  modelInfo(options?: RequestOptions): Promise<ModelInfoResponse> {
    return request<ModelInfoResponse>('/model/info', { method: 'GET' }, options)
  },

  models(options?: RequestOptions): Promise<ModelRegistryManifest> {
    return request<ModelRegistryManifest>('/models', { method: 'GET' }, options)
  },

  /** Camera frame: base64 JPEG produced by the capture canvas. */
  predictFrame(image: string, options?: RequestOptions): Promise<Prediction> {
    return request<Prediction>(
      '/predict/frame',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image, ...(options?.engine ? { engine: options.engine } : {}) }),
      },
      { ...options, timeoutMs: 12000 },
    )
  },

  /** Uploaded still image: multipart, same pipeline server-side. */
  predictImage(file: File, options?: RequestOptions): Promise<Prediction> {
    const form = new FormData()
    form.append('file', file, file.name)
    if (options?.engine) {
      form.append('engine', options.engine)
    }
    return request<Prediction>('/predict/image', { method: 'POST', body: form }, { ...options, timeoutMs: 20000 })
  },

  listDatasets(options?: RequestOptions): Promise<{ datasets: DatasetSummary[] }> {
    return request<{ datasets: DatasetSummary[] }>('/dataset', { method: 'GET' }, options)
  },

  saveDatasetSample(
    payload: {
      dataset_id: string
      label: string
      subject_id: string
      session_id: string
      consent_granted: boolean
      image_base64: string
    },
    options?: RequestOptions,
  ): Promise<{ saved: { sample_id: string; label: string; handedness: string } }> {
    return request(
      '/dataset/samples',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      options,
    )
  },

  trainDataset(
    datasetId: string,
    payload: { min_test_f1?: number; auto_promote?: boolean } = {},
    options?: RequestOptions,
  ): Promise<{ validated: boolean; auto_promoted: boolean; metrics: Record<string, unknown> }> {
    return request(
      `/dataset/${encodeURIComponent(datasetId)}/train`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      { ...options, timeoutMs: 60000 },
    )
  },

  promoteModel(modelId: string, options?: RequestOptions): Promise<void> {
    return request(`/models/${encodeURIComponent(modelId)}/promote`, { method: 'POST' }, options)
  },

  rollbackModel(modelFamily = 'landmark_ml', options?: RequestOptions): Promise<void> {
    return request(
      '/models/rollback',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_family: modelFamily }),
      },
      options,
    )
  },
}
