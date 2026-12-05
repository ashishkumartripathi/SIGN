import type {
  HealthResponse,
  ModelInfoResponse,
  Prediction,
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
}

async function request<T>(path: string, init: RequestInit, options: RequestOptions = {}): Promise<T> {
  const { signal, timeoutMs = 15000 } = options
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(new DOMException('timeout', 'TimeoutError')), timeoutMs)
  const onAbort = () => controller.abort(signal?.reason)
  signal?.addEventListener('abort', onAbort, { once: true })

  let response: Response
  try {
    response = await fetch(`${API}${path}`, { ...init, signal: controller.signal })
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
    return request<VocabularyResponse>('/gestures', { method: 'GET' }, options)
  },

  modelInfo(options?: RequestOptions): Promise<ModelInfoResponse> {
    return request<ModelInfoResponse>('/model/info', { method: 'GET' }, options)
  },

  /** Camera frame: base64 JPEG produced by the capture canvas. */
  predictFrame(image: string, options?: RequestOptions): Promise<Prediction> {
    return request<Prediction>(
      '/predict/frame',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image }),
      },
      { ...options, timeoutMs: 12000 },
    )
  },

  /** Uploaded still image: multipart, same pipeline server-side. */
  predictImage(file: File, options?: RequestOptions): Promise<Prediction> {
    const form = new FormData()
    form.append('file', file, file.name)
    return request<Prediction>('/predict/image', { method: 'POST', body: form }, { ...options, timeoutMs: 20000 })
  },
}
