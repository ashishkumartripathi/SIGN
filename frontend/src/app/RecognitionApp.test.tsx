import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import RecognitionApp from './RecognitionApp'
import { ApiError, api } from '../lib/api'
import type { Prediction } from '../lib/types'

const makePrediction = (overrides: Partial<Prediction> = {}): Prediction => ({
  status: 'no_hand',
  gesture: null,
  confidence: 0,
  margin: 0,
  rejection: { reason: 'no_hand_detected', confidenceAccepted: false },
  alternatives: [],
  hand: { detected: false, count: 0, handedness: null, score: 0, bbox: null, tooSmall: false },
  frame: { width: 640, height: 480 },
  timing: { detect: 12, classify: 0.2, total: 12.2 },
  source: 'image',
  model: {
    id: 'signary-landmark-core-v1',
    version: '1.0.0',
    engine: 'landmark_core',
    engineType: 'deterministic_geometric_rules',
    usable: true,
    trained: false,
    calibrated: false,
  },
  ...overrides,
})

describe('RecognitionApp UX states and failure handling', () => {
  beforeEach(() => {
    Object.defineProperty(window, 'isSecureContext', { value: true, configurable: true })
    Object.defineProperty(URL, 'createObjectURL', { value: vi.fn(() => 'blob:mock-preview'), configurable: true })
    Object.defineProperty(URL, 'revokeObjectURL', { value: vi.fn(), configurable: true })

    vi.spyOn(api, 'health').mockResolvedValue({
      status: 'ok',
      version: '1.0.0',
      uptimeSeconds: 10,
      checks: { registry: 'ok', classifier: 'ok', detector: 'ok' },
      model: { id: 'signary-landmark-core-v1', version: '1.0.0', loaded: true },
      engines: 2,
    })
    vi.spyOn(api, 'modelInfo').mockResolvedValue({
      defaultEngine: 'landmark_core',
      engines: { landmark_ml: { available: false } },
      model: {
        id: 'signary-landmark-core-v1',
        version: '1.0.0',
        displayName: 'Signary Landmark Core v1',
        architecture: '21-landmark rules',
        inputSize: 21,
        status: 'active',
        usable: true,
        trained: false,
        calibrated: false,
        createdAt: '2026-12-05T00:00:00Z',
        classCount: 12,
        rawClasses: ['open_palm'],
        sha256: {},
        provenance: {},
        metrics: {},
        decisionPolicy: { confidenceThreshold: 0.62, marginThreshold: 0.14 },
        notes: 'Deterministic baseline',
      },
      decisionPolicy: { confidenceThreshold: 0.62, marginThreshold: 0.14, handDetectionConfidence: 0.55, cropPadding: 0.28, minHandFraction: 0.04 },
      runtime: { engines: 2, registry: 'ok', classifier: 'ok', detector: 'ok', startupError: null },
    })
    vi.spyOn(api, 'vocabulary').mockResolvedValue({
      schemaVersion: 2,
      engine: 'landmark_core',
      scope: { summary: '12 gestures', isFullLanguageTranslation: false, supportsMotion: false, supportsGrammar: false, supportsFacialExpression: false, notes: '' },
      counts: { words: 11, controls: 1, total: 12 },
      gestures: [
        {
          id: 'open_palm',
          label: 'open_palm',
          display: 'HELLO',
          kind: 'word',
          meaning: 'Open palm',
          handConfiguration: 'Five fingers extended',
          limitations: 'Static pose only',
          modelSupport: { supported: true, rawClasses: ['open_palm'], trainSamples: null, trainSamplesKnown: false },
          tags: ['word'],
        },
      ],
    })
  })

  it('shows actionable message when camera permission is denied', async () => {
    const err = new DOMException('Permission denied', 'NotAllowedError')
    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockRejectedValue(err) },
      configurable: true,
    })

    render(
      <MemoryRouter>
        <RecognitionApp />
      </MemoryRouter>,
    )

    await waitFor(() => {
      expect(screen.getByText(/Camera permission was blocked/i)).toBeInTheDocument()
    })
    expect(screen.getByRole('button', { name: /Enable camera/i })).toBeInTheDocument()
  })

  it('shows unavailable message when no camera device is present', async () => {
    const err = new DOMException('Requested device not found', 'NotFoundError')
    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockRejectedValue(err) },
      configurable: true,
    })

    render(
      <MemoryRouter>
        <RecognitionApp />
      </MemoryRouter>,
    )

    await waitFor(() => {
      expect(screen.getByText(/No camera was found on this device/i)).toBeInTheDocument()
    })
  })

  it('supports pause, resume, and stop controls while keeping camera preview intact', async () => {
    const user = userEvent.setup()
    const trackStop = vi.fn()
    Object.defineProperty(navigator, 'mediaDevices', {
      value: {
        getUserMedia: vi.fn().mockResolvedValue({
          getTracks: () => [{ stop: trackStop }],
        }),
      },
      configurable: true,
    })

    render(
      <MemoryRouter>
        <RecognitionApp />
      </MemoryRouter>,
    )

    const pauseBtn = await screen.findByRole('button', { name: 'Pause' })
    await user.click(pauseBtn)
    expect(screen.getByRole('button', { name: 'Resume' })).toBeInTheDocument()
    expect(screen.getAllByText(/Recognition paused/i).length).toBeGreaterThan(0)

    await user.click(screen.getByRole('button', { name: 'Resume' }))
    expect(screen.getByRole('button', { name: 'Pause' })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Stop camera' }))
    expect(trackStop).toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Start camera' })).toBeInTheDocument()
  })

  it('handles image upload recognition states and API errors transparently', async () => {
    const user = userEvent.setup({ applyAccept: false })
    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockRejectedValue(new DOMException('No camera', 'NotFoundError')) },
      configurable: true,
    })

    const predictSpy = vi.spyOn(api, 'predictImage')
      .mockResolvedValueOnce(makePrediction({ status: 'no_hand', rejection: { reason: 'no_hand_detected', confidenceAccepted: false } }))
      .mockResolvedValueOnce(
        makePrediction({
          status: 'uncertain',
          confidence: 0.45,
          margin: 0.05,
          hand: { detected: true, count: 2, handedness: 'Right', score: 0.9, bbox: null, tooSmall: false },
          rejection: { reason: 'unsupported_or_low_confidence', confidenceAccepted: false },
        }),
      )
      .mockRejectedValueOnce(new ApiError(400, 'image_decode_failed', 'Corrupt image payload', 'req-12345678'))

    const { container } = render(
      <MemoryRouter>
        <RecognitionApp />
      </MemoryRouter>,
    )

    await user.click(screen.getByRole('tab', { name: 'upload' }))
    const input = container.querySelector('input[type="file"]') as HTMLInputElement
    expect(input).toBeTruthy()

    const file1 = new File(['abc'], 'blank.png', { type: 'image/png' })
    await user.upload(input, file1)
    await waitFor(() => expect(predictSpy).toHaveBeenCalledTimes(1))
    expect(screen.getAllByText(/No hand detected/i).length).toBeGreaterThan(0)

    const file2 = new File(['abc'], 'blurry.png', { type: 'image/png' })
    await user.upload(input, file2)
    await waitFor(() => expect(predictSpy).toHaveBeenCalledTimes(2))
    expect(screen.getAllByText(/below the acceptance certainty threshold/i).length).toBeGreaterThan(0)
    expect(screen.getByText(/2 hands · primary only/i)).toBeInTheDocument()

    const file3 = new File(['bad'], 'corrupt.png', { type: 'image/png' })
    await user.upload(input, file3)
    await waitFor(() => expect(predictSpy).toHaveBeenCalledTimes(3))
    expect(screen.getByText(/Corrupt image payload \(request req-1234/i)).toBeInTheDocument()

    // Non-image rejection client-side
    const txtFile = new File(['hello'], 'notes.txt', { type: 'text/plain' })
    await user.upload(input, txtFile)
    expect(screen.getByText(/That file is not an image/i)).toBeInTheDocument()
  })

  it('allows manual text editing, undo, and clear inside the transcript', async () => {
    const user = userEvent.setup()
    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockRejectedValue(new DOMException('No camera', 'NotFoundError')) },
      configurable: true,
    })

    render(
      <MemoryRouter>
        <RecognitionApp />
      </MemoryRouter>,
    )

    const textbox = await screen.findByLabelText(/Recognised text/i)
    await user.type(textbox, 'HELLO')
    expect(textbox).toHaveValue('HELLO')

    await user.click(screen.getByRole('button', { name: 'Undo' }))
    expect(textbox).toHaveValue('HELL')

    await user.click(screen.getByRole('button', { name: 'Clear' }))
    expect(textbox).toHaveValue('')
  })
})
