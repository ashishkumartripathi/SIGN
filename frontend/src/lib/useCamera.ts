import { useCallback, useEffect, useRef, useState } from 'react'

export type CameraState = 'idle' | 'requesting' | 'active' | 'denied' | 'unavailable' | 'insecure' | 'error'

export interface CameraController {
  state: CameraState
  message: string | null
  videoRef: React.RefObject<HTMLVideoElement>
  start: () => Promise<void>
  stop: () => void
}

function describeError(error: unknown): { state: CameraState; message: string | null } {
  const name = (error as DOMException)?.name ?? ''
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return {
        state: 'denied',
        message:
          'Camera permission was blocked. Allow camera access for this site in your browser settings, then try again.',
      }
    case 'NotFoundError':
    case 'OverconstrainedError':
      return {
        state: 'unavailable',
        message: 'No camera was found on this device. You can still upload an image instead.',
      }
    case 'NotReadableError':
      return {
        state: 'unavailable',
        message: 'The camera is already in use by another application. Close it and try again.',
      }
    case 'AbortError':
      return { state: 'idle', message: null }
    default:
      return {
        state: 'error',
        message:
          'The camera could not be started. Check that no other app is using it, then reload the page.',
      }
  }
}

export function useCamera(): CameraController {
  const [state, setState] = useState<CameraState>('idle')
  const [message, setMessage] = useState<string | null>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)

  const stop = useCallback(() => {
    const stream = streamRef.current
    streamRef.current = null
    stream?.getTracks().forEach((track) => track.stop())
    const video = videoRef.current
    if (video) {
      video.srcObject = null
    }
    setState('idle')
    setMessage(null)
  }, [])

  const start = useCallback(async () => {
    if (!window.isSecureContext) {
      // getUserMedia is only exposed in a secure context. Saying so is far more
      // useful than a generic "camera unavailable".
      setState('insecure')
      setMessage(
        'Camera access requires HTTPS or localhost. Open the app on http://localhost:8000, or serve it over HTTPS.',
      )
      return
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setState('unavailable')
      setMessage('This browser does not expose camera access. Try a recent Chrome, Edge, Firefox or Safari.')
      return
    }

    setState('requesting')
    setMessage(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30, max: 30 },
        },
        audio: false,
      })
      streamRef.current = stream
      const video = videoRef.current
      if (video) {
        video.srcObject = stream
        await Promise.resolve(video.play()).catch(() => undefined)
      }
      setState('active')
    } catch (error) {
      const described = describeError(error)
      setState(described.state)
      setMessage(described.message)
    }
  }, [])

  // Tear the stream down on unmount, otherwise the camera light stays on after
  // navigating back to the landing page.
  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop())
  }, [])

  return { state, message, videoRef, start, stop }
}
