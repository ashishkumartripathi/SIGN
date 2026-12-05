import type { RecognitionStatus } from './types'

export interface StatusMeta {
  label: string
  /** One sentence the UI can show verbatim; explains what the state means. */
  description: string
  tone: 'ok' | 'hold' | 'warn' | 'idle'
}

/**
 * Single definition of how each recognition state is presented.
 *
 * These five states are the product's honesty contract: a camera that sees no
 * hand must not look like a camera that saw a letter, and "uncertain" must not be
 * disguised as "recognised with 51% confidence".
 */
export const STATUS_META: Record<RecognitionStatus, StatusMeta> = {
  recognized: {
    label: 'Recognised',
    description: 'A gesture was identified above the confidence and margin thresholds.',
    tone: 'ok',
  },
  uncertain: {
    label: 'Uncertain',
    description: 'A plausible gesture exists, but the decision is not safe enough to insert.',
    tone: 'hold',
  },
  unknown: {
    label: 'Not in vocabulary',
    description: 'A hand is visible, but no supported gesture explains it.',
    tone: 'warn',
  },
  rest: {
    label: 'Hand at rest',
    description: 'A hand is in frame but held in the rest position — nothing is inserted.',
    tone: 'idle',
  },
  no_hand: {
    label: 'No hand detected',
    description: 'The detector found no hand in this frame.',
    tone: 'idle',
  },
}

export const REJECTION_COPY: Record<string, string> = {
  low_confidence: 'Top score is below the acceptance threshold.',
  unsupported_or_low_confidence: 'Handshape is unsupported or below the acceptance certainty threshold.',
  low_margin: 'The top two candidates are too close to separate.',
  ambiguous_margin: 'The top two candidate gestures are too close to separate.',
  hand_too_small: 'The hand is too small in frame to read finger detail.',
  no_hand_detected: 'No hand in this frame.',
  rest_ambiguous: 'Possibly the rest pose, but not decisively.',
  no_candidates: 'The model returned no usable class.',
}

export function rejectionReason(code: string | null | undefined): string | null {
  if (!code) return null
  return REJECTION_COPY[code] ?? code
}
