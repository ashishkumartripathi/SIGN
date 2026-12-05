import type { GestureRef, RecognitionStatus } from './types'

/**
 * Text construction policy.
 *
 * The rules exist because a camera produces ~4 predictions per second, and a
 * naive "append every recognised letter" loop would emit `AAAAAA` for a single
 * held hand. Three mechanisms keep the transcript stable without guessing:
 *
 * 1. **Stability window** — a gesture must be seen `requiredFrames` consecutive
 *    times before it is committed. One frame is never enough.
 * 2. **Repeat cooldown** — after a commit, the *same* gesture cannot commit again
 *    until either it has been absent or `repeatCooldownMs` has elapsed. This is
 *    what allows "LL" in "HELLO" to be typed deliberately rather than by accident.
 * 3. **Explicit controls** — `space` and `del` are vocabulary members, so
 *    deleting is a recognised gesture rather than an inferred behaviour.
 *
 * Nothing here invents meaning: the mapping from gesture to character is fixed by
 * the backend vocabulary and the display string is used verbatim.
 */

export interface TranscriptConfig {
  requiredFrames: number
  repeatCooldownMs: number
  maxLength: number
}

export const DEFAULT_TRANSCRIPT_CONFIG: TranscriptConfig = {
  requiredFrames: 3,
  repeatCooldownMs: 1100,
  maxLength: 400,
}

export interface PendingGesture {
  label: string
  count: number
  required: number
}

export interface TranscriptState {
  text: string
  pending: PendingGesture | null
  lastCommitted: { label: string; at: number } | null
  lastEvent: CommitEvent | null
}

export type CommitKind = 'insert' | 'space' | 'delete'

export interface CommitEvent {
  kind: CommitKind
  label: string
  display: string
  at: number
  text: string
}

export const initialTranscript: TranscriptState = {
  text: '',
  pending: null,
  lastCommitted: null,
  lastEvent: null,
}

function applyGesture(text: string, gesture: GestureRef, maxLength: number): { text: string; kind: CommitKind } {
  if (gesture.kind === 'rest' || gesture.label === 'nothing') {
    return { text, kind: 'insert' }
  }
  if (gesture.label === 'space' || gesture.id === 'space') {
    return { text: text.endsWith(' ') || text.length === 0 ? text : (text + ' ').slice(0, maxLength), kind: 'space' }
  }
  if (gesture.label === 'del' || gesture.id === 'del') {
    return { text: text.slice(0, -1), kind: 'delete' }
  }
  if (text.length >= maxLength) return { text, kind: 'insert' }
  if (gesture.kind === 'word') {
    const prefix = text.length === 0 || text.endsWith(' ') ? '' : ' '
    return { text: (text + prefix + gesture.display).slice(0, maxLength), kind: 'insert' }
  }
  return { text: text + gesture.display, kind: 'insert' }
}

/**
 * Advance the transcript with one recognition result.
 *
 * Returns a new state plus the commit that occurred (if any) so the caller can
 * animate or announce it without re-deriving the decision.
 */
export function advance(
  state: TranscriptState,
  result: { status: RecognitionStatus; gesture: GestureRef | null },
  now: number,
  config: TranscriptConfig = DEFAULT_TRANSCRIPT_CONFIG,
): { state: TranscriptState; committed: CommitEvent | null } {
  const gesture = result.gesture

  // Only a positively recognised, non-rest gesture can move the transcript.
  if (result.status !== 'recognized' || !gesture || gesture.kind === 'rest') {
    return { state: { ...state, pending: null }, committed: null }
  }

  const same = state.pending && state.pending.label === gesture.label
  const count = same ? state.pending!.count + 1 : 1
  const pending: PendingGesture = { label: gesture.label, count, required: config.requiredFrames }

  if (count < config.requiredFrames) {
    return { state: { ...state, pending }, committed: null }
  }

  const blockingRepeat =
    state.lastCommitted !== null &&
    state.lastCommitted.label === gesture.label &&
    now - state.lastCommitted.at < config.repeatCooldownMs

  if (blockingRepeat) {
    // Hold at the threshold; the streak keeps accumulating but nothing is emitted
    // until the cooldown lapses. The UI shows this as "holding".
    return { state: { ...state, pending }, committed: null }
  }

  const { text, kind } = applyGesture(state.text, gesture, config.maxLength)
  const event: CommitEvent = {
    kind,
    label: gesture.label,
    display: gesture.display,
    at: now,
    text,
  }
  return {
    state: {
      text,
      pending: { ...pending, count: 0 },
      lastCommitted: { label: gesture.label, at: now },
      lastEvent: event,
    },
    committed: event,
  }
}

/** True when the current pending streak is being suppressed by the repeat cooldown. */
export function isHolding(state: TranscriptState, now: number, config: TranscriptConfig = DEFAULT_TRANSCRIPT_CONFIG): boolean {
  if (!state.pending || !state.lastCommitted) return false
  return (
    state.pending.label === state.lastCommitted.label &&
    state.pending.count >= config.requiredFrames &&
    now - state.lastCommitted.at < config.repeatCooldownMs
  )
}

export function undo(text: string): string {
  return text.slice(0, -1)
}

export function clear(): string {
  return ''
}

/** Progress toward a commit, in [0, 1]. Used for the confirmation ring. */
export function pendingProgress(state: TranscriptState, config: TranscriptConfig = DEFAULT_TRANSCRIPT_CONFIG): number {
  if (!state.pending) return 0
  return Math.min(1, state.pending.count / config.requiredFrames)
}
