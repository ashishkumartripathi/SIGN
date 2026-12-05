import { describe, expect, it } from 'vitest'
import {
  advance,
  clear,
  initialTranscript,
  isHolding,
  pendingProgress,
  undo,
  type TranscriptState,
} from './transcript'
import type { GestureRef, RecognitionStatus } from './types'

const letter = (display: string): GestureRef => ({
  id: `letter_${display.toLowerCase()}`,
  label: display,
  display,
  kind: 'letter',
  meaning: `Letter ${display}`,
})

const control = (label: string, kind: 'control' | 'rest' = 'control'): GestureRef => ({
  id: label,
  label,
  display: label === 'space' ? ' ' : label,
  kind,
  meaning: label,
})

const CONFIG = { requiredFrames: 3, repeatCooldownMs: 1000, maxLength: 40 }

function feed(
  state: TranscriptState,
  status: RecognitionStatus,
  gesture: GestureRef | null,
  now: number,
) {
  return advance(state, { status, gesture }, now, CONFIG)
}

describe('transcript stability window', () => {
  it('does not insert anything on a single frame', () => {
    const { state, committed } = feed(initialTranscript, 'recognized', letter('A'), 0)
    expect(committed).toBeNull()
    expect(state.text).toBe('')
    expect(state.pending?.count).toBe(1)
  })

  it('inserts exactly one character after three consecutive frames', () => {
    let state = initialTranscript
    state = feed(state, 'recognized', letter('B'), 0).state
    state = feed(state, 'recognized', letter('B'), 100).state
    const result = feed(state, 'recognized', letter('B'), 200)
    expect(result.committed?.kind).toBe('insert')
    expect(result.state.text).toBe('B')
  })

  it('resets the streak when a different gesture interrupts it', () => {
    let state = feed(initialTranscript, 'recognized', letter('A'), 0).state
    state = feed(state, 'recognized', letter('A'), 100).state
    state = feed(state, 'recognized', letter('C'), 200).state
    expect(state.text).toBe('')
    expect(state.pending?.label).toBe('C')
    expect(state.pending?.count).toBe(1)
  })

  it('resets the streak when the hand leaves the frame', () => {
    let state = feed(initialTranscript, 'recognized', letter('A'), 0).state
    state = feed(state, 'recognized', letter('A'), 100).state
    state = feed(state, 'no_hand', null, 200).state
    expect(state.pending).toBeNull()
    expect(state.text).toBe('')
  })

  it('never inserts for uncertain or unknown results', () => {
    for (const status of ['uncertain', 'unknown', 'rest'] as RecognitionStatus[]) {
      const { state, committed } = feed(initialTranscript, status, letter('D'), 0)
      expect(committed).toBeNull()
      expect(state.text).toBe('')
    }
  })

  it('reports progress toward a commit', () => {
    let state = feed(initialTranscript, 'recognized', letter('E'), 0).state
    expect(pendingProgress(state, CONFIG)).toBeCloseTo(1 / 3)
    state = feed(state, 'recognized', letter('E'), 100).state
    expect(pendingProgress(state, CONFIG)).toBeCloseTo(2 / 3)
  })
})

describe('repeat suppression', () => {
  it('does not repeat a held letter inside the cooldown', () => {
    let state = initialTranscript
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', letter('L'), i * 100).state
    expect(state.text).toBe('L')

    // Three more frames of the same held hand, well inside the cooldown.
    for (let i = 3; i < 6; i += 1) state = feed(state, 'recognized', letter('L'), i * 100).state
    expect(state.text).toBe('L')
    expect(isHolding(state, 500, CONFIG)).toBe(true)
  })

  it('allows the same letter again once the cooldown has elapsed', () => {
    let state = initialTranscript
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', letter('L'), i * 100).state
    expect(state.text).toBe('L')

    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', letter('L'), 2000 + i * 100).state
    expect(state.text).toBe('LL')
  })
})

describe('control gestures', () => {
  it('appends a space and refuses to double it', () => {
    let state = initialTranscript
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', letter('H'), i * 10).state
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', control('space'), 100 + i * 10).state
    expect(state.text).toBe('H ')

    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', control('space'), 2000 + i * 10).state
    expect(state.text).toBe('H ')
  })

  it('deletes the previous character', () => {
    let state = initialTranscript
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', letter('X'), i * 10).state
    expect(state.text).toBe('X')
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', control('del'), 100 + i * 10).state
    expect(state.text).toBe('')
  })

  it('treats the rest class as a no-op', () => {
    const { state } = feed(initialTranscript, 'recognized', control('nothing', 'rest'), 0)
    expect(state.text).toBe('')
  })
})

describe('manual editing helpers', () => {
  it('undoes one character and clears the rest', () => {
    expect(undo('HELLO')).toBe('HELL')
    expect(undo('')).toBe('')
    expect(clear()).toBe('')
  })

  it('inserts word gestures with automatic space separation', () => {
    const word = (label: string, display: string): GestureRef => ({
      id: label,
      label,
      display,
      kind: 'word',
      meaning: display,
    })
    let state = initialTranscript
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', word('open_palm', 'HELLO'), i * 10).state
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', word('thumbs_up', 'YES'), 100 + i * 10).state
    expect(state.text).toBe('HELLO YES')
  })

  it('tolerates a single transient uncertain frame without resetting stability progress', () => {
    let state = feed(initialTranscript, 'recognized', letter('A'), 0).state
    state = feed(state, 'recognized', letter('A'), 100).state
    // Single-frame flicker to uncertain keeps the 2/3 streak intact
    state = feed(state, 'uncertain', null, 200).state
    expect(state.pending?.count).toBe(2)
    expect(state.text).toBe('')
    // Completing the 3rd matching frame commits A
    const committed = feed(state, 'recognized', letter('A'), 300)
    expect(committed.committed?.display).toBe('A')
    expect(committed.state.text).toBe('A')

    // Two consecutive uncertain frames DO clear the streak
    let s2 = feed(initialTranscript, 'recognized', letter('B'), 0).state
    s2 = feed(s2, 'uncertain', null, 100).state
    s2 = feed(s2, 'uncertain', null, 200).state
    expect(s2.pending).toBeNull()
  })

  it('prevents held word-gesture spam even after cooldown until hand leaves or switches gesture', () => {
    const hello: GestureRef = {
      id: 'open_palm',
      label: 'open_palm',
      display: 'HELLO',
      kind: 'word',
      meaning: 'Open palm',
    }
    let state = initialTranscript
    // Commit HELLO once
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', hello, i * 100).state
    expect(state.text).toBe('HELLO')

    // Continuously holding HELLO well past repeatCooldownMs (at 4000-5000ms) must NOT spam HELLO HELLO
    for (let i = 0; i < 6; i += 1) {
      state = feed(state, 'recognized', hello, 4000 + i * 250).state
    }
    expect(state.text).toBe('HELLO')
    expect(isHolding(state, 5500, CONFIG)).toBe(true)

    // Removing hand (no_hand) releases the word lock, allowing deliberate second HELLO
    state = feed(state, 'no_hand', null, 6000).state
    expect(isHolding(state, 6100, CONFIG)).toBe(false)
    for (let i = 0; i < 3; i += 1) state = feed(state, 'recognized', hello, 6200 + i * 100).state
    expect(state.text).toBe('HELLO HELLO')
  })
})
