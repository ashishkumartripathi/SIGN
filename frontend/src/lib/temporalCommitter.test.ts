import { describe, expect, it } from 'vitest'
import {
  DEFAULT_TEMPORAL_COMMIT_CONFIG,
  advanceTemporal,
  initialTemporalCommitState,
} from './temporalCommitter'
import type { GestureRef } from './types'

const sign = (id: string, display: string): GestureRef => ({
  id,
  label: id,
  display,
  kind: 'word',
  meaning: display,
})

describe('temporal sequence committer', () => {
  it('progresses from candidate to committed recognition and enforces neutral-return duplicate lock', () => {
    const thankYou = sign('thank_you', 'THANK YOU')
    let state = initialTemporalCommitState

    // 1st recognition tick enters candidate phase without committing immediately
    let step = advanceTemporal(state, { status: 'recognized', gesture: thankYou, timestampMs: 100 })
    expect(step.committed).toBeNull()
    expect(step.state.phase).toBe('candidate')
    state = step.state

    // 2nd confirmation tick commits THANK YOU cleanly and enters neutral-return lock
    step = advanceTemporal(state, { status: 'recognized', gesture: thankYou, timestampMs: 200 })
    expect(step.committed?.display).toBe('THANK YOU')
    expect(step.state.text).toBe('THANK YOU')
    expect(step.state.phase).toBe('recognized')
    state = step.state

    // Trailing sliding-window frames (every 600ms <= maxGapMs) must NOT duplicate THANK YOU even after cooldownMs passes
    for (const ts of [800, 1400, 2000]) {
      step = advanceTemporal(state, { status: 'recognized', gesture: thankYou, timestampMs: ts })
      expect(step.committed).toBeNull()
      expect(step.state.phase).toBe('cooldown')
      expect(step.state.text).toBe('THANK YOU')
      state = step.state
    }

    // Hand leaving frame resets neutral-return lock so a deliberate 2nd sign can commit cleanly
    step = advanceTemporal(state, { status: 'no_hand', gesture: null, timestampMs: 2200 })
    expect(step.state.phase).toBe('idle')
    state = step.state

    step = advanceTemporal(state, { status: 'recognized', gesture: thankYou, timestampMs: 2350 })
    step = advanceTemporal(step.state, { status: 'recognized', gesture: thankYou, timestampMs: 2450 })
    expect(step.committed?.display).toBe('THANK YOU')
    expect(step.state.text).toBe('THANK YOU THANK YOU')
  })

  it('transitions to interrupted phase on dropout, timestamp inversion, or large frame gap without committing', () => {
    const help = sign('help', 'HELP')
    let state = advanceTemporal(initialTemporalCommitState, {
      status: 'recognized',
      gesture: help,
      timestampMs: 500,
    }).state

    // Missing second hand interrupts candidate streak cleanly
    let res = advanceTemporal(state, {
      status: 'uncertain',
      gesture: null,
      timestampMs: 600,
      rejectionReason: 'missing_second_hand_for_two_hand_sign',
    })
    expect(res.committed).toBeNull()
    expect(res.state.phase).toBe('interrupted')
    expect(res.state.interruptionReason).toBe('missing_second_hand_for_two_hand_sign')

    // Timestamp gap exceeding maxGapMs triggers interrupted state
    res = advanceTemporal(res.state, {
      status: 'recognized',
      gesture: help,
      timestampMs: 500 + DEFAULT_TEMPORAL_COMMIT_CONFIG.maxGapMs + 500,
    })
    expect(res.committed).toBeNull()
    expect(res.state.phase).toBe('interrupted')
    expect(res.state.interruptionReason).toBe('sequence_gap_exceeded')

    // Non-monotonic timestamp triggers interrupted state
    res = advanceTemporal(res.state, {
      status: 'recognized',
      gesture: help,
      timestampMs: 100,
    })
    expect(res.committed).toBeNull()
    expect(res.state.phase).toBe('interrupted')
    expect(res.state.interruptionReason).toBe('non_monotonic_timestamp')
  })

  it('tracks insufficient window as collecting phase without false failure', () => {
    const res = advanceTemporal(initialTemporalCommitState, {
      status: 'uncertain',
      gesture: null,
      timestampMs: 100,
      rejectionReason: 'insufficient_temporal_window',
    })
    expect(res.committed).toBeNull()
    expect(res.state.phase).toBe('collecting')
  })
})
