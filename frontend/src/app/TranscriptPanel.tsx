import { useCallback, useEffect, useState } from 'react'

interface Props {
  text: string
  onChange: (value: string) => void
  onUndo: () => void
  onClear: () => void
  onSpace: () => void
  lastEvent: { display: string; at: number } | null
}

const MAX = 400

export default function TranscriptPanel({ text, onChange, onUndo, onClear, onSpace, lastEvent }: Props) {
  const [copied, setCopied] = useState(false)
  const [speaking, setSpeaking] = useState(false)
  const [announcement, setAnnouncement] = useState('')

  useEffect(() => {
    if (lastEvent) setAnnouncement(`Inserted ${lastEvent.display.trim() || 'space'}`)
  }, [lastEvent])

  useEffect(() => {
    if (!copied) return
    const timer = window.setTimeout(() => setCopied(false), 1800)
    return () => window.clearTimeout(timer)
  }, [copied])

  const copy = useCallback(async () => {
    if (!text) return
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
    } catch {
      // Clipboard is unavailable over plain http on some browsers. Falling back to
      // selecting the textarea keeps the action useful instead of failing silently.
      const area = document.getElementById('transcript-input') as HTMLTextAreaElement | null
      area?.select()
    }
  }, [text])

  const speak = useCallback(() => {
    if (!text || typeof window.speechSynthesis === 'undefined') return
    window.speechSynthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(text)
    utterance.rate = 0.95
    utterance.onstart = () => setSpeaking(true)
    utterance.onend = () => setSpeaking(false)
    utterance.onerror = () => setSpeaking(false)
    window.speechSynthesis.speak(utterance)
  }, [text])

  useEffect(() => () => window.speechSynthesis?.cancel(), [])

  return (
    <section className="rounded-xl2 border border-line bg-paper-card p-5 shadow-card" aria-labelledby="transcript-heading">
      <div className="flex items-center justify-between gap-3">
        <h2 id="transcript-heading" className="label-mono">
          Transcript
        </h2>
        <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-ink-faint tabular">
          {text.length}/{MAX}
        </span>
      </div>

      <label htmlFor="transcript-input" className="sr-only">
        Recognised text. You can edit this directly.
      </label>
      <textarea
        id="transcript-input"
        value={text}
        onChange={(event) => onChange(event.target.value.slice(0, MAX))}
        placeholder="Recognised letters appear here. You can type or edit this text at any time."
        spellCheck={false}
        rows={4}
        className="mt-3 w-full resize-y rounded-xl border border-line bg-paper px-3.5 py-3 font-sans text-[1.02rem] leading-relaxed tracking-[0.03em] text-ink placeholder:text-ink-faint/80 focus:border-forest-300 focus:bg-paper-card focus:outline-none"
      />

      <div className="mt-3 flex flex-wrap items-center gap-1.5">
        <button type="button" onClick={onSpace} className="btn-quiet !px-2.5 !py-1.5 !text-[11.5px]" title="Insert a space">
          Space
        </button>
        <button
          type="button"
          onClick={onUndo}
          disabled={text.length === 0}
          className="btn-quiet !px-2.5 !py-1.5 !text-[11.5px]"
          title="Remove the last character"
        >
          Undo
        </button>
        <button
          type="button"
          onClick={onClear}
          disabled={text.length === 0}
          className="btn-quiet !px-2.5 !py-1.5 !text-[11.5px]"
        >
          Clear
        </button>

        <span className="mx-1 h-4 w-px bg-line" aria-hidden="true" />

        <button
          type="button"
          onClick={() => void copy()}
          disabled={text.length === 0}
          className="btn-quiet !px-2.5 !py-1.5 !text-[11.5px]"
        >
          {copied ? 'Copied' : 'Copy'}
        </button>
        <button
          type="button"
          onClick={speak}
          disabled={text.length === 0 || typeof window === 'undefined' || typeof window.speechSynthesis === 'undefined'}
          className="btn-quiet !px-2.5 !py-1.5 !text-[11.5px]"
          title="Read the transcript aloud using your browser's voice"
        >
          {speaking ? 'Speaking…' : 'Speak'}
        </button>
      </div>

      <p aria-live="polite" className="sr-only">
        {announcement}
      </p>

      <p className="mt-3 border-t border-line pt-3 text-[11px] leading-relaxed text-ink-faint">
        Letters are inserted after three consecutive matching results. Space and delete are gestures in
        the vocabulary; everything here is ordinary editable text.
      </p>
    </section>
  )
}
