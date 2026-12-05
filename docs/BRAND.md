# BRAND

## 1. Name

**Signary** — from *signary*: the set of signs used by a writing system. The word is
precise about scope. A signary is a finite, enumerable inventory of signs, which is
exactly what this product recognises — not a language, not a translator.

### Alternatives considered

| Name | Assessment |
|---|---|
| **Signary** | Distinctive, pronounceable, exact metaphor (a closed set of signs). Low collision risk in software. **Chosen.** |
| Signet | Short and memorable, but Signet Jewelers is a major trademark holder. Rejected. |
| Gestura | Pleasant, but generic in the gesture-tech space and used by several companies. Rejected. |
| Chironomia | Historically correct (the art of gesture in rhetoric), but hard to pronounce and spell. Rejected. |
| Mudra | Beautiful and apt, but culturally specific to Hindu and Buddhist ritual gesture; borrowing it for a commercial ASL tool would be appropriative. Rejected. |
| Handscript | Descriptive, but implies handwriting and is already used by branding agencies. Rejected. |

**No trademark search has been performed.** The name is a working title and must be
cleared before commercial launch. See `THIRD_PARTY_NOTICES.md` §7.

## 2. Voice

Plain, specific, unhurried. Confident about what the product does; explicit about what
it does not.

- Say the number. "12 static communication gestures" (on `landmark_core`), not "supports ASL".
- Name the limitation before the user hits it.
- No exclamation marks, no "revolutionary", no "seamless".
- Never imply translation.
- Prefer "recognises" over "understands". Prefer "handshape" over "gesture" when
  precision matters.

Examples:

> Your hands, spelled out.
> It shows you its confidence, and it says so when it does not know rather than guessing.

Not:

> ~~Revolutionary AI that translates sign language instantly.~~

## 3. Colour

Warm paper and deep forest, with one signal accent. No gradients as decoration, no
glassmorphism, no neon.

| Token | Hex | Use |
|---|---|---|
| `paper` | `#F6F4EF` | page canvas |
| `paper-deep` | `#EFEBE3` | recessed panels |
| `paper-card` | `#FFFFFF` | cards, inputs |
| `ink` | `#121417` | primary text |
| `ink-soft` | `#33383F` | body text |
| `ink-muted` | `#6B7076` | secondary text |
| `ink-faint` | `#94999F` | meta, captions |
| `line` | `#E2DCD1` | hairline borders |
| `line-strong` | `#CFC7B8` | emphasised borders |
| `forest-600` | `#1F4B43` | primary action, brand |
| `forest-50` | `#EDF3F1` | success tint |
| `signal` | `#D9542B` | fingertips, live indicator, step numerals — used sparingly |
| `warn` | `#B67A0F` | uncertain state |
| `danger` | `#B4342A` | unknown / error state |

Signal orange appears on exactly two things: the fingertip landmarks and the "live"
dot. If it starts appearing elsewhere, the identity is drifting.

## 4. Typography

| Role | Family | Notes |
|---|---|---|
| Display | Instrument Serif | 400 only; italic used for the emotional half of a headline |
| Body / UI | Inter | 400/500/600 |
| Data, labels, specs | JetBrains Mono | uppercase, `0.10–0.16em` tracking |

Scale: `display-xl` `clamp(2.75rem, 6.2vw, 5.25rem)` down to `eyebrow` at `0.6875rem`.
Headlines use `text-wrap: balance`; body uses `text-wrap: pretty`.

Fallbacks are declared for every family, so the product degrades to the system stack
without a layout break if Google Fonts is unreachable.

## 5. Mark

A rounded forest square containing a palm with four fingers and a thumb, one fingertip
in signal orange. It reads at 20 px and at favicon size, and it encodes the product's
one idea: a handshape becoming a character.

Files: `frontend/src/components/Logo.tsx` (component), `frontend/public/favicon.svg`.

## 6. Layout and motion

- Max content width 1180 px; gutters 20/32/40 px.
- Vertical rhythm 80/96/112 px between sections.
- One hairline grid in the hero, masked to a radial fade — structure, not decoration.
- Entrances: 14–18 px rise, 0.72 s, `cubic-bezier(0.22, 1, 0.36, 1)`, once.
- Hover: colour and shadow only; no scale jumps.
- **All motion is disabled** under `prefers-reduced-motion`, and content is never
  gated behind an animation.

## 7. Component rules

- Primary button: forest pill, paper text, shadow lift on hover.
- Secondary: hairline border on paper, darkens border on hover.
- Cards: white, `1.25rem` radius, hairline border, soft shadow. Never more than one
  shadow level per surface.
- Status is always a word plus a dot, never colour alone — the five recognition states
  must be distinguishable without colour vision.

## 8. What to avoid

Generic AI gradients · excessive glassmorphism · floating cards as filler · stock
"diverse hands" photography · rocket/lightbulb/sparkle icons · decorative 3D that costs
frames without carrying meaning · any visual that implies full sign-language
translation.
