# Master Vision & Brand Identity — SignScribe

## 1. Product Name Evaluation & Selection

Before finalizing the product identity, four original candidate names were evaluated across memorability, pronunciation, relevance, distinctiveness, technology fit, and trademark/domain considerations (note: formal legal trademark clearance and live domain registration checks have not been executed and must be completed prior to public commercial launch):

| Candidate | Memorability | Pronunciation | Relevance | Tech Fit | Notes & Potential Conflicts |
|---|---|---|---|---|---|
| **SignScribe** *(Selected)* | High | Effortless (`/ˈsaɪn.skraɪb/`) | Directly conveys turning hand signs into written text | Strong, clean software tone | Clear product narrative; verify `.com`/`.ai` availability & USPTO/EUIPO class 9/42 before public launch |
| **PalmScript** | High | Easy | Connects hand geometry with text output | Good, slightly poetic | Narrower connotation ("palm" vs full finger/hand pose) |
| **ManuLex** | Medium | Crisp | Latin *manus* (hand) + *lex* (word) | Academic / ML | Less immediately intuitive to first-time accessibility users |
| **KineLex** | Medium | Moderate | *Kinesis* (motion) + *lex* | Robotics / CV | Implies dynamic motion rather than static hand gestures |

**Selected Product Name**: **SignScribe**  
**Tagline**: *Precision static hand-gesture recognition into structured text.*

---

## 2. Mission & Product Philosophy

**Mission**: Make communication and interactive text composition through a formally defined vocabulary of static hand gestures reliable, transparent, and privacy-respecting using real computer vision and calibrated machine learning.

### Non-Negotiable Principles
1. **Accessibility before gimmicks**: Clean light-themed contrast (WCAG AA+), keyboard navigation, and optional speech synthesis.
2. **Actual recognition before visual simulation**: Every webcam and image prediction originates from real computer vision and model inference.
3. **Reliability before feature count**: Explicit `no_hand`, `uncertain`, and `unsupported` states prevent forced false positives.
4. **Honest scope**: SignScribe recognizes a **clearly documented vocabulary of static hand gestures** and optional ASL fingerspelling characters — it does **not** claim to translate full natural sign languages (such as ASL/BSL grammar, facial non-manual markers, or continuous temporal signing).
5. **Privacy-conscious processing**: All recognition and optional sample collection run locally by default; zero camera frames are stored or uploaded without explicit user consent.

---

## 3. Target Users & Core Experiences

### Target Users
- **Accessibility & assistive-communication users** composing short phrases or commands via static hand signs.
- **Educators & learners** practicing static hand configurations and fingerspelling with immediate landmark feedback.
- **ML & CV researchers/builders** evaluating landmark vs. image-based models and curating clean, consent-gated local gesture datasets.

### Two Cohesive User Experiences
1. **Experience A — Product Landing Website (`/`)**:
   - Light-themed architectural layout with an interactive Three.js / React Three Fiber 3D articulated 21-landmark hand visualization (with graceful CSS/SVG fallback when WebGL is unavailable).
   - Honest explanation of the problem, pipeline, real implemented features, technology stack, supported gesture vocabulary, and system limitations.
   - Direct Call-to-Action routing to `/app` (Recognition Studio) and `/collect` (Controlled Dataset Studio).
2. **Experience B — Recognition Application (`/app`) & Dataset Studio (`/dataset`)**:
   - Live webcam frame inference (throttled & stabilized) and image file upload sharing the exact same backend CV pipeline.
   - Real-time 21-landmark overlay, explicit recognition state machine (`camera_off`, `no_hand`, `hand_detected`, `recognized`, `uncertain`, `unsupported`, `error`), temporal confirmation buffer for text composition, undo/clear/space/backspace controls, editable text pad, and session history.
   - Controlled data collection, dataset splitting, training trigger, and model version registry with evaluation gates.

---

## 4. Visual Identity & Design System

- **Theme**: Sophisticated Light Architectural Palette
- **Background Canvas**: Warm Alabaster `#FAF9F6`
- **Elevated Surface**: Pure Porcelain `#FFFFFF` with `1px solid #E5E7EB` hairline borders
- **Muted Surface**: Subtle Stone `#F3F4F6`
- **Primary Ink**: Deep Slate `#111827` | Secondary Ink `#4B5563` | Muted Ink `#6B7280`
- **Primary Accent**: Precision Cobalt `#1D4ED8` (hover `#1E40AF`)
- **Landmark / CV Accent**: Signal Teal `#0D9488`
- **Semantic Status Tokens**:
  - Recognized: Emerald `#059669` (`#ECFDF5` surface)
  - Uncertain / Stabilizing: Amber `#D97706` (`#FFFBEB` surface)
  - Unsupported / Error: Crimson `#DC2626` (`#FEF2F2` surface)
- **Typography**: `Plus Jakarta Sans` (display & headings), `Inter` (UI & body), `JetBrains Mono` (telemetry, confidence margins, API payloads)
- **Brand Voice**: Clear, technical, transparent, respectful, free of hype or fabricated accuracy claims.
