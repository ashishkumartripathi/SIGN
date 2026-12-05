"""The product vocabulary, and how a model's output classes map onto it.

Two concepts are deliberately separated:

**Semantic gestures** (:data:`VOCABULARY`) — what the product can express. This is
fixed: 26 letters plus three controls. It is the contract the UI, the transcript
and the documentation are written against.

**Model classes** — whatever a particular artefact happens to output. A model may
recognise all 29 gestures, only the 26 letters, or include a duplicate training
directory such as ``A_aug``. :func:`build_mapping` reconciles the two and raises if
a class cannot be mapped, so a mislabelled head can never silently produce wrong
letters.

This indirection is what allows the shipped model to be replaced without touching
the product's meaning model, and it lets ``/api/v1/gestures`` report honest
per-gesture ``modelSupport`` instead of pretending every control gesture is
recognisable.

Scope, enforced in documentation and product copy: this is **static fingerspelling
recognition over a closed vocabulary**. It is not a sign-language translator and
does not model grammar, motion, facial expression or spatial reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

MOTION_LETTERS: Final[frozenset[str]] = frozenset({"j", "z"})


class VocabularyError(RuntimeError):
    """Raised when a model's class list cannot be reconciled with the vocabulary."""


@dataclass(frozen=True, slots=True)
class Gesture:
    """One semantic gesture in the supported vocabulary."""

    id: str
    label: str
    display: str
    kind: str  # "letter" | "control" | "rest"
    meaning: str
    hand_configuration: str
    limitations: str
    #: Raw model labels that resolve to this gesture; empty if the shipped model
    #: does not recognise it.
    raw_classes: tuple[str, ...] = ()
    train_samples: int | None = None
    tags: tuple[str, ...] = ()

    def to_public(self) -> dict:
        supported = bool(self.raw_classes)
        return {
            "id": self.id,
            "label": self.label,
            "display": self.display,
            "kind": self.kind,
            "meaning": self.meaning,
            "handConfiguration": self.hand_configuration,
            "limitations": self.limitations,
            "modelSupport": {
                "supported": supported,
                "rawClasses": list(self.raw_classes),
                # Provenance is never invented: None means "not recorded".
                "trainSamples": self.train_samples,
                "trainSamplesKnown": self.train_samples is not None,
            },
            "tags": list(self.tags),
        }


_HANDSHAPE_NOTES: Final[dict[str, str]] = {
    "A": "Closed fist, thumb resting alongside the index finger.",
    "B": "Flat open hand, fingers together and upright, thumb across the palm.",
    "C": "Fingers and thumb curved to form a C.",
    "D": "Index upright, other fingers and thumb meeting to form a circle.",
    "E": "Fingers bent at the knuckles, thumb tucked across them.",
    "F": "Index and thumb touching to form a circle, other three fingers upright.",
    "G": "Index and thumb extended horizontally and parallel, other fingers closed.",
    "H": "Index and middle extended together horizontally, other fingers closed.",
    "I": "Pinky upright, other fingers closed into the palm.",
    "J": "Pinky upright; the canonical sign traces a J in the air.",
    "K": "Index and middle upright in a V, thumb between them.",
    "L": "Index upright and thumb out at a right angle, forming an L.",
    "M": "Three fingers folded over the thumb, which is tucked beneath them.",
    "N": "Two fingers folded over the thumb, which is tucked beneath them.",
    "O": "All fingers and thumb curved to meet, forming an O.",
    "P": "Middle finger forward, index down, thumb between them (K rotated).",
    "Q": "Index and thumb pointing down and parallel, other fingers closed.",
    "R": "Index and middle upright and crossed.",
    "S": "Closed fist with the thumb wrapped across the front of the fingers.",
    "T": "Closed fist with the thumb tucked between index and middle.",
    "U": "Index and middle upright and together, other fingers closed.",
    "V": "Index and middle upright and separated in a V.",
    "W": "Index, middle and ring upright and separated.",
    "X": "Index hooked at the first joint, other fingers closed.",
    "Y": "Thumb and pinky extended, other fingers closed.",
    "Z": "Index extended; the canonical sign traces a Z in the air.",
}


def _letter(letter: str) -> Gesture:
    key = letter.lower()
    limitations = (
        "Requires the full handshape to be visible; fingers occluding one another "
        "reduce confidence. Recognition is static: the model does not observe motion."
    )
    tags = ["fingerspelling"]
    if key in MOTION_LETTERS:
        limitations = (
            "In canonical ASL this letter is produced with motion. The model observes a "
            "single frame, so it can only match a static handshape that approximates the "
            "letter, and is measurably less reliable than the other letters. Treat the "
            "result as a hint, not a transcription."
        )
        tags = ["fingerspelling", "motion-letter", "low-reliability"]
    return Gesture(
        id=f"letter_{key}",
        label=letter,
        display=letter,
        kind="letter",
        meaning=f"Letter {letter}",
        hand_configuration=_HANDSHAPE_NOTES.get(letter, "Standard ASL fingerspelling handshape."),
        limitations=limitations,
        tags=tuple(tags),
    )


def _controls() -> list[Gesture]:
    return [
        Gesture(
            id="space",
            label="space",
            display=" ",
            kind="control",
            meaning="Insert a space",
            hand_configuration="Open hand held flat towards the camera.",
            limitations=(
                "Not a linguistic sign. Only produced as a gesture if the model exposes a "
                "'space' class; otherwise it is available as an explicit control."
            ),
            tags=("control",),
        ),
        Gesture(
            id="del",
            label="del",
            display="del",
            kind="control",
            meaning="Delete the previous character",
            hand_configuration="Handshape reserved for deletion; it never inserts visible text.",
            limitations=(
                "Not a linguistic sign. Only produced as a gesture if the model exposes a "
                "'del' class; otherwise it is available as an explicit control."
            ),
            tags=("control",),
        ),
        Gesture(
            id="nothing",
            label="nothing",
            display="nothing",
            kind="rest",
            meaning="No gesture / rest position",
            hand_configuration=(
                "Rest posture. Classified explicitly so the product can distinguish "
                "'hand present but at rest' from 'a letter was recognised'."
            ),
            limitations=(
                "Not a linguistic sign. Without a dedicated rest class the product relies on "
                "confidence rejection instead, which is strictly weaker."
            ),
            tags=("control", "rest"),
        ),
    ]


VOCABULARY: Final[dict[str, Gesture]] = {
    **{f"letter_{c.lower()}": _letter(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    **{g.id: g for g in _controls()},
}

#: Canonical raw-label key -> gesture id. ``_aug`` suffixes are stripped before
#: lookup, so a duplicated augmentation directory folds onto its base letter.
_RAW_KEY_TO_ID: Final[dict[str, str]] = {
    **{c.lower(): f"letter_{c.lower()}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    "space": "space",
    "del": "del",
    "nothing": "nothing",
}


def canonical_key(raw_label: str) -> str:
    """Normalise a model class name for lookup."""
    key = raw_label.strip()
    lowered = key.lower()
    for suffix in ("_aug", "-aug", "_augmented"):
        if lowered.endswith(suffix):
            return lowered[: -len(suffix)]
    return lowered


def build_mapping(raw_labels: tuple[str, ...] | list[str]) -> dict[str, str]:
    """Map each model class onto a gesture id, or fail loudly.

    Raises :class:`VocabularyError` when a class cannot be mapped: a silent skip
    would shift every subsequent letter, which is the failure mode this function
    exists to prevent.
    """
    if not raw_labels:
        raise VocabularyError("model declares no output classes")

    mapping: dict[str, str] = {}
    for raw in raw_labels:
        gesture_id = _RAW_KEY_TO_ID.get(canonical_key(raw))
        if gesture_id is None:
            raise VocabularyError(
                f"model class {raw!r} has no vocabulary entry; refusing to guess"
            )
        if gesture_id in mapping.values():
            # Duplicate directories (e.g. A and A_aug) are allowed: their
            # probabilities are summed downstream.
            continue
        mapping[raw] = gesture_id

    # A duplicate that was skipped above still needs its own mapping entry.
    for raw in raw_labels:
        if raw not in mapping:
            mapping[raw] = _RAW_KEY_TO_ID[canonical_key(raw)]

    return mapping


def with_support(mapping: dict[str, str]) -> dict[str, Gesture]:
    """Return the vocabulary annotated with which gestures this model recognises."""
    by_gesture: dict[str, list[str]] = {}
    for raw, gesture_id in mapping.items():
        by_gesture.setdefault(gesture_id, []).append(raw)

    annotated: dict[str, Gesture] = {}
    for gesture_id, gesture in VOCABULARY.items():
        raws = tuple(sorted(by_gesture.get(gesture_id, ())))
        annotated[gesture_id] = Gesture(
            id=gesture.id,
            label=gesture.label,
            display=gesture.display,
            kind=gesture.kind,
            meaning=gesture.meaning,
            hand_configuration=gesture.hand_configuration,
            limitations=gesture.limitations,
            raw_classes=raws,
            train_samples=gesture.train_samples,
            tags=gesture.tags,
        )
    return annotated


def public_vocabulary(mapping: dict[str, str] | None = None) -> list[dict]:
    """Vocabulary in stable, documented order: letters, then controls."""
    annotated = with_support(mapping or {})
    letters = [annotated[f"letter_{c.lower()}"] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    controls = [annotated[k] for k in ("space", "del", "nothing")]
    return [g.to_public() for g in letters + controls]


# ---------------------------------------------------------------------------
# Landmark Core deterministic 12-gesture vocabulary (default working baseline)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CoreLandmarkGesture:
    """One deterministic geometric static gesture in the landmark_core baseline."""

    id: str
    label: str
    display: str
    kind: str  # "word" | "control"
    meaning: str
    text_token: str
    hand_configuration: str
    limitations: str

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "display": self.display,
            "kind": self.kind,
            "meaning": self.meaning,
            "textToken": self.text_token,
            "handConfiguration": self.hand_configuration,
            "limitations": self.limitations,
            "modelSupport": {
                "supported": True,
                "engineType": "deterministic_geometric_rules",
                "rawClasses": [self.id],
                "trainSamples": 0,
                "trainSamplesKnown": True,
                "note": "Deterministic anatomical geometry rule over 21 MediaPipe landmarks (not a trained ML model).",
            },
            "tags": ["landmark_core", "deterministic_rules"],
        }


CORE_LANDMARK_VOCABULARY: Final[tuple[CoreLandmarkGesture, ...]] = (
    CoreLandmarkGesture(
        id="open_palm",
        label="Open Palm",
        display="HELLO",
        kind="word",
        meaning="HELLO",
        text_token="HELLO",
        hand_configuration="All five digits extended and comfortably spread, palm facing camera.",
        limitations="Fingers must be visibly separated; pressed fingers lower spread confidence.",
    ),
    CoreLandmarkGesture(
        id="closed_fist",
        label="Closed Fist",
        display="STOP",
        kind="word",
        meaning="STOP",
        text_token="STOP",
        hand_configuration="Index, middle, ring, and pinky curled into palm; thumb tucked neutrally.",
        limitations="Extreme side-on angles that hide curled fingertips reduce landmark stability.",
    ),
    CoreLandmarkGesture(
        id="thumbs_up",
        label="Thumbs Up",
        display="YES",
        kind="word",
        meaning="YES",
        text_token="YES",
        hand_configuration="Thumb extended upward above wrist; four fingers curled.",
        limitations="Orientation-dependent: thumb must point clearly upward in image coordinates.",
    ),
    CoreLandmarkGesture(
        id="thumbs_down",
        label="Thumbs Down",
        display="NO",
        kind="word",
        meaning="NO",
        text_token="NO",
        hand_configuration="Thumb extended downward below wrist; four fingers curled.",
        limitations="Orientation-dependent: thumb must point clearly downward in image coordinates.",
    ),
    CoreLandmarkGesture(
        id="ok_sign",
        label="OK Sign",
        display="OK",
        kind="word",
        meaning="OK",
        text_token="OK",
        hand_configuration="Thumb tip and index tip pinched together; middle, ring, and pinky extended.",
        limitations="Requires visible thumb-index tip proximity.",
    ),
    CoreLandmarkGesture(
        id="peace_sign",
        label="Peace / Two",
        display="PEACE",
        kind="word",
        meaning="PEACE",
        text_token="PEACE",
        hand_configuration="Index and middle fingers extended in a V shape; thumb, ring, pinky curled.",
        limitations="Keeping index and middle pressed together lowers separation score.",
    ),
    CoreLandmarkGesture(
        id="pointing_index",
        label="Pointing Index",
        display="ATTENTION",
        kind="word",
        meaning="ATTENTION",
        text_token="ATTENTION",
        hand_configuration="Index finger extended; thumb, middle, ring, and pinky curled.",
        limitations="Pointing straight into the lens foreshortens the index finger.",
    ),
    CoreLandmarkGesture(
        id="three_fingers",
        label="Three Fingers",
        display="THREE",
        kind="word",
        meaning="THREE",
        text_token="THREE",
        hand_configuration="Index, middle, and ring extended; thumb and pinky curled.",
        limitations="Requires thumb tucked to stay distinct from OK Sign.",
    ),
    CoreLandmarkGesture(
        id="four_fingers",
        label="Four Fingers",
        display="FOUR",
        kind="word",
        meaning="FOUR",
        text_token="FOUR",
        hand_configuration="Index, middle, ring, and pinky extended; thumb tucked across palm.",
        limitations="Thumb must be tucked inward to distinguish from Open Palm.",
    ),
    CoreLandmarkGesture(
        id="i_love_you",
        label="ILY Sign",
        display="I LOVE YOU",
        kind="word",
        meaning="I LOVE YOU",
        text_token="I LOVE YOU",
        hand_configuration="Thumb, index, and pinky extended; middle and ring curled.",
        limitations="Middle and ring fingers must stay visibly curled.",
    ),
    CoreLandmarkGesture(
        id="call_me",
        label="Call / Shaka",
        display="CALL",
        kind="word",
        meaning="CALL",
        text_token="CALL",
        hand_configuration="Thumb and pinky extended; index, middle, and ring curled.",
        limitations="Partially curled pinky may overlap with closed fist.",
    ),
    CoreLandmarkGesture(
        id="l_sign",
        label="L Shape",
        display=" ",
        kind="control",
        meaning="Insert a space",
        text_token=" ",
        hand_configuration="Thumb and index extended roughly perpendicular; middle, ring, pinky curled.",
        limitations="Acts as a word separator when composing phrases.",
    ),
)

CORE_LANDMARK_MAP: Final[dict[str, CoreLandmarkGesture]] = {
    g.id: g for g in CORE_LANDMARK_VOCABULARY
}


def public_core_vocabulary() -> list[dict]:
    """Return the 12 deterministic landmark_core gestures in canonical order."""
    return [g.to_public() for g in CORE_LANDMARK_VOCABULARY]


@dataclass(frozen=True, slots=True)
class ReferenceSignSpec:
    """Feasibility specification for one label in the 19-sign reference vocabulary."""

    id: str
    target_label: str
    verdict: str  # "feasible_static" | "static_with_orientation_caveat" | "unsupported_current_pipeline"
    requires_temporal: bool
    requires_two_hands: bool
    requires_body_context: bool
    requires_palm_orientation: bool
    requires_signer_verification: bool
    shipped_handshape_alias: str | None
    notes: str

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "targetLabel": self.target_label,
            "verdict": self.verdict,
            "requirements": {
                "temporal": self.requires_temporal,
                "twoHands": self.requires_two_hands,
                "bodyContext": self.requires_body_context,
                "palmOrientation": self.requires_palm_orientation,
                "signerVerification": self.requires_signer_verification,
            },
            "shippedHandshapeAlias": self.shipped_handshape_alias,
            "notes": self.notes,
        }


REFERENCE_VOCABULARY_19: Final[tuple[ReferenceSignSpec, ...]] = (
    ReferenceSignSpec(
        id="hello",
        target_label="HELLO",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=True,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias="open_palm",
        notes="ASL HELLO moves outward from temple/forehead; shipped open_palm fires on any open hand regardless of motion or head anchor.",
    ),
    ReferenceSignSpec(
        id="my_name_is",
        target_label="MY NAME IS",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=True,
        requires_body_context=True,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Multi-sign phrase combining chest tap (MY) + two-hand H-tap (NAME) + optional linking sequence.",
    ),
    ReferenceSignSpec(
        id="thank_you",
        target_label="THANK YOU",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=True,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias="open_palm",
        notes="Requires chin anchor plus outward downward trajectory.",
    ),
    ReferenceSignSpec(
        id="yes",
        target_label="YES",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=False,
        requires_palm_orientation=False,
        requires_signer_verification=True,
        shipped_handshape_alias="thumbs_up",
        notes="ASL YES nods a closed S-fist at the wrist; shipped YES triggers on thumbs-up gesture instead.",
    ),
    ReferenceSignSpec(
        id="no",
        target_label="NO",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=False,
        requires_palm_orientation=False,
        requires_signer_verification=True,
        shipped_handshape_alias="thumbs_down",
        notes="ASL NO snaps index and middle fingers onto thumb; shipped NO triggers on thumbs-down gesture instead.",
    ),
    ReferenceSignSpec(
        id="help",
        target_label="HELP",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=True,
        requires_body_context=False,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires closed fist resting on open palm with upward lifting motion; second hand is discarded by current detector.",
    ),
    ReferenceSignSpec(
        id="i_love_you",
        target_label="I LOVE YOU",
        verdict="feasible_static",
        requires_temporal=False,
        requires_two_hands=False,
        requires_body_context=False,
        requires_palm_orientation=False,
        requires_signer_verification=True,
        shipped_handshape_alias="i_love_you",
        notes="Genuinely static single-hand shape (thumb + index + pinky extended); supported statically by landmark_core subject to human validation.",
    ),
    ReferenceSignSpec(
        id="please",
        target_label="PLEASE",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=True,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias="open_palm",
        notes="Requires open palm rubbing circularly on chest; collides with shipped open_palm.",
    ),
    ReferenceSignSpec(
        id="sorry",
        target_label="SORRY",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=True,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias="closed_fist",
        notes="Requires closed fist rubbing circularly on chest; collides with shipped closed_fist (STOP).",
    ),
    ReferenceSignSpec(
        id="stop",
        target_label="STOP",
        verdict="static_with_orientation_caveat",
        requires_temporal=False,
        requires_two_hands=False,
        requires_body_context=False,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias="open_palm",
        notes="Flat raised open palm facing outward collides with shipped open_palm->HELLO (and ASL two-handed palm chop is dynamic/2H).",
    ),
    ReferenceSignSpec(
        id="pain",
        target_label="PAIN",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=True,
        requires_body_context=False,
        requires_palm_orientation=False,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires two index fingers alternating/twisting near each other (or body locus).",
    ),
    ReferenceSignSpec(
        id="eat",
        target_label="EAT",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=True,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires flattened-O hand moving repeatedly toward mouth anchor.",
    ),
    ReferenceSignSpec(
        id="drink",
        target_label="DRINK",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=True,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires C-hand tilting toward mouth anchor.",
    ),
    ReferenceSignSpec(
        id="more",
        target_label="MORE",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=True,
        requires_body_context=False,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires both flattened-O hands tapping fingertips together.",
    ),
    ReferenceSignSpec(
        id="bathroom",
        target_label="BATHROOM",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=False,
        requires_palm_orientation=False,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires shaking initialized T-hand (regional variants exist; requires signer verification).",
    ),
    ReferenceSignSpec(
        id="how",
        target_label="HOW",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=True,
        requires_body_context=False,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires two curved hands rotating outward together.",
    ),
    ReferenceSignSpec(
        id="what",
        target_label="WHAT",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=True,
        requires_body_context=False,
        requires_palm_orientation=True,
        requires_signer_verification=True,
        shipped_handshape_alias="open_palm",
        notes="Uses upturned open palms shaking laterally (one- or two-handed variants); collides with open_palm.",
    ),
    ReferenceSignSpec(
        id="where",
        target_label="WHERE",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=False,
        requires_body_context=False,
        requires_palm_orientation=False,
        requires_signer_verification=True,
        shipped_handshape_alias="pointing_index",
        notes="Requires raised index finger oscillating side to side; collides with static pointing_index.",
    ),
    ReferenceSignSpec(
        id="when",
        target_label="WHEN",
        verdict="unsupported_current_pipeline",
        requires_temporal=True,
        requires_two_hands=True,
        requires_body_context=False,
        requires_palm_orientation=False,
        requires_signer_verification=True,
        shipped_handshape_alias=None,
        notes="Requires dominant index finger circling stationary non-dominant index finger.",
    ),
)


def reference_vocabulary_summary() -> dict:
    """Honest engineering summary of current support across the 19 reference targets."""
    items = [spec.to_public() for spec in REFERENCE_VOCABULARY_19]
    return {
        "totalTargets": len(items),
        "feasibleStaticUnambiguous": sum(1 for s in REFERENCE_VOCABULARY_19 if s.verdict == "feasible_static"),
        "staticWithOrientationCaveat": sum(1 for s in REFERENCE_VOCABULARY_19 if s.verdict == "static_with_orientation_caveat"),
        "unsupportedCurrentPipeline": sum(1 for s in REFERENCE_VOCABULARY_19 if s.verdict == "unsupported_current_pipeline"),
        "targets": items,
    }
