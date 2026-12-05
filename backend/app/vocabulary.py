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
