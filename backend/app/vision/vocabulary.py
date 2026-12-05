"""Formally documented static hand-gesture vocabularies for SignScribe."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GestureDefinition:
    """Canonical specification for a supported static hand gesture."""

    gesture_id: str
    display_name: str
    meaning: str
    text_token: str
    action: str  # "append_word", "append_char", "space", "delete"
    mode: str  # "landmark_core" or "asl_cnn"
    hand_configuration: str
    training_sample_count: str
    model_support: str
    limitations: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


LANDMARK_CORE_VOCABULARY: tuple[GestureDefinition, ...] = (
    GestureDefinition(
        gesture_id="open_palm",
        display_name="Open Palm",
        meaning="HELLO",
        text_token="HELLO",
        action="append_word",
        mode="landmark_core",
        hand_configuration="All five digits extended and comfortably spread, palm facing camera.",
        training_sample_count="Rule-calibrated anatomical geometry (0 external training images required)",
        model_support="landmark_core (MediaPipe 21-landmark normalizer)",
        limitations="Requires fingers to be visibly separated; closely pressed fingers may appear uncertain.",
    ),
    GestureDefinition(
        gesture_id="closed_fist",
        display_name="Closed Fist",
        meaning="STOP",
        text_token="STOP",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Index, middle, ring, and pinky curled firmly into palm; thumb tucked across front or side.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Extreme side-on angles that hide curled fingertips reduce landmark confidence.",
    ),
    GestureDefinition(
        gesture_id="thumbs_up",
        display_name="Thumbs Up",
        meaning="YES",
        text_token="YES",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Thumb extended upward above wrist; index, middle, ring, and pinky curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Orientation-dependent: thumb must point clearly upward relative to the image vertical axis.",
    ),
    GestureDefinition(
        gesture_id="thumbs_down",
        display_name="Thumbs Down",
        meaning="NO",
        text_token="NO",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Thumb extended downward below wrist; index, middle, ring, and pinky curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Orientation-dependent: thumb must point clearly downward relative to the image vertical axis.",
    ),
    GestureDefinition(
        gesture_id="ok_sign",
        display_name="OK Sign",
        meaning="OK",
        text_token="OK",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Thumb tip and index tip pinched into a closed ring; middle, ring, and pinky extended.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Requires a clear visible pinch gap or tip contact between thumb and index finger.",
    ),
    GestureDefinition(
        gesture_id="peace_sign",
        display_name="Peace / Two",
        meaning="PEACE",
        text_token="PEACE",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Index and middle fingers extended in a V shape; thumb, ring, and pinky curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Keeping index and middle glued tightly together reduces separation confidence.",
    ),
    GestureDefinition(
        gesture_id="pointing_index",
        display_name="Pointing Index",
        meaning="ATTENTION",
        text_token="ATTENTION",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Index finger extended; thumb, middle, ring, and pinky curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Pointing straight into the camera lens foreshortens the index finger.",
    ),
    GestureDefinition(
        gesture_id="three_fingers",
        display_name="Three Fingers",
        meaning="THREE",
        text_token="THREE",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Index, middle, and ring fingers extended; thumb and pinky curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Distinguished from OK Sign by thumb-index separation and curled thumb.",
    ),
    GestureDefinition(
        gesture_id="four_fingers",
        display_name="Four Fingers",
        meaning="FOUR",
        text_token="FOUR",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Index, middle, ring, and pinky extended; thumb folded inward across palm.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Thumb must be clearly tucked across the palm to distinguish from Open Palm.",
    ),
    GestureDefinition(
        gesture_id="i_love_you",
        display_name="ILY Sign",
        meaning="I LOVE YOU",
        text_token="I LOVE YOU",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Thumb, index, and pinky extended; middle and ring fingers curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Middle and ring fingers must remain visibly curled.",
    ),
    GestureDefinition(
        gesture_id="call_me",
        display_name="Call / Shaka",
        meaning="CALL",
        text_token="CALL",
        action="append_word",
        mode="landmark_core",
        hand_configuration="Thumb and pinky extended outward; index, middle, and ring curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Pinky flexion can resemble a closed fist if partially bent.",
    ),
    GestureDefinition(
        gesture_id="l_sign",
        display_name="L Shape",
        meaning="SPACE",
        text_token=" ",
        action="space",
        mode="landmark_core",
        hand_configuration="Thumb and index finger extended roughly perpendicular; middle, ring, and pinky curled.",
        training_sample_count="Rule-calibrated anatomical geometry",
        model_support="landmark_core",
        limitations="Acts as a deliberate word-separator token when composing phrases.",
    ),
)


def _build_asl_cnn_vocabulary() -> tuple[GestureDefinition, ...]:
    items: list[GestureDefinition] = []
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        extra_note = (
            "Static fingerspelling letter. Note: standard J and Z in ASL involve motion; this static model classifies canonical resting frames only."
            if ch in {"J", "Z"}
            else "Static ASL fingerspelling letter."
        )
        items.append(
            GestureDefinition(
                gesture_id=ch,
                display_name=f"ASL Letter {ch}",
                meaning=ch,
                text_token=ch,
                action="append_char",
                mode="asl_cnn",
                hand_configuration=f"Standard American Sign Language fingerspelling handshape for '{ch}'.",
                training_sample_count="Upstream Keras CNN (dataset provenance not published in source repo)",
                model_support="asl_cnn (MediaPipe ROI crop + legacy Keras CNN)",
                limitations=extra_note,
            )
        )
    items.append(
        GestureDefinition(
            gesture_id="space",
            display_name="ASL Space",
            meaning="SPACE",
            text_token=" ",
            action="space",
            mode="asl_cnn",
            hand_configuration="Open flat hand shape used in upstream ASL alphabet dataset for word spacing.",
            training_sample_count="Upstream Keras CNN",
            model_support="asl_cnn",
            limitations="May compete with visually similar flat handshapes depending on lighting.",
        )
    )
    items.append(
        GestureDefinition(
            gesture_id="del",
            display_name="ASL Delete",
            meaning="DELETE",
            text_token="",
            action="delete",
            mode="asl_cnn",
            hand_configuration="Delete control handshape from upstream ASL alphabet dataset.",
            training_sample_count="Upstream Keras CNN",
            model_support="asl_cnn",
            limitations="Removes the last character in the composer after temporal confirmation.",
        )
    )
    return tuple(items)


ASL_CNN_VOCABULARY: tuple[GestureDefinition, ...] = _build_asl_cnn_vocabulary()

LANDMARK_CORE_MAP: dict[str, GestureDefinition] = {
    g.gesture_id: g for g in LANDMARK_CORE_VOCABULARY
}
ASL_CNN_MAP: dict[str, GestureDefinition] = {
    g.gesture_id: g for g in ASL_CNN_VOCABULARY
}
