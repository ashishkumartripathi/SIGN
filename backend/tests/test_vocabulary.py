from __future__ import annotations

import pytest

from app.vocabulary import (
    MOTION_LETTERS,
    VOCABULARY,
    VocabularyError,
    build_mapping,
    canonical_key,
    public_vocabulary,
    with_support,
)

LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LEGACY_30 = ("A", "A_aug") + tuple("BCDEFGHIJKLMNOPQRSTUVWXYZ") + ("del", "nothing", "space")


def test_semantic_vocabulary_is_fixed_at_29_gestures():
    assert len(VOCABULARY) == 29
    letters = [g for g in VOCABULARY.values() if g.kind == "letter"]
    assert len(letters) == 26
    assert {g.label for g in letters} == set(LETTERS)
    # A gesture must never map to two different meanings.
    meanings = [g.meaning for g in VOCABULARY.values()]
    assert len(meanings) == len(set(meanings))


def test_mapping_covers_a_26_class_model():
    mapping = build_mapping(LETTERS)
    assert len(mapping) == 26
    assert mapping["A"] == "letter_a"
    assert mapping["Z"] == "letter_z"
    # Controls are not recognised by a letters-only model.
    assert "space" not in mapping.values()


def test_mapping_folds_duplicate_augmentation_directories():
    mapping = build_mapping(LEGACY_30)
    assert mapping["A"] == mapping["A_aug"] == "letter_a"
    assert mapping["nothing"] == "nothing"
    assert mapping["space"] == "space"


def test_canonical_key_strips_augmentation_suffixes():
    assert canonical_key("A_aug") == "a"
    assert canonical_key("b_AUG") == "b"
    assert canonical_key(" space ") == "space"


def test_unmappable_class_fails_loudly():
    # Silently skipping would shift every subsequent letter.
    with pytest.raises(VocabularyError):
        build_mapping(("A", "banana", "B"))


def test_empty_class_list_is_rejected():
    with pytest.raises(VocabularyError):
        build_mapping(())


def test_support_flags_reflect_the_model():
    annotated = with_support(build_mapping(LETTERS))
    assert annotated["letter_a"].raw_classes == ("A",)
    assert annotated["space"].raw_classes == ()
    assert annotated["nothing"].raw_classes == ()


def test_public_vocabulary_reports_unsupported_controls_honestly():
    items = public_vocabulary(build_mapping(LETTERS))
    assert len(items) == 29
    assert [i["label"] for i in items[:26]] == list(LETTERS)
    assert [i["label"] for i in items[26:]] == ["space", "del", "nothing"]

    letters = [i for i in items if i["kind"] == "letter"]
    controls = [i for i in items if i["kind"] != "letter"]
    assert all(i["modelSupport"]["supported"] for i in letters)
    assert not any(i["modelSupport"]["supported"] for i in controls)
    # Provenance is never invented for an artefact that recorded none.
    for item in items:
        assert item["modelSupport"]["trainSamples"] is None
        assert item["modelSupport"]["trainSamplesKnown"] is False


def test_motion_letters_are_flagged_low_reliability():
    assert MOTION_LETTERS == {"j", "z"}
    for letter in ("J", "Z"):
        gesture = VOCABULARY[f"letter_{letter.lower()}"]
        assert "motion" in gesture.limitations.lower()
        assert "low-reliability" in gesture.tags
