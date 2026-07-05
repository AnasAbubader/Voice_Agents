"""Tests for face_id.py's matching logic. These test pure math against
hand-built encodings — no webcam or DeepFace model calls involved, so they
run fast and don't need a camera or internet access."""

import face_id


def test_no_match_when_no_known_faces():
    unknown = [1.0, 0.0, 0.0]
    assert face_id.match_encoding(unknown, known=[]) is None


def test_matches_identical_encoding():
    encoding = [1.0, 0.0, 0.0]
    known = [(1, "Anas", encoding)]

    result = face_id.match_encoding(encoding, known)
    assert result == (1, "Anas")


def test_no_match_when_too_different():
    unknown = [1.0, 0.0, 0.0]
    known = [(1, "Anas", [0.0, 1.0, 0.0])]  # orthogonal vector -> max cosine distance

    assert face_id.match_encoding(unknown, known) is None


def test_picks_closest_of_multiple_known_faces():
    unknown = [1.0, 0.0, 0.0]
    known = [
        (1, "Sara", [0.0, 1.0, 0.0]),   # far
        (2, "Anas", [0.99, 0.01, 0.0]),  # close
    ]

    result = face_id.match_encoding(unknown, known)
    assert result == (2, "Anas")