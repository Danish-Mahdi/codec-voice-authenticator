"""
Steps 6 & 7 of the pipeline: Verification (cosine similarity) and
Authentication (threshold decision).
"""

import numpy as np

import config
import audio_utils
import feature_extractor as fe


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Both vectors are expected to already be L2-normalized, but we
    normalize again defensively so this function is safe to reuse anywhere."""
    a_norm = a / (np.linalg.norm(a) + 1e-12)
    b_norm = b / (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a_norm, b_norm))


def verify(wav_path: str,
           claimed_speaker_id: str,
           profiles: dict,
           threshold: float = config.DEFAULT_THRESHOLD) -> dict:
    """
    1:1 verification -- "is this recording really <claimed_speaker_id>?"
    Returns a result dict with the similarity score and ACCEPT/REJECT decision.
    """
    if claimed_speaker_id not in profiles:
        raise KeyError(
            f"'{claimed_speaker_id}' is not enrolled. "
            f"Known speakers: {list(profiles.keys())}"
        )

    audio = audio_utils.load_audio(wav_path)
    query_embedding = fe.audio_to_embedding(audio)
    centroid = profiles[claimed_speaker_id]["centroid"]

    score = cosine_similarity(query_embedding, centroid)
    decision = "ACCEPT" if score >= threshold else "REJECT"

    return {
        "file": wav_path,
        "claimed_speaker": claimed_speaker_id,
        "score": score,
        "threshold": threshold,
        "decision": decision,
    }


def identify(wav_path: str,
             profiles: dict,
             threshold: float = config.DEFAULT_THRESHOLD) -> dict:
    """
    1:N identification -- "who is speaking, if anyone enrolled?"
    Scores the query against every enrolled speaker and returns the best match.
    If the best score is below threshold, the speaker is reported as unknown.
    """
    if not profiles:
        raise ValueError("No enrolled speakers. Run enrollment first.")

    audio = audio_utils.load_audio(wav_path)
    query_embedding = fe.audio_to_embedding(audio)

    scores = {
        speaker_id: cosine_similarity(query_embedding, profile["centroid"])
        for speaker_id, profile in profiles.items()
    }
    best_speaker = max(scores, key=scores.get)
    best_score = scores[best_speaker]
    accepted = best_score >= threshold

    return {
        "file": wav_path,
        "scores": scores,
        "best_match": best_speaker if accepted else None,
        "best_score": best_score,
        "threshold": threshold,
        "decision": "ACCEPT" if accepted else "REJECT (unknown speaker)",
    }
