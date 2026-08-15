"""
Level 1 anti-spoofing guard (from the blog's "Token entropy" section):
https://huggingface.co/blog/norwooodsystems/building-voice-authenticator-with-codec-tokens

AI-generated speech *tends* to produce smoother, more regular codec-token
distributions than real recordings. This computes a normalized entropy score
over the fine (all-codebook) token stream; real speech tends to score higher.

IMPORTANT: this is a lightweight, no-training heuristic, not a validated
liveness detector. A low score is a signal worth a second look, not proof of
spoofing -- very clean/quiet audio can also score low. For anything
security-critical, pair this with challenge-response (ask the speaker to say
a random phrase, verify via ASR) and/or a trained real-vs-synthetic
classifier, per the blog's Level 2/3 guards.
"""

import numpy as np
from scipy.stats import entropy

import config
import audio_utils
import feature_extractor as fe


def spoof_score(fine_tokens: np.ndarray, bins: int = config.SPOOF_ENTROPY_BINS) -> float:
    """
    fine_tokens: [num_codebooks, T] integer codec token indices (e.g. the
    'fine' stream from feature_extractor.encode_tokens_bark).
    Returns a normalized entropy score in [0, 1]. Lower = more suspicious.
    """
    entropies = []
    for row in fine_tokens:
        hist, _ = np.histogram(row, bins=bins, range=(0, 1023), density=True)
        hist = hist + 1e-9
        entropies.append(entropy(hist, base=2))
    normalised = float(np.mean(entropies)) / np.log2(bins)
    return float(normalised)


def check_file(wav_path: str, min_score: float = config.SPOOF_SCORE_MIN) -> dict:
    """Convenience wrapper: load a wav, compute its token-entropy spoof score,
    and flag it if it's below `min_score`."""
    audio = audio_utils.load_audio(wav_path)
    codes = fe.encode_tokens_bark(audio)   # [n_q, T] -- always uses the encodec backend
    score = spoof_score(codes)
    return {
        "file": wav_path,
        "spoof_score": round(score, 4),
        "min_score": min_score,
        "flag": "LOW_ENTROPY_SUSPICIOUS" if score < min_score else "OK",
        "note": ("Heuristic only. Calibrate min_score on real vs. synthetic "
                 "samples from your own use case before relying on this for "
                 "security-critical decisions."),
    }
