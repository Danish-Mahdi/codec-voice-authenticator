"""
Steps 5 of the pipeline: Enrollment -> speaker centroids.

For each speaker we embed several enrollment utterances and average them
into a single "speaker centroid" vector, which becomes that speaker's
saved voice profile.
"""

import os
import pickle
import numpy as np

import config
import audio_utils
import feature_extractor as fe


def embed_files(wav_paths: list) -> np.ndarray:
    """Embed a list of wav files. Returns array shape (n_valid, dim).
    Files that fail to load/embed (too short, corrupt, etc.) are skipped
    with a warning rather than crashing the whole run.
    """
    embeddings = []
    for path in wav_paths:
        try:
            audio = audio_utils.load_audio(path)
            emb = fe.audio_to_embedding(audio)
            embeddings.append(emb)
        except audio_utils.AudioError as e:
            print(f"  [skip] {path}: {e}")
    if not embeddings:
        raise ValueError(f"No usable audio among: {wav_paths}")
    return np.stack(embeddings, axis=0)


def compute_centroid(embeddings: np.ndarray) -> np.ndarray:
    """Average a set of embeddings and re-normalize -> speaker centroid."""
    centroid = embeddings.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm > 0:
        centroid = centroid / norm
    return centroid.astype(np.float32)


def enroll_speaker(speaker_id: str, wav_paths: list) -> dict:
    """Enroll a single speaker from a list of wav files.
    Returns a profile dict: {"centroid": ..., "n_utterances": ..., "files": [...]}
    """
    print(f"Enrolling '{speaker_id}' from {len(wav_paths)} file(s)...")
    embeddings = embed_files(wav_paths)
    centroid = compute_centroid(embeddings)
    return {
        "speaker_id": speaker_id,
        "centroid": centroid,
        "n_utterances": embeddings.shape[0],
        "files": wav_paths,
    }


def enroll_all_speakers(data_dir: str = config.DATA_DIR,
                         n_enroll: int = config.ENROLL_UTTERANCES_PER_SPEAKER) -> dict:
    """
    Discover speakers under data_dir (data/<speaker_id>/*.wav), enroll each
    one using the first `n_enroll` files, and return {speaker_id: profile}.
    The remaining files per speaker are left untouched for evaluation/testing.
    """
    speakers = audio_utils.list_speakers(data_dir)
    if not speakers:
        raise ValueError(
            f"No speakers found under '{data_dir}'. Expected structure: "
            f"{data_dir}/<speaker_id>/*.wav"
        )

    profiles = {}
    for speaker_id, wavs in speakers.items():
        enroll_files = wavs[:n_enroll]
        if len(enroll_files) == 0:
            print(f"[warn] '{speaker_id}' has no wav files, skipping.")
            continue
        profiles[speaker_id] = enroll_speaker(speaker_id, enroll_files)

    return profiles


def save_profiles(profiles: dict, path: str = config.PROFILES_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(profiles, f)
    print(f"Saved {len(profiles)} speaker profile(s) -> {path}")


def load_profiles(path: str = config.PROFILES_PATH) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No profiles found at '{path}'. Run enrollment first: "
            f"python main.py enroll"
        )
    with open(path, "rb") as f:
        return pickle.load(f)
