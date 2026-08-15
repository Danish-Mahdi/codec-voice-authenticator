"""
Audio preprocessing utilities.

Step 2 of the pipeline: Audio preprocessing -> 24 kHz mono.
"""

import os
import glob
import numpy as np
import soundfile as sf
import librosa

import config


class AudioError(Exception):
    """Raised when an audio file can't be loaded/used."""


def load_audio(path: str,
                target_sr: int = config.SAMPLE_RATE,
                mono: bool = config.MONO,
                trim_silence: bool = config.TRIM_SILENCE) -> np.ndarray:
    """
    Load an audio file, convert to mono, resample to target_sr, optionally
    trim leading/trailing silence. Returns a 1D float32 numpy array in [-1, 1].
    """
    if not os.path.isfile(path):
        raise AudioError(f"File not found: {path}")

    try:
        audio, sr = sf.read(path, always_2d=False, dtype="float32")
    except Exception as e:
        raise AudioError(f"Could not read '{path}': {e}")

    # to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # resample
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    # trim silence
    if trim_silence and len(audio) > 0:
        trimmed, _ = librosa.effects.trim(audio, top_db=config.TRIM_TOP_DB)
        if len(trimmed) > 0:
            audio = trimmed

    duration = len(audio) / float(target_sr)
    if duration < config.MIN_DURATION_SEC:
        raise AudioError(
            f"'{path}' is too short after trimming ({duration:.2f}s < "
            f"{config.MIN_DURATION_SEC}s). Use a longer recording."
        )

    # normalize peak to avoid clipping / extremely quiet clips
    peak = np.max(np.abs(audio)) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak * 0.95

    return audio.astype(np.float32)


def list_speaker_wavs(speaker_dir: str) -> list:
    """Return a sorted list of .wav files in a speaker's folder."""
    files = sorted(glob.glob(os.path.join(speaker_dir, "*.wav")))
    return files


def list_speakers(data_dir: str = config.DATA_DIR) -> dict:
    """
    Discover speakers from the dataset directory structure:
        data/<speaker_id>/*.wav
    Returns {speaker_id: [wav_path, ...]}
    """
    speakers = {}
    if not os.path.isdir(data_dir):
        raise AudioError(f"Data directory not found: {data_dir}")

    for entry in sorted(os.listdir(data_dir)):
        speaker_dir = os.path.join(data_dir, entry)
        if os.path.isdir(speaker_dir):
            wavs = list_speaker_wavs(speaker_dir)
            if wavs:
                speakers[entry] = wavs
    return speakers
