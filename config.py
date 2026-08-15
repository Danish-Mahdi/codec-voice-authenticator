"""
Central configuration for the Codec-Based Voice Authentication project.

Edit these values to change behaviour without touching the pipeline code.
"""

import os


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data"
)  # Expected: data/<speaker_id>/*.wav

PROFILES_PATH = os.path.join(
    PROJECT_ROOT,
    "profiles",
    "speaker_profiles.pkl"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

SAMPLE_RATE = 24_000
MONO = True

# Remove leading/trailing silence before feature extraction
TRIM_SILENCE = True

# librosa.effects.trim sensitivity
TRIM_TOP_DB = 25

# Skip recordings shorter than this duration
MIN_DURATION_SEC = 0.4


# ---------------------------------------------------------------------------
# EnCodec Model
# ---------------------------------------------------------------------------

ENCODEC_MODEL_NAME = "facebook/encodec_24khz"

# EnCodec bandwidth in kbps
# 6.0 kbps is used for the Bark-style codec-token approach
ENCODEC_BANDWIDTH = 6.0

# Set to "cuda" if you want to use GPU
DEVICE = "cpu"


# ---------------------------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------------------------

# Main feature extraction method
#
# bark_style:
#   Uses discrete EnCodec codec-token indices.
#   The token streams are divided into:
#
#       Semantic -> codebook 0
#       Coarse   -> first 2 codebooks
#       Fine     -> all codebooks
#
#   Histogram pooling is used for each stream.
#
FEATURE_MODE = "bark_style"


# ---------------------------------------------------------------------------
# Bark-Style Codec Token Settings
# ---------------------------------------------------------------------------

# EnCodec bandwidth used by the Bark-style pipeline
BARK_BANDWIDTH_KBPS = 6.0

# Number of codebooks used for the coarse representation
#
# Codebook 0     -> semantic
# Codebooks 0-1  -> coarse
# All codebooks  -> fine
#
BARK_NUM_COARSE_CODEBOOKS = 2


# Relative weights of the three token streams
BARK_STREAM_WEIGHTS = {
    "semantic": 0.25,
    "coarse": 0.50,
    "fine": 0.25,
}


# IMPORTANT:
# Use histogram pooling for the Bark-style representation.
BARK_POOLING = "histogram"


# EnCodec 24 kHz codebook vocabulary size
BARK_CODEBOOK_SIZE = 1024


# ---------------------------------------------------------------------------
# Token Histogram Settings
# ---------------------------------------------------------------------------

# Number of RVQ layers/codebooks included in histogram features.
#
# 2 layers × 1024 entries = 2048 histogram dimensions
#
TOKEN_HISTOGRAM_NUM_LAYERS = 2


# ---------------------------------------------------------------------------
# Alternative Feature Settings
# ---------------------------------------------------------------------------
#
# These are only used if FEATURE_MODE is changed to:
#
#     "quantizer_embedding"
#
# They do NOT affect the current bark_style + histogram configuration.
#

POOLING = "mean_std"


# ---------------------------------------------------------------------------
# Enrollment / Verification
# ---------------------------------------------------------------------------

# Initial threshold only.
#
# IMPORTANT:
# Do NOT assume this is the final optimal threshold.
# Run:
#
#     python main.py evaluate
#
# Then use the EER-based threshold reported by your evaluation.
#
# DEFAULT_THRESHOLD = 0.82
DEFAULT_THRESHOLD = 0.431


# Number of recordings used to create each speaker profile.
#
# If each speaker has 20 recordings:
#
#     15 recordings -> enrollment
#      5 recordings -> evaluation
#
ENROLL_UTTERANCES_PER_SPEAKER = 15


# ---------------------------------------------------------------------------
# Anti-Spoofing
# ---------------------------------------------------------------------------

# Number of bins used for codec-token entropy calculation
SPOOF_ENTROPY_BINS = 64

# Minimum spoof/liveness score
#
# This is a heuristic and should be calibrated against
# real and synthetic/generated speech.
SPOOF_SCORE_MIN = 0.5


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

# Number of threshold values tested during FAR/FRR/EER calculation.
#
# Higher value = finer threshold search.
EER_THRESHOLD_GRID = 2001