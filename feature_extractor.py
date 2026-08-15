"""
Steps 3 & 4 of the pipeline: EnCodec -> Codec Tokens -> Feature Extraction.

Feature-extraction strategies are selected via config.FEATURE_MODE:

  "bark_style"
      Uses raw discrete EnCodec codec-token indices via Meta's `encodec`
      package.

      The codec tokens are divided into:
        - semantic stream: codebook 0
        - coarse stream: first N codebooks
        - fine stream: all codebooks

      For each stream, BARK_POOLING controls the pooling method:

        "histogram"
            Recommended. Treats token IDs as categorical values and creates
            a normalized token-frequency histogram for every codebook row.

        "stats"
            Original mean/std/min/max pooling over raw token IDs. Kept for
            comparison, but generally less appropriate for categorical IDs.

      The three pooled streams are scaled by BARK_STREAM_WEIGHTS,
      concatenated, and L2-normalized.

  "quantizer_embedding"
      De-quantizes codec tokens back into continuous per-frame embeddings
      using HuggingFace transformers and pools them over time.

  "token_histogram"
      Creates normalized histograms of codec-token usage per RVQ layer.

Whichever mode is used, the result is a single fixed-length, L2-normalized
speaker feature vector.
"""

import numpy as np
import torch

import config


# ---------------------------------------------------------------------------
# Lazy-loaded model handles
# ---------------------------------------------------------------------------

_BARK_MODEL = None          # Meta encodec package model
_HF_MODEL = None            # HuggingFace EncodecModel
_HF_PROCESSOR = None        # HuggingFace AutoProcessor


# ===========================================================================
# Model Loading
# ===========================================================================

def _load_bark_model():
    """Load Meta's EnCodec 24 kHz model lazily."""
    global _BARK_MODEL

    if _BARK_MODEL is None:
        from encodec import EncodecModel

        print(
            f"[feature_extractor] Loading EnCodec 24kHz @ "
            f"{config.BARK_BANDWIDTH_KBPS}kbps via the 'encodec' package "
            f"(first run downloads the weights)..."
        )

        model = EncodecModel.encodec_model_24khz()

        model.set_target_bandwidth(
            config.BARK_BANDWIDTH_KBPS
        )

        model.eval()

        _BARK_MODEL = model

    return _BARK_MODEL


def _load_hf_model():
    """Load HuggingFace EnCodec model and processor lazily."""
    global _HF_MODEL, _HF_PROCESSOR

    if _HF_MODEL is None:
        from transformers import EncodecModel, AutoProcessor

        print(
            f"[feature_extractor] Loading "
            f"{config.ENCODEC_MODEL_NAME} via 'transformers' "
            f"(first run downloads the weights)..."
        )

        _HF_MODEL = EncodecModel.from_pretrained(
            config.ENCODEC_MODEL_NAME
        )

        _HF_PROCESSOR = AutoProcessor.from_pretrained(
            config.ENCODEC_MODEL_NAME
        )

        _HF_MODEL.to(config.DEVICE)
        _HF_MODEL.eval()

    return _HF_MODEL, _HF_PROCESSOR


# ===========================================================================
# Bark-style Mode
# ===========================================================================

@torch.no_grad()
def encode_tokens_bark(audio: np.ndarray) -> np.ndarray:
    """
    Encode waveform into raw EnCodec codec-token indices.

    Parameters
    ----------
    audio:
        1D float32 numpy array sampled at config.SAMPLE_RATE.

    Returns
    -------
    np.ndarray
        Integer array with shape:

            (num_codebooks, num_frames)
    """
    model = _load_bark_model()

    wav = (
        torch.from_numpy(audio)
        .float()
        .unsqueeze(0)
        .unsqueeze(0)
    )  # [1, 1, T]

    encoded_frames = model.encode(wav)

    codes = torch.cat(
        [frame[0] for frame in encoded_frames],
        dim=-1
    )  # [1, n_q, T]

    return codes.squeeze(0).cpu().numpy()


def _split_streams(codes: np.ndarray):
    """
    Split codec tokens into semantic, coarse and fine streams.

    Parameters
    ----------
    codes:
        Array of shape [n_q, T].

    Returns
    -------
    semantic, coarse, fine:
        Three arrays with shape [rows, T].
    """
    n_coarse = max(
        1,
        min(
            config.BARK_NUM_COARSE_CODEBOOKS,
            codes.shape[0]
        )
    )

    semantic = codes[0:1, :]
    coarse = codes[:n_coarse, :]
    fine = codes

    return semantic, coarse, fine


# ---------------------------------------------------------------------------
# Statistics Pooling
# ---------------------------------------------------------------------------

def _pool_stream_stats(arr: np.ndarray) -> np.ndarray:
    """
    Pool raw codec-token IDs using mean + std + min + max.

    This is the original/literal statistics-based approach.

    Note:
        Codec token IDs are categorical values rather than continuous
        numerical measurements. Therefore, this approach can be less
        meaningful than histogram pooling.

    Parameters
    ----------
    arr:
        Token array with shape [rows, time].

    Returns
    -------
    np.ndarray
        Concatenated statistics vector.
    """
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]

    arr = arr.astype(np.float64)

    return np.concatenate([
        arr.mean(axis=1),
        arr.std(axis=1),
        arr.min(axis=1),
        arr.max(axis=1),
    ])


# ---------------------------------------------------------------------------
# Histogram Pooling
# ---------------------------------------------------------------------------

def _pool_stream_histogram(
    arr: np.ndarray,
    codebook_size: int = None
) -> np.ndarray:
    """
    Create normalized token-frequency histograms per codebook row.

    Codec token IDs are categorical. Instead of calculating numerical
    statistics over token IDs, this method counts how frequently each
    codebook entry occurs.

    Parameters
    ----------
    arr:
        Token array with shape [rows, time].

    codebook_size:
        Number of entries in each codebook. If None,
        config.BARK_CODEBOOK_SIZE is used.

    Returns
    -------
    np.ndarray
        Concatenated normalized histograms.
    """
    if codebook_size is None:
        codebook_size = config.BARK_CODEBOOK_SIZE

    if arr.ndim == 1:
        arr = arr[np.newaxis, :]

    hists = []

    for row in arr:
        row = row.astype(np.int64)

        counts = np.bincount(
            row,
            minlength=codebook_size
        ).astype(np.float64)

        # Ensure the histogram has exactly codebook_size bins.
        if len(counts) > codebook_size:
            counts = counts[:codebook_size]

        total = counts.sum()

        if total > 0:
            counts = counts / total

        hists.append(counts)

    return np.concatenate(hists)


# ---------------------------------------------------------------------------
# Configurable Stream Pooling
# ---------------------------------------------------------------------------

def _pool_stream(arr: np.ndarray) -> np.ndarray:
    """
    Pool a codec-token stream according to config.BARK_POOLING.

    Supported values:

        "histogram"
            Normalized categorical token histogram.

        "stats"
            Mean/std/min/max statistics over raw token IDs.
    """
    if config.BARK_POOLING == "histogram":
        return _pool_stream_histogram(arr)

    elif config.BARK_POOLING == "stats":
        return _pool_stream_stats(arr)

    else:
        raise ValueError(
            f"Unknown BARK_POOLING: {config.BARK_POOLING}. "
            f"Expected 'histogram' or 'stats'."
        )


# ---------------------------------------------------------------------------
# Bark-style Embedding
# ---------------------------------------------------------------------------

def _embed_via_bark_style(codes: np.ndarray) -> np.ndarray:
    """
    Build the Bark-style speaker feature from codec token streams.

    The semantic, coarse and fine streams are pooled independently,
    weighted, and concatenated.
    """
    semantic, coarse, fine = _split_streams(codes)

    w = config.BARK_STREAM_WEIGHTS

    semantic_feat = (
        _pool_stream(semantic)
        * w["semantic"]
    )

    coarse_feat = (
        _pool_stream(coarse)
        * w["coarse"]
    )

    fine_feat = (
        _pool_stream(fine)
        * w["fine"]
    )

    return np.concatenate([
        semantic_feat,
        coarse_feat,
        fine_feat,
    ])


# ===========================================================================
# Quantizer Embedding Mode
# ===========================================================================

def _pool(
    frame_embeddings: np.ndarray,
    mode: str = config.POOLING
) -> np.ndarray:
    """
    Pool continuous frame-level embeddings over time.

    Parameters
    ----------
    frame_embeddings:
        Array with shape [embedding_dim, num_frames].

    mode:
        "mean" or "mean_std".
    """
    mean = frame_embeddings.mean(axis=-1)

    if mode == "mean":
        return mean

    elif mode == "mean_std":
        std = frame_embeddings.std(axis=-1)

        return np.concatenate([
            mean,
            std,
        ])

    else:
        raise ValueError(
            f"Unknown POOLING mode: {mode}"
        )


@torch.no_grad()
def _encode_to_hf_codes(audio: np.ndarray):
    """
    Encode audio into HuggingFace EnCodec code chunks.

    Returns
    -------
    audio_code_chunks:
        List of codec-code tensors.

    model:
        HuggingFace EnCodec model.
    """
    model, processor = _load_hf_model()

    inputs = processor(
        raw_audio=audio,
        sampling_rate=config.SAMPLE_RATE,
        return_tensors="pt"
    )

    input_values = inputs[
        "input_values"
    ].to(config.DEVICE)

    padding_mask = inputs.get("padding_mask")

    if padding_mask is not None:
        padding_mask = padding_mask.to(
            config.DEVICE
        )

    encoder_out = model.encode(
        input_values,
        padding_mask,
        bandwidth=config.ENCODEC_BANDWIDTH
    )

    return list(
        encoder_out.audio_codes
    ), model


def _embed_via_quantizer(
    audio_code_chunks,
    model
) -> np.ndarray:
    """
    De-quantize codec tokens into continuous embeddings and pool them.
    """
    all_frame_embeddings = []

    for chunk_codes in audio_code_chunks:

        # Expected:
        # chunk_codes: [batch, n_q, frame_len]
        #
        # Quantizer decode expects:
        # [n_q, batch, frame_len]
        codes_for_decode = chunk_codes.transpose(
            0,
            1
        )

        embeddings = model.quantizer.decode(
            codes_for_decode
        )  # [batch, dim, frame_len]

        all_frame_embeddings.append(
            embeddings[0]
            .cpu()
            .numpy()
        )

    full_embeddings = np.concatenate(
        all_frame_embeddings,
        axis=-1
    )

    return _pool(
        full_embeddings,
        config.POOLING
    )


# ===========================================================================
# Token Histogram Mode
# ===========================================================================

def _embed_via_token_histogram(
    audio_code_chunks,
    model
) -> np.ndarray:
    """
    Create normalized token histograms for the selected RVQ layers.
    """
    codebook_size = model.config.codebook_size

    n_layers = min(
        config.TOKEN_HISTOGRAM_NUM_LAYERS,
        audio_code_chunks[0].shape[1]
    )

    layer_indices = [
        []
        for _ in range(n_layers)
    ]

    for chunk_codes in audio_code_chunks:

        # chunk_codes:
        # [batch, n_q, frame_len]

        codes_np = (
            chunk_codes[0]
            .cpu()
            .numpy()
        )

        for layer in range(n_layers):
            layer_indices[layer].append(
                codes_np[layer].ravel()
            )

    histograms = []

    for layer in range(n_layers):

        indices = np.concatenate(
            layer_indices[layer]
        )

        counts = np.bincount(
            indices,
            minlength=codebook_size
        ).astype(np.float64)

        total = counts.sum()

        if total > 0:
            counts = counts / total

        histograms.append(counts)

    return np.concatenate(histograms)


# ===========================================================================
# Public Entry Point
# ===========================================================================

@torch.no_grad()
def audio_to_embedding(
    audio: np.ndarray
) -> np.ndarray:
    """
    Full Step 3 + 4 pipeline for a single waveform.

    Parameters
    ----------
    audio:
        1D float32 numpy array sampled at config.SAMPLE_RATE,
        mono.

    Returns
    -------
    np.ndarray
        L2-normalized float32 speaker embedding.
    """

    # -----------------------------------------------------------------------
    # Bark-style codec-token features
    # -----------------------------------------------------------------------
    if config.FEATURE_MODE == "bark_style":

        codes = encode_tokens_bark(audio)

        feat = _embed_via_bark_style(
            codes
        )

    # -----------------------------------------------------------------------
    # Continuous quantizer embeddings
    # -----------------------------------------------------------------------
    elif config.FEATURE_MODE == "quantizer_embedding":

        audio_code_chunks, model = (
            _encode_to_hf_codes(audio)
        )

        feat = _embed_via_quantizer(
            audio_code_chunks,
            model
        )

    # -----------------------------------------------------------------------
    # Generic token histogram
    # -----------------------------------------------------------------------
    elif config.FEATURE_MODE == "token_histogram":

        audio_code_chunks, model = (
            _encode_to_hf_codes(audio)
        )

        feat = _embed_via_token_histogram(
            audio_code_chunks,
            model
        )

    else:
        raise ValueError(
            f"Unknown FEATURE_MODE: "
            f"{config.FEATURE_MODE}"
        )

    # -----------------------------------------------------------------------
    # L2 normalization
    # -----------------------------------------------------------------------
    norm = np.linalg.norm(feat)

    if norm > 0:
        feat = feat / norm

    return feat.astype(np.float32)


# ===========================================================================
# File Convenience Wrapper
# ===========================================================================

def file_to_embedding(
    path: str
) -> np.ndarray:
    """
    Load a WAV file and convert it into a speaker embedding.
    """
    import audio_utils

    audio = audio_utils.load_audio(path)

    return audio_to_embedding(audio)