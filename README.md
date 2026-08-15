# Codec-Based Voice Authentication

A speaker verification and identification system built on **Meta's EnCodec (24 kHz)** neural audio codec. The system converts speech into discrete codec tokens, extracts speaker embeddings using a **semantic / coarse / fine token-stream approach**, and performs authentication using cosine similarity.

Inspired by the Norwood Systems approach:

[Building a Voice Authenticator with EnCodec Tokens](https://huggingface.co/blog/norwooodsystems/building-voice-authenticator-with-codec-tokens?utm_source=chatgpt.com)

## Pipeline

```text
Audio
  ↓
Preprocessing
(Mono / 24 kHz / Silence Trim / Normalize)
  ↓
EnCodec Tokenization
  ↓
Semantic + Coarse + Fine Token Streams
  ↓
Histogram Pooling + Weighted Combination
  ↓
L2-Normalized Speaker Embedding
  ↓
Speaker Centroid
  ↓
Cosine Similarity
  ↓
Accept / Reject
```

## Evaluation

The current evaluation uses a **10 / 5 / 5 split** for each speaker:

```text
20 recordings / speaker
├── 10 Enrollment
├── 5 Development → Threshold Selection
└── 5 Final Test → Final Evaluation
```

Current evaluation results:

| Metric           |     Result |
| ---------------- | ---------: |
| Speakers         |          4 |
| Final FAR        |  **3.33%** |
| Final FRR        |  **5.00%** |
| Final TAR        | **95.00%** |
| Final EER        |  **4.17%** |
| Frozen Threshold | **0.4148** |

The threshold was selected using the development set and then frozen before evaluating the final test set.

## Features

* EnCodec-based speaker embeddings
* 1:1 speaker verification
* 1:N speaker identification
* Speaker centroid enrollment
* Cosine-similarity authentication
* FAR / FRR / TAR / EER evaluation
* Development-based threshold selection
* Level-1 codec-token entropy anti-spoofing heuristic
* Evaluation logs, JSON reports, and visualization

## Project Structure

```text
voice_auth/
│
├── config.py
│   └── Central configuration
│
├── audio_utils.py
│   └── Audio loading and preprocessing
│
├── feature_extractor.py
│   └── EnCodec tokens and speaker embeddings
│
├── anti_spoofing.py
│   └── Token-entropy spoofing heuristic
│
├── enrollment.py
│   └── Speaker profiles / centroids
│
├── verify.py
│   └── Verification and identification
│
├── evaluate.py
│   └── FAR / FRR / TAR / EER evaluation
│
├── main.py
│   └── CLI entry point
│
├── requirements.txt
│
├── data/
│   ├── Speaker-01/
│   ├── Speaker-02/
│   ├── Speaker-03/
│   └── Speaker-04/
│
├── profiles/
│   └── speaker_profiles.pkl
│
└── results/
    ├── evaluation_report.png
    ├── trial_log.json
    ├── summary.json
    ├── evaluation_split.json
    └── selected_threshold.json
```

## Usage

### Enroll

```bash
python main.py enroll
```

### Verify

```bash
python main.py verify --file unknown.wav --speaker Speaker-01 --threshold 0.4148
```

### Identify

```bash
python main.py identify --file unknown.wav --threshold 0.4148
```

### Evaluate

```bash
python main.py evaluate
```

### Anti-Spoofing

```bash
python main.py verify --file unknown.wav --speaker Speaker-01 --threshold 0.4148 --check-spoof
```

> **Note:** The anti-spoofing component is a lightweight heuristic, not a validated liveness detector. This project is a research/prototype implementation and should not be considered production-grade biometric security.
