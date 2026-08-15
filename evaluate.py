# """
# Step 8 of the pipeline: Evaluation.

#     - Genuine trials  : test utterance vs. the TRUE speaker's profile
#     - Impostor trials  : test utterance vs. every OTHER speaker's profile
#     - FAR (False Accept Rate)  : fraction of impostor trials wrongly accepted
#     - FRR (False Reject Rate)  : fraction of genuine trials wrongly rejected
#     - EER (Equal Error Rate)   : operating point where FAR == FRR

# Speakers are split per-speaker into enrollment files (first N) and test
# files (the rest), so evaluation never scores a file against a profile that
# was built from that same file.
# """

# import os
# import json
# import numpy as np

# import config
# import audio_utils
# import enrollment
# import verify as verify_mod


# def build_profiles_and_test_set(data_dir: str = config.DATA_DIR,
#                                  n_enroll: int = config.ENROLL_UTTERANCES_PER_SPEAKER):
#     """
#     Returns:
#         profiles: {speaker_id: profile_dict}   (built from the first n_enroll files)
#         test_set: {speaker_id: [wav_path, ...]} (the remaining files)
#     """
#     speakers = audio_utils.list_speakers(data_dir)
#     if len(speakers) < 2:
#         raise ValueError(
#             "Evaluation needs at least 2 enrolled speakers to run impostor "
#             f"trials. Found: {list(speakers.keys())}"
#         )

#     profiles = {}
#     test_set = {}
#     for speaker_id, wavs in speakers.items():
#         enroll_files = wavs[:n_enroll]
#         test_files = wavs[n_enroll:]
#         if not enroll_files:
#             print(f"[warn] '{speaker_id}' has no files for enrollment, skipping.")
#             continue
#         if not test_files:
#             print(f"[warn] '{speaker_id}' has no leftover files for testing "
#                   f"(all {len(wavs)} used for enrollment). Add more recordings "
#                   f"or lower ENROLL_UTTERANCES_PER_SPEAKER in config.py.")
#         profiles[speaker_id] = enrollment.enroll_speaker(speaker_id, enroll_files)
#         test_set[speaker_id] = test_files

#     return profiles, test_set


# def collect_trial_scores(profiles: dict, test_set: dict):
#     """
#     Runs every test utterance against every enrolled speaker's profile and
#     buckets the resulting cosine-similarity scores into genuine vs impostor.
#     """
#     genuine_scores = []
#     impostor_scores = []
#     trial_log = []

#     for true_speaker, files in test_set.items():
#         for path in files:
#             try:
#                 audio = audio_utils.load_audio(path)
#             except audio_utils.AudioError as e:
#                 print(f"  [skip] {path}: {e}")
#                 continue

#             import feature_extractor as fe
#             query_embedding = fe.audio_to_embedding(audio)

#             for claimed_speaker, profile in profiles.items():
#                 score = verify_mod.cosine_similarity(query_embedding, profile["centroid"])
#                 is_genuine = (claimed_speaker == true_speaker)
#                 (genuine_scores if is_genuine else impostor_scores).append(score)
#                 trial_log.append({
#                     "file": path,
#                     "true_speaker": true_speaker,
#                     "claimed_speaker": claimed_speaker,
#                     "score": score,
#                     "genuine": is_genuine,
#                 })

#     return np.array(genuine_scores), np.array(impostor_scores), trial_log


# def compute_far_frr(genuine_scores: np.ndarray,
#                      impostor_scores: np.ndarray,
#                      thresholds: np.ndarray):
#     far = np.array([np.mean(impostor_scores >= t) if len(impostor_scores) else 0.0
#                      for t in thresholds])
#     frr = np.array([np.mean(genuine_scores < t) if len(genuine_scores) else 0.0
#                      for t in thresholds])
#     return far, frr


# def compute_eer(genuine_scores: np.ndarray, impostor_scores: np.ndarray,
#                  n_points: int = config.EER_THRESHOLD_GRID):
#     """
#     Sweeps cosine-similarity thresholds over [-1, 1] and returns the point
#     where FAR and FRR cross (the Equal Error Rate).
#     """
#     thresholds = np.linspace(-1.0, 1.0, n_points)
#     far, frr = compute_far_frr(genuine_scores, impostor_scores, thresholds)

#     diff = np.abs(far - frr)
#     idx = int(np.argmin(diff))
#     eer = float((far[idx] + frr[idx]) / 2.0)
#     eer_threshold = float(thresholds[idx])

#     return {
#         "eer": eer,
#         "eer_threshold": eer_threshold,
#         "thresholds": thresholds,
#         "far": far,
#         "frr": frr,
#     }


# def plot_results(genuine_scores, impostor_scores, eer_result, out_path):
#     import matplotlib
#     matplotlib.use("Agg")
#     import matplotlib.pyplot as plt

#     fig, axes = plt.subplots(1, 2, figsize=(12, 5))

#     # --- Score distributions ---
#     ax = axes[0]
#     bins = np.linspace(-1, 1, 60)
#     ax.hist(impostor_scores, bins=bins, alpha=0.6, label="Impostor", color="#e74c3c")
#     ax.hist(genuine_scores, bins=bins, alpha=0.6, label="Genuine", color="#2ecc71")
#     ax.axvline(eer_result["eer_threshold"], color="black", linestyle="--",
#                label=f"EER threshold = {eer_result['eer_threshold']:.3f}")
#     ax.set_xlabel("Cosine similarity")
#     ax.set_ylabel("Count")
#     ax.set_title("Genuine vs. Impostor score distributions")
#     ax.legend()

#     # --- FAR / FRR curves ---
#     ax = axes[1]
#     ax.plot(eer_result["thresholds"], eer_result["far"], label="FAR", color="#e74c3c")
#     ax.plot(eer_result["thresholds"], eer_result["frr"], label="FRR", color="#2ecc71")
#     ax.axvline(eer_result["eer_threshold"], color="black", linestyle="--")
#     ax.axhline(eer_result["eer"], color="gray", linestyle=":",
#                label=f"EER = {eer_result['eer']*100:.2f}%")
#     ax.set_xlabel("Threshold")
#     ax.set_ylabel("Rate")
#     ax.set_title("FAR / FRR vs. threshold")
#     ax.legend()

#     fig.tight_layout()
#     fig.savefig(out_path, dpi=150)
#     plt.close(fig)


# def run_full_evaluation(data_dir: str = config.DATA_DIR,
#                          n_enroll: int = config.ENROLL_UTTERANCES_PER_SPEAKER,
#                          results_dir: str = config.RESULTS_DIR):
#     os.makedirs(results_dir, exist_ok=True)

#     print("Building profiles from enrollment split and gathering test files...")
#     profiles, test_set = build_profiles_and_test_set(data_dir, n_enroll)

#     print("Scoring genuine + impostor trials...")
#     genuine_scores, impostor_scores, trial_log = collect_trial_scores(profiles, test_set)

#     if len(genuine_scores) == 0 or len(impostor_scores) == 0:
#         raise ValueError(
#             "Not enough test data to evaluate. Make sure each speaker folder "
#             "has more .wav files than ENROLL_UTTERANCES_PER_SPEAKER, and "
#             "that there are at least 2 speakers."
#         )

#     eer_result = compute_eer(genuine_scores, impostor_scores)

#     summary = {
#         "n_speakers": len(profiles),
#         "n_genuine_trials": int(len(genuine_scores)),
#         "n_impostor_trials": int(len(impostor_scores)),
#         "genuine_score_mean": float(np.mean(genuine_scores)),
#         "genuine_score_std": float(np.std(genuine_scores)),
#         "impostor_score_mean": float(np.mean(impostor_scores)),
#         "impostor_score_std": float(np.std(impostor_scores)),
#         "eer_percent": eer_result["eer"] * 100.0,
#         "eer_threshold": eer_result["eer_threshold"],
#         "far_at_default_threshold": float(
#             np.mean(impostor_scores >= config.DEFAULT_THRESHOLD)
#         ),
#         "frr_at_default_threshold": float(
#             np.mean(genuine_scores < config.DEFAULT_THRESHOLD)
#         ),
#         "default_threshold": config.DEFAULT_THRESHOLD,
#     }

#     # Save artifacts
#     with open(os.path.join(results_dir, "trial_log.json"), "w") as f:
#         json.dump(trial_log, f, indent=2)
#     with open(os.path.join(results_dir, "summary.json"), "w") as f:
#         json.dump(summary, f, indent=2)

#     plot_path = os.path.join(results_dir, "evaluation_report.png")
#     try:
#         plot_results(genuine_scores, impostor_scores, eer_result, plot_path)
#     except Exception as e:
#         print(f"[warn] Could not generate plot ({e}). Continuing without it.")
#         plot_path = None

#     print("\n===== EVALUATION SUMMARY =====")
#     for k, v in summary.items():
#         print(f"{k:28s}: {v}")
#     if plot_path:
#         print(f"\nPlot saved to: {plot_path}")
#     print(f"Full trial log: {os.path.join(results_dir, 'trial_log.json')}")
#     print(f"Summary JSON:   {os.path.join(results_dir, 'summary.json')}")

#     return summary, eer_result, profiles











"""
Step 8: Proper Voice Authentication Evaluation

Dataset split per speaker:

    20 recordings
        |
        +---- 10 Enrollment
        |
        +---- 5 Development
        |       |
        |       +---- threshold selection
        |
        +---- 5 Final Test
                |
                +---- FINAL FAR / FRR / EER

IMPORTANT:

The development set is used ONLY to select the authentication threshold.

The final test set is completely unseen during threshold selection.

This provides a more proper biometric evaluation protocol.
"""

import os
import json
import numpy as np

import config
import audio_utils
import enrollment
import verify as verify_mod


# ============================================================================
# CONFIGURATION
# ============================================================================

# With 20 recordings per speaker:
#
# 10 -> enrollment
# 5  -> development
# 5  -> final test

N_ENROLL = 10
N_DEVELOPMENT = 5
N_FINAL_TEST = 5


# FAR constraints used for threshold selection.
#
# The primary operating point will be FAR <= 1%.

TARGET_FAR = 0.01


# ============================================================================
# DATA SPLITTING
# ============================================================================

def build_evaluation_sets(
    data_dir: str = config.DATA_DIR,
):
    """
    Split each speaker's recordings into:

        enrollment
        development
        final test

    Expected:

        20 recordings per speaker

    Split:

        10 enrollment
        5 development
        5 final test

    Returns:

        splits = {
            speaker_id: {
                "enrollment": [...],
                "development": [...],
                "test": [...]
            }
        }
    """

    speakers = audio_utils.list_speakers(data_dir)

    if len(speakers) < 2:
        raise ValueError(
            "Evaluation requires at least 2 speakers. "
            f"Found: {list(speakers.keys())}"
        )

    splits = {}

    for speaker_id, wavs in speakers.items():

        wavs = sorted(wavs)

        total = len(wavs)

        required = (
            N_ENROLL
            + N_DEVELOPMENT
            + N_FINAL_TEST
        )

        if total < required:

            raise ValueError(
                f"Speaker '{speaker_id}' has only {total} recordings. "
                f"At least {required} recordings are required "
                f"({N_ENROLL} enrollment + "
                f"{N_DEVELOPMENT} development + "
                f"{N_FINAL_TEST} final test)."
            )

        enrollment_files = wavs[
            :N_ENROLL
        ]

        development_files = wavs[
            N_ENROLL:
            N_ENROLL + N_DEVELOPMENT
        ]

        test_files = wavs[
            N_ENROLL + N_DEVELOPMENT:
            N_ENROLL + N_DEVELOPMENT + N_FINAL_TEST
        ]

        splits[speaker_id] = {
            "enrollment": enrollment_files,
            "development": development_files,
            "test": test_files,
        }

        print(
            f"[split] {speaker_id}: "
            f"{len(enrollment_files)} enrollment / "
            f"{len(development_files)} development / "
            f"{len(test_files)} final test"
        )

    return splits


# ============================================================================
# BUILD SPEAKER PROFILES
# ============================================================================

def build_profiles(
    splits: dict
):
    """
    Build speaker profiles using ONLY enrollment recordings.
    """

    profiles = {}

    print(
        "\n===== BUILDING SPEAKER PROFILES ====="
    )

    for speaker_id, data in splits.items():

        enrollment_files = data["enrollment"]

        print(
            f"Enrolling '{speaker_id}' from "
            f"{len(enrollment_files)} file(s)..."
        )

        profiles[speaker_id] = enrollment.enroll_speaker(
            speaker_id,
            enrollment_files
        )

    return profiles


# ============================================================================
# SCORE A SET
# ============================================================================

def collect_trial_scores(
    profiles: dict,
    file_set: dict,
    set_name: str,
):
    """
    Score a development or final-test set.

    Each query recording is compared against EVERY speaker profile.

    Returns:

        genuine_scores
        impostor_scores
        trial_log
    """

    genuine_scores = []
    impostor_scores = []
    trial_log = []

    import feature_extractor as fe

    print(
        f"\n===== SCORING {set_name.upper()} SET ====="
    )

    for true_speaker, files in file_set.items():

        for path in files:

            print(
                f"[{set_name}] "
                f"{true_speaker} / "
                f"{os.path.basename(path)}"
            )

            try:

                audio = audio_utils.load_audio(path)

            except audio_utils.AudioError as e:

                print(
                    f"  [skip] {path}: {e}"
                )

                continue

            # ------------------------------------------------------------
            # Generate query embedding
            # ------------------------------------------------------------

            query_embedding = fe.audio_to_embedding(
                audio
            )

            # ------------------------------------------------------------
            # Compare against every profile
            # ------------------------------------------------------------

            for claimed_speaker, profile in profiles.items():

                score = verify_mod.cosine_similarity(
                    query_embedding,
                    profile["centroid"]
                )

                is_genuine = (
                    claimed_speaker == true_speaker
                )

                record = {
                    "set": set_name,
                    "file": path,
                    "true_speaker": true_speaker,
                    "claimed_speaker": claimed_speaker,
                    "score": float(score),
                    "genuine": bool(is_genuine),
                }

                trial_log.append(record)

                if is_genuine:

                    genuine_scores.append(score)

                else:

                    impostor_scores.append(score)

    return (
        np.array(
            genuine_scores,
            dtype=np.float64
        ),
        np.array(
            impostor_scores,
            dtype=np.float64
        ),
        trial_log
    )


# ============================================================================
# FAR / FRR
# ============================================================================

def compute_far_frr(
    genuine_scores,
    impostor_scores,
    thresholds,
):
    """
    Calculate FAR and FRR for each threshold.
    """

    far = np.array([
        np.mean(
            impostor_scores >= threshold
        )
        if len(impostor_scores)
        else 0.0

        for threshold in thresholds
    ])

    frr = np.array([
        np.mean(
            genuine_scores < threshold
        )
        if len(genuine_scores)
        else 0.0

        for threshold in thresholds
    ])

    return far, frr


# ============================================================================
# EER
# ============================================================================

def compute_eer(
    genuine_scores,
    impostor_scores,
    n_points=10001,
):
    """
    Compute EER on a given dataset.

    IMPORTANT:

    For development data, this is used for analysis/threshold selection.

    For final test data, EER is reported only AFTER threshold selection.
    """

    thresholds = np.linspace(
        -1.0,
        1.0,
        n_points
    )

    far, frr = compute_far_frr(
        genuine_scores,
        impostor_scores,
        thresholds
    )

    difference = np.abs(
        far - frr
    )

    idx = int(
        np.argmin(difference)
    )

    eer = float(
        (far[idx] + frr[idx]) / 2.0
    )

    return {
        "eer": eer,
        "eer_threshold": float(
            thresholds[idx]
        ),
        "thresholds": thresholds,
        "far": far,
        "frr": frr,
    }


# ============================================================================
# THRESHOLD SELECTION
# ============================================================================

def select_threshold(
    genuine_scores,
    impostor_scores,
    target_far=TARGET_FAR,
):
    """
    Select threshold ONLY using development data.

    Objective:

        FAR <= target FAR

    while minimizing FRR.

    This threshold will later be frozen and used on the final test set.
    """

    thresholds = np.linspace(
        -1.0,
        1.0,
        10001
    )

    far, frr = compute_far_frr(
        genuine_scores,
        impostor_scores,
        thresholds
    )

    valid = np.where(
        far <= target_far
    )[0]

    if len(valid) == 0:

        raise RuntimeError(
            f"Could not find a threshold satisfying "
            f"FAR <= {target_far * 100:.2f}% "
            "on the development set."
        )

    # Among all valid thresholds,
    # choose the one producing minimum FRR.

    best_idx = valid[
        np.argmin(
            frr[valid]
        )
    ]

    return {
        "threshold": float(
            thresholds[best_idx]
        ),
        "far": float(
            far[best_idx]
        ),
        "frr": float(
            frr[best_idx]
        ),
        "target_far": float(
            target_far
        ),
    }


# ============================================================================
# OPERATING POINTS
# ============================================================================

def find_operating_points(
    genuine_scores,
    impostor_scores,
):
    """
    Find useful FAR/FRR operating points.

    These are calculated on the DEVELOPMENT set.
    """

    thresholds = np.linspace(
        -1.0,
        1.0,
        10001
    )

    far, frr = compute_far_frr(
        genuine_scores,
        impostor_scores,
        thresholds
    )

    target_fars = [
        0.10,
        0.05,
        0.01,
        0.005,
        0.001,
        0.0,
    ]

    results = {}

    for target in target_fars:

        valid = np.where(
            far <= target
        )[0]

        if len(valid) == 0:

            results[str(target)] = None

            continue

        best_idx = valid[
            np.argmin(
                frr[valid]
            )
        ]

        results[str(target)] = {
            "target_far": float(target),
            "threshold": float(
                thresholds[best_idx]
            ),
            "far": float(
                far[best_idx]
            ),
            "frr": float(
                frr[best_idx]
            ),
        }

    return results


# ============================================================================
# EVALUATE FIXED THRESHOLD
# ============================================================================

def evaluate_threshold(
    genuine_scores,
    impostor_scores,
    threshold,
):
    """
    Evaluate a FROZEN threshold.

    This function is used on the final test set.
    """

    far = (
        np.mean(
            impostor_scores >= threshold
        )
        if len(impostor_scores)
        else 0.0
    )

    frr = (
        np.mean(
            genuine_scores < threshold
        )
        if len(genuine_scores)
        else 0.0
    )

    tar = 1.0 - frr

    return {
        "threshold": float(threshold),
        "far": float(far),
        "far_percent": float(
            far * 100.0
        ),
        "frr": float(frr),
        "frr_percent": float(
            frr * 100.0
        ),
        "tar": float(tar),
        "tar_percent": float(
            tar * 100.0
        ),
    }


# ============================================================================
# PLOT
# ============================================================================

def plot_results(
    development_genuine,
    development_impostor,
    final_genuine,
    final_impostor,
    development_eer,
    selected_threshold,
    out_path,
):
    """
    Plot:

        1. Development score distributions
        2. Final test score distributions
        3. Development FAR/FRR curves
    """

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5)
    )

    # ==================================================================
    # Development distributions
    # ==================================================================

    ax = axes[0]

    bins = np.linspace(
        -1,
        1,
        50
    )

    ax.hist(
        development_impostor,
        bins=bins,
        alpha=0.6,
        label="Impostor"
    )

    ax.hist(
        development_genuine,
        bins=bins,
        alpha=0.6,
        label="Genuine"
    )

    ax.axvline(
        selected_threshold,
        linestyle="--",
        label=(
            f"Selected threshold = "
            f"{selected_threshold:.3f}"
        )
    )

    ax.set_title(
        "Development Score Distributions"
    )

    ax.set_xlabel(
        "Cosine similarity"
    )

    ax.set_ylabel(
        "Count"
    )

    ax.legend()

    # ==================================================================
    # Final test distributions
    # ==================================================================

    ax = axes[1]

    ax.hist(
        final_impostor,
        bins=bins,
        alpha=0.6,
        label="Impostor"
    )

    ax.hist(
        final_genuine,
        bins=bins,
        alpha=0.6,
        label="Genuine"
    )

    ax.axvline(
        selected_threshold,
        linestyle="--",
        label=(
            f"Frozen threshold = "
            f"{selected_threshold:.3f}"
        )
    )

    ax.set_title(
        "Final Unseen Test Distributions"
    )

    ax.set_xlabel(
        "Cosine similarity"
    )

    ax.set_ylabel(
        "Count"
    )

    ax.legend()

    # ==================================================================
    # Development FAR / FRR
    # ==================================================================

    ax = axes[2]

    ax.plot(
        development_eer["thresholds"],
        development_eer["far"],
        label="FAR"
    )

    ax.plot(
        development_eer["thresholds"],
        development_eer["frr"],
        label="FRR"
    )

    ax.axvline(
        selected_threshold,
        linestyle="--",
        label="Selected threshold"
    )

    ax.axvline(
        development_eer["eer_threshold"],
        linestyle=":",
        label="Development EER threshold"
    )

    ax.set_title(
        "Development FAR / FRR"
    )

    ax.set_xlabel(
        "Threshold"
    )

    ax.set_ylabel(
        "Rate"
    )

    ax.set_ylim(
        -0.02,
        1.02
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        out_path,
        dpi=150
    )

    plt.close(fig)


# ============================================================================
# MAIN EVALUATION
# ============================================================================

def run_full_evaluation(
    data_dir=config.DATA_DIR,
    n_enroll=None,
    results_dir=config.RESULTS_DIR,
):
    """
    Run proper development/test evaluation.
    """

    os.makedirs(
        results_dir,
        exist_ok=True
    )

    # ==================================================================
    # 1. SPLIT DATA
    # ==================================================================

    print(
        "\n=============================================="
    )

    print(
        "        DATASET SPLIT"
    )

    print(
        "=============================================="
    )

    splits = build_evaluation_sets(
        data_dir
    )

    # ==================================================================
    # 2. BUILD PROFILES
    # ==================================================================

    profiles = build_profiles(
        splits
    )

    # ==================================================================
    # 3. BUILD DEVELOPMENT TEST SET
    # ==================================================================

    development_set = {
        speaker_id: data["development"]
        for speaker_id, data in splits.items()
    }

    # ==================================================================
    # 4. BUILD FINAL TEST SET
    # ==================================================================

    final_test_set = {
        speaker_id: data["test"]
        for speaker_id, data in splits.items()
    }

    # ==================================================================
    # 5. SCORE DEVELOPMENT SET
    # ==================================================================

    (
        development_genuine,
        development_impostor,
        development_log
    ) = collect_trial_scores(
        profiles,
        development_set,
        "development"
    )

    # ==================================================================
    # 6. SCORE FINAL TEST SET
    # ==================================================================

    (
        final_genuine,
        final_impostor,
        final_log
    ) = collect_trial_scores(
        profiles,
        final_test_set,
        "final_test"
    )

    # ==================================================================
    # VALIDATE
    # ==================================================================

    if len(development_genuine) == 0:

        raise ValueError(
            "No genuine development trials found."
        )

    if len(development_impostor) == 0:

        raise ValueError(
            "No impostor development trials found."
        )

    if len(final_genuine) == 0:

        raise ValueError(
            "No genuine final-test trials found."
        )

    if len(final_impostor) == 0:

        raise ValueError(
            "No impostor final-test trials found."
        )

    # ==================================================================
    # 7. DEVELOPMENT EER
    # ==================================================================

    development_eer = compute_eer(
        development_genuine,
        development_impostor
    )

    # ==================================================================
    # 8. SELECT THRESHOLD USING DEVELOPMENT ONLY
    # ==================================================================

    selected_threshold = select_threshold(
        development_genuine,
        development_impostor,
        TARGET_FAR
    )

    # ==================================================================
    # 9. DEVELOPMENT OPERATING POINTS
    # ==================================================================

    development_operating_points = (
        find_operating_points(
            development_genuine,
            development_impostor
        )
    )

    # ==================================================================
    # 10. FREEZE THRESHOLD
    # ==================================================================

    frozen_threshold = (
        selected_threshold["threshold"]
    )

    # ==================================================================
    # 11. FINAL TEST EVALUATION
    # ==================================================================

    final_metrics = evaluate_threshold(
        final_genuine,
        final_impostor,
        frozen_threshold
    )

    # ==================================================================
    # 12. FINAL TEST EER
    # ==================================================================

    final_eer = compute_eer(
        final_genuine,
        final_impostor
    )

    # ==================================================================
    # 13. COMBINE TRIAL LOG
    # ==================================================================

    trial_log = (
        development_log
        + final_log
    )

    # ==================================================================
    # 14. SUMMARY
    # ==================================================================

    summary = {

        # --------------------------------------------------------------
        # Dataset
        # --------------------------------------------------------------

        "n_speakers": len(profiles),

        "enrollment_per_speaker": N_ENROLL,

        "development_per_speaker": N_DEVELOPMENT,

        "final_test_per_speaker": N_FINAL_TEST,

        # --------------------------------------------------------------
        # Development trials
        # --------------------------------------------------------------

        "development_genuine_trials": int(
            len(development_genuine)
        ),

        "development_impostor_trials": int(
            len(development_impostor)
        ),

        # --------------------------------------------------------------
        # Final trials
        # --------------------------------------------------------------

        "final_genuine_trials": int(
            len(final_genuine)
        ),

        "final_impostor_trials": int(
            len(final_impostor)
        ),

        # --------------------------------------------------------------
        # Development score statistics
        # --------------------------------------------------------------

        "development_genuine_mean": float(
            np.mean(development_genuine)
        ),

        "development_genuine_std": float(
            np.std(development_genuine)
        ),

        "development_impostor_mean": float(
            np.mean(development_impostor)
        ),

        "development_impostor_std": float(
            np.std(development_impostor)
        ),

        # --------------------------------------------------------------
        # Development EER
        # --------------------------------------------------------------

        "development_eer_percent": float(
            development_eer["eer"] * 100.0
        ),

        "development_eer_threshold": float(
            development_eer["eer_threshold"]
        ),

        # --------------------------------------------------------------
        # Threshold selection
        # --------------------------------------------------------------

        "target_far_for_threshold_selection": (
            TARGET_FAR
        ),

        "selected_threshold": float(
            frozen_threshold
        ),

        "development_far_at_selected_threshold": (
            selected_threshold["far"]
        ),

        "development_frr_at_selected_threshold": (
            selected_threshold["frr"]
        ),

        # --------------------------------------------------------------
        # Final score statistics
        # --------------------------------------------------------------

        "final_genuine_mean": float(
            np.mean(final_genuine)
        ),

        "final_genuine_std": float(
            np.std(final_genuine)
        ),

        "final_impostor_mean": float(
            np.mean(final_impostor)
        ),

        "final_impostor_std": float(
            np.std(final_impostor)
        ),

        # --------------------------------------------------------------
        # FINAL metrics
        # --------------------------------------------------------------

        "final_far_percent": final_metrics[
            "far_percent"
        ],

        "final_frr_percent": final_metrics[
            "frr_percent"
        ],

        "final_tar_percent": final_metrics[
            "tar_percent"
        ],

        "final_eer_percent": float(
            final_eer["eer"] * 100.0
        ),

        "final_eer_threshold": float(
            final_eer["eer_threshold"]
        ),

        # --------------------------------------------------------------
        # Development operating points
        # --------------------------------------------------------------

        "development_operating_points": (
            development_operating_points
        ),
    }

    # ==================================================================
    # 15. SAVE TRIAL LOG
    # ==================================================================

    trial_log_path = os.path.join(
        results_dir,
        "trial_log.json"
    )

    with open(
        trial_log_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            trial_log,
            f,
            indent=2
        )

    # ==================================================================
    # 16. SAVE SUMMARY
    # ==================================================================

    summary_path = os.path.join(
        results_dir,
        "summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    # ==================================================================
    # 17. SAVE SPLIT INFORMATION
    # ==================================================================

    split_json = {}

    for speaker_id, data in splits.items():

        split_json[speaker_id] = {
            "enrollment": data["enrollment"],
            "development": data["development"],
            "final_test": data["test"],
        }

    split_path = os.path.join(
        results_dir,
        "evaluation_split.json"
    )

    with open(
        split_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            split_json,
            f,
            indent=2
        )

    # ==================================================================
    # 18. SAVE THRESHOLD INFORMATION
    # ==================================================================

    threshold_info = {

        "target_far": TARGET_FAR,

        "selected_threshold": frozen_threshold,

        "development_far": (
            selected_threshold["far"]
        ),

        "development_frr": (
            selected_threshold["frr"]
        ),

        "development_eer": (
            development_eer["eer"]
        ),

        "development_eer_threshold": (
            development_eer["eer_threshold"]
        ),

        "final_far": final_metrics["far"],

        "final_frr": final_metrics["frr"],

        "final_eer": final_eer["eer"],

        "final_eer_threshold": (
            final_eer["eer_threshold"]
        ),
    }

    threshold_path = os.path.join(
        results_dir,
        "selected_threshold.json"
    )

    with open(
        threshold_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            threshold_info,
            f,
            indent=2
        )

    # ==================================================================
    # 19. PLOT
    # ==================================================================

    plot_path = os.path.join(
        results_dir,
        "evaluation_report.png"
    )

    try:

        plot_results(
            development_genuine,
            development_impostor,
            final_genuine,
            final_impostor,
            development_eer,
            frozen_threshold,
            plot_path
        )

    except Exception as e:

        print(
            f"[warn] Could not generate plot: {e}"
        )

        plot_path = None

    # ==================================================================
    # 20. PRINT RESULTS
    # ==================================================================

    print(
        "\n"
        "=============================================="
    )

    print(
        "          DEVELOPMENT RESULTS"
    )

    print(
        "=============================================="
    )

    print(
        f"Genuine trials       : "
        f"{len(development_genuine)}"
    )

    print(
        f"Impostor trials      : "
        f"{len(development_impostor)}"
    )

    print(
        f"Genuine mean         : "
        f"{np.mean(development_genuine):.6f}"
    )

    print(
        f"Impostor mean        : "
        f"{np.mean(development_impostor):.6f}"
    )

    print(
        f"Development EER      : "
        f"{development_eer['eer'] * 100:.2f}%"
    )

    print(
        f"Development EER thr  : "
        f"{development_eer['eer_threshold']:.4f}"
    )

    print(
        "\n===== THRESHOLD SELECTION ====="
    )

    print(
        f"Target FAR           : "
        f"{TARGET_FAR * 100:.2f}%"
    )

    print(
        f"Selected threshold   : "
        f"{frozen_threshold:.4f}"
    )

    print(
        f"Development FAR      : "
        f"{selected_threshold['far'] * 100:.2f}%"
    )

    print(
        f"Development FRR      : "
        f"{selected_threshold['frr'] * 100:.2f}%"
    )

    print(
        "\n"
        "=============================================="
    )

    print(
        "             FINAL TEST RESULTS"
    )

    print(
        "=============================================="
    )

    print(
        "IMPORTANT: Threshold was selected ONLY "
        "using development data."
    )

    print(
        f"Genuine trials       : "
        f"{len(final_genuine)}"
    )

    print(
        f"Impostor trials      : "
        f"{len(final_impostor)}"
    )

    print(
        f"Genuine mean         : "
        f"{np.mean(final_genuine):.6f}"
    )

    print(
        f"Impostor mean        : "
        f"{np.mean(final_impostor):.6f}"
    )

    print(
        f"Frozen threshold     : "
        f"{frozen_threshold:.4f}"
    )

    print(
        f"FINAL FAR            : "
        f"{final_metrics['far_percent']:.2f}%"
    )

    print(
        f"FINAL FRR            : "
        f"{final_metrics['frr_percent']:.2f}%"
    )

    print(
        f"FINAL TAR            : "
        f"{final_metrics['tar_percent']:.2f}%"
    )

    print(
        f"FINAL EER            : "
        f"{final_eer['eer'] * 100:.2f}%"
    )

    print(
        f"FINAL EER threshold   : "
        f"{final_eer['eer_threshold']:.4f}"
    )

    # ==================================================================
    # 21. OPERATING POINTS
    # ==================================================================

    print(
        "\n===== DEVELOPMENT OPERATING POINTS ====="
    )

    for target, result in development_operating_points.items():

        target_percent = (
            float(target) * 100.0
        )

        if result is None:

            print(
                f"FAR <= {target_percent:.1f}% : "
                f"No valid threshold"
            )

            continue

        print(
            f"FAR <= {target_percent:5.1f}% | "
            f"Threshold: {result['threshold']:.4f} | "
            f"FAR: {result['far'] * 100:6.2f}% | "
            f"FRR: {result['frr'] * 100:6.2f}%"
        )

    # ==================================================================
    # 22. FILES
    # ==================================================================

    print(
        "\n===== OUTPUT FILES ====="
    )

    if plot_path:

        print(
            f"Evaluation plot: "
            f"{plot_path}"
        )

    print(
        f"Trial log:        "
        f"{trial_log_path}"
    )

    print(
        f"Summary:          "
        f"{summary_path}"
    )

    print(
        f"Dataset split:    "
        f"{split_path}"
    )

    print(
        f"Threshold:        "
        f"{threshold_path}"
    )

    print(
        "\nEvaluation complete."
    )

    return (
        summary,
        profiles
    )


# ============================================================================
# DIRECT EXECUTION
# ============================================================================

if __name__ == "__main__":

    run_full_evaluation()