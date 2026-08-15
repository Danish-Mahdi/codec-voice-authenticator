"""
Codec-Based Voice Authentication -- CLI

    python main.py enroll                                  # enroll all speakers under data/
    python main.py verify   --file unknown.wav --speaker speaker1
    python main.py identify --file unknown.wav
    python main.py evaluate                                 # FAR / FRR / EER report

Run `python main.py <command> -h` for command-specific options.
"""

import argparse
import json
import sys

import config
import enrollment
import verify as verify_mod
import evaluate as evaluate_mod
import anti_spoofing


def _maybe_print_spoof_check(file_path: str, enabled: bool):
    if not enabled:
        return
    result = anti_spoofing.check_file(file_path)
    print("Spoof check:", json.dumps(result, indent=2))


def cmd_enroll(args):
    profiles = enrollment.enroll_all_speakers(
        data_dir=args.data_dir, n_enroll=args.n_enroll
    )
    enrollment.save_profiles(profiles, path=args.profiles_path)
    print("\nEnrolled speakers:")
    for speaker_id, profile in profiles.items():
        print(f"  - {speaker_id}: {profile['n_utterances']} utterance(s)")


def cmd_verify(args):
    _maybe_print_spoof_check(args.file, args.check_spoof)
    profiles = enrollment.load_profiles(args.profiles_path)
    result = verify_mod.verify(
        wav_path=args.file,
        claimed_speaker_id=args.speaker,
        profiles=profiles,
        threshold=args.threshold,
    )
    print(json.dumps(result, indent=2))


def cmd_identify(args):
    _maybe_print_spoof_check(args.file, args.check_spoof)
    profiles = enrollment.load_profiles(args.profiles_path)
    result = verify_mod.identify(
        wav_path=args.file,
        profiles=profiles,
        threshold=args.threshold,
    )
    print(json.dumps(result, indent=2))


def cmd_evaluate(args):
    evaluate_mod.run_full_evaluation(
        data_dir=args.data_dir,
        n_enroll=args.n_enroll,
        results_dir=args.results_dir,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Codec-Based Voice Authentication (EnCodec + speaker embeddings)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser("enroll", help="Enroll all speakers found under data/")
    p_enroll.add_argument("--data_dir", default=config.DATA_DIR)
    p_enroll.add_argument("--n_enroll", type=int, default=config.ENROLL_UTTERANCES_PER_SPEAKER,
                           help="Number of files per speaker used to build the profile")
    p_enroll.add_argument("--profiles_path", default=config.PROFILES_PATH)
    p_enroll.set_defaults(func=cmd_enroll)

    p_verify = sub.add_parser("verify", help="1:1 verification against a claimed speaker")
    p_verify.add_argument("--file", required=True, help="Path to the query .wav")
    p_verify.add_argument("--speaker", required=True, help="Claimed speaker id")
    p_verify.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    p_verify.add_argument("--profiles_path", default=config.PROFILES_PATH)
    p_verify.add_argument("--check-spoof", action="store_true",
                           help="Also run the Level-1 token-entropy anti-spoofing heuristic")
    p_verify.set_defaults(func=cmd_verify)

    p_identify = sub.add_parser("identify", help="1:N identification against all enrolled speakers")
    p_identify.add_argument("--file", required=True, help="Path to the query .wav")
    p_identify.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    p_identify.add_argument("--profiles_path", default=config.PROFILES_PATH)
    p_identify.add_argument("--check-spoof", action="store_true",
                             help="Also run the Level-1 token-entropy anti-spoofing heuristic")
    p_identify.set_defaults(func=cmd_identify)

    p_eval = sub.add_parser("evaluate", help="Run genuine/impostor trials and report FAR/FRR/EER")
    p_eval.add_argument("--data_dir", default=config.DATA_DIR)
    p_eval.add_argument("--n_enroll", type=int, default=config.ENROLL_UTTERANCES_PER_SPEAKER)
    p_eval.add_argument("--results_dir", default=config.RESULTS_DIR)
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
