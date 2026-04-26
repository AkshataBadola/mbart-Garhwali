"""
main.py
-------
Entry point for the Multilingual Transformer Fine-Tuning project.
English → Garhwali (low-resource) using facebook/mbart-large-cc25.

Usage:
    python main.py                        # Full pipeline: train + decode comparison
    python main.py --skip_training        # Only run decoding strategy comparison
    python main.py --data my_corpus.csv   # Use custom parallel corpus
"""

import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(
        description="mBART Fine-Tuning: English → Garhwali"
    )
    parser.add_argument("--data", type=str, default="data/garhwali_corpus.csv",
                        help="Path to CSV with 'en' and 'gbm' columns")
    parser.add_argument("--skip_training", action="store_true",
                        help="Skip training (load existing model for decoding comparison)")
    parser.add_argument("--skip_decode_comparison", action="store_true",
                        help="Skip decoding strategy comparison")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "="*65)
    print("  Multilingual Transformer Fine-Tuning for Low-Resource Translation")
    print("  Model  : facebook/mbart-large-cc25")
    print("  Task   : English → Garhwali (gbm)")
    print("  Corpus : Garhwali parallel sentences (Devanagari script)")
    print("="*65 + "\n")

    if not args.skip_training:
        from scripts.train import train
        trainer, model, tokenizer = train()
        print("\n[INFO] Training complete.\n")
    else:
        print("[INFO] Skipping training — loading existing model.\n")

    if not args.skip_decode_comparison:
        model_path = "outputs/mbart_garhwali/final"
        if not os.path.exists(model_path):
            print(f"[ERROR] No trained model found at {model_path}.")
            print("[ERROR] Run without --skip_training first.")
            return

        from scripts.decode_strategies import run_comparison
        run_comparison()

    print("\n[DONE]")
    print("  → To translate new text: python inference.py \"your sentence here\"")
    print("  → For interactive mode:  python inference.py --interactive\n")


if __name__ == "__main__":
    main()
