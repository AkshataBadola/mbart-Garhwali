"""
inference.py
------------
Translate English sentences to Garhwali using the fine-tuned mBART model.

Usage:
    # Single sentence
    python inference.py "The mountains are covered in snow."

    # Interactive mode
    python inference.py --interactive

    # With specific decoding strategy
    python inference.py "Hello, how are you?" --strategy beam
"""

import sys
import argparse
import torch
from transformers import MBartForConditionalGeneration, MBartTokenizer
from scripts.tokenize_data import SRC_LANG, TGT_LANG

MODEL_PATH = "outputs/mbart_garhwali/final"


def load(model_path: str):
    tokenizer = MBartTokenizer.from_pretrained(model_path)
    tokenizer.src_lang = SRC_LANG
    model = MBartForConditionalGeneration.from_pretrained(model_path)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device), tokenizer, device


def translate(text: str, model, tokenizer, device: str, strategy: str = "beam") -> str:
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True,
                       max_length=128).to(device)
    forced_bos = tokenizer.lang_code_to_id[TGT_LANG]

    STRATEGY_KWARGS = {
        "greedy": dict(num_beams=1, do_sample=False),
        "beam":   dict(num_beams=4, do_sample=False, early_stopping=True,
                       no_repeat_ngram_size=3, length_penalty=1.0),
        "topk":   dict(num_beams=1, do_sample=True, top_k=50, temperature=0.8),
        "topp":   dict(num_beams=1, do_sample=True, top_p=0.92, top_k=0, temperature=0.9),
    }

    kwargs = STRATEGY_KWARGS.get(strategy, STRATEGY_KWARGS["beam"])

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos,
            max_new_tokens=128,
            **kwargs,
        )

    return tokenizer.decode(generated[0], skip_special_tokens=True)


def interactive_mode(model, tokenizer, device: str):
    print("\n" + "="*55)
    print("  English → Garhwali Translator (type 'quit' to exit)")
    print("="*55)
    while True:
        text = input("\n  EN  : ").strip()
        if text.lower() in ("quit", "exit", "q"):
            break
        if not text:
            continue
        result = translate(text, model, tokenizer, device)
        print(f"  GBM : {result}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default=None, help="Text to translate")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--strategy", default="beam",
                        choices=["greedy", "beam", "topk", "topp"],
                        help="Decoding strategy")
    args = parser.parse_args()

    model, tokenizer, device = load(MODEL_PATH)

    if args.interactive:
        interactive_mode(model, tokenizer, device)
    elif args.text:
        result = translate(args.text, model, tokenizer, device, args.strategy)
        print(f"\n  EN  : {args.text}")
        print(f"  GBM : {result}")
        print(f"  [Strategy: {args.strategy}]\n")
    else:
        # Demo translations
        demos = [
            "The river flows through the mountain valley.",
            "Education is the key to a better future.",
            "It is very cold in winter here.",
        ]
        print("\n[DEMO] English → Garhwali Translations\n")
        for sent in demos:
            result = translate(sent, model, tokenizer, device)
            print(f"  EN  : {sent}")
            print(f"  GBM : {result}\n")


if __name__ == "__main__":
    main()
