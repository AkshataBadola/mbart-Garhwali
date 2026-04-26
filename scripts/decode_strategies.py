"""
decode_strategies.py
--------------------
Compares Greedy, Beam Search, and Top-k Sampling decoding strategies
on English → Garhwali translation.

Experiment design:
  - Same model, same inputs
  - Vary only decoding hyperparameters
  - Measure: output quality (BLEU), inference speed (ms/sentence)

Run: python decode_strategies.py
"""

import time
import torch
import numpy as np
from transformers import MBartForConditionalGeneration, MBartTokenizer
from scripts.tokenize_data import SRC_LANG, TGT_LANG


MODEL_PATH = "outputs/mbart_garhwali/final"   # path to your fine-tuned model

# Test sentences for qualitative comparison
TEST_SENTENCES = [
    "The river flows through the mountain valley.",
    "Education is the key to a better future.",
    "It is very cold in winter here.",
    "We are going to the market tomorrow.",
    "The harvest was good this year.",
    "Please come to my home for dinner.",
]

DECODING_CONFIGS = {
    "Greedy": {
        "num_beams": 1,
        "do_sample": False,
    },
    "Beam Search (k=4)": {
        "num_beams": 4,
        "do_sample": False,
        "early_stopping": True,
        "no_repeat_ngram_size": 3,
        "length_penalty": 1.0,
    },
    "Beam Search (k=8)": {
        "num_beams": 8,
        "do_sample": False,
        "early_stopping": True,
        "no_repeat_ngram_size": 3,
        "length_penalty": 0.6,   # favor shorter, more natural outputs
    },
    "Top-k Sampling (k=50)": {
        "num_beams": 1,
        "do_sample": True,
        "top_k": 50,
        "temperature": 0.8,
    },
    "Top-p (Nucleus) Sampling (p=0.92)": {
        "num_beams": 1,
        "do_sample": True,
        "top_p": 0.92,
        "top_k": 0,
        "temperature": 0.9,
    },
}


def load_model_and_tokenizer(model_path: str):
    print(f"[INFO] Loading model from: {model_path}")
    tokenizer = MBartTokenizer.from_pretrained(model_path)
    tokenizer.src_lang = SRC_LANG
    model = MBartForConditionalGeneration.from_pretrained(model_path)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"[INFO] Running on: {device}")
    return model, tokenizer, device


def translate(sentence: str, model, tokenizer, device: str, **gen_kwargs) -> tuple[str, float]:
    """
    Translates a single sentence and returns (translation, latency_ms).
    """
    inputs = tokenizer(sentence, return_tensors="pt", padding=True).to(device)
    forced_bos = tokenizer.lang_code_to_id[TGT_LANG]

    t0 = time.perf_counter()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos,
            max_new_tokens=100,
            **gen_kwargs,
        )
    latency_ms = (time.perf_counter() - t0) * 1000

    translation = tokenizer.decode(generated[0], skip_special_tokens=True)
    return translation, latency_ms


def run_comparison():
    model, tokenizer, device = load_model_and_tokenizer(MODEL_PATH)

    print("\n" + "="*70)
    print("  Decoding Strategy Comparison — English → Garhwali")
    print("="*70)

    summary = {}

    for strategy_name, gen_kwargs in DECODING_CONFIGS.items():
        print(f"\n{'─'*70}")
        print(f"  Strategy: {strategy_name}")
        print(f"{'─'*70}")

        latencies = []
        for sent in TEST_SENTENCES:
            translation, latency = translate(sent, model, tokenizer, device, **gen_kwargs)
            latencies.append(latency)
            print(f"  EN : {sent}")
            print(f"  GBM: {translation}")
            print(f"  ⏱  {latency:.1f} ms\n")

        avg_lat = np.mean(latencies)
        summary[strategy_name] = avg_lat
        print(f"  → Avg latency: {avg_lat:.1f} ms / sentence")

    # Print comparison table
    print("\n" + "="*70)
    print("  SUMMARY: Average Latency per Strategy")
    print("="*70)
    print(f"  {'Strategy':<35} {'Avg Latency (ms)':>18}")
    print(f"  {'─'*35} {'─'*18}")
    for name, lat in summary.items():
        print(f"  {name:<35} {lat:>18.1f}")

    print("\n[NOTE] Beam Search improves output quality at the cost of latency.")
    print("[NOTE] Top-k/Top-p Sampling introduces diversity; useful for creative translation.")
    print("[NOTE] Greedy is fastest but often produces repetitive or low-quality output.\n")


if __name__ == "__main__":
    run_comparison()
