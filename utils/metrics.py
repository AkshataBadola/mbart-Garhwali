"""
metrics.py
----------
BLEU score computation for seq2seq evaluation using sacrebleu.
Returns a callable compatible with HuggingFace Trainer's compute_metrics.
"""

import numpy as np
from typing import Callable
import evaluate


def compute_bleu_metric(tokenizer) -> Callable:
    """
    Returns a compute_metrics function for HuggingFace Trainer.
    Uses sacrebleu for corpus-level BLEU evaluation.

    sacrebleu is the standard for MT evaluation — it's detokenization-aware
    and produces reproducible scores unlike raw NLTK BLEU.
    """
    bleu = evaluate.load("sacrebleu")

    def compute_metrics(eval_preds) -> dict:
        preds, labels = eval_preds

        # preds can be a tuple (sequences, scores) if generation is used
        if isinstance(preds, tuple):
            preds = preds[0]

        # Replace -100 (padding mask) with pad_token_id before decoding
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        # Decode predicted token ids → strings
        decoded_preds = tokenizer.batch_decode(preds,   skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # sacrebleu expects: predictions as list[str], references as list[list[str]]
        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [[l.strip()] for l in decoded_labels]

        result = bleu.compute(predictions=decoded_preds, references=decoded_labels)

        return {
            "bleu": round(result["score"], 2),
        }

    return compute_metrics
