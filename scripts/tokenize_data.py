"""
tokenize_data.py
----------------
Tokenizes English-Garhwali sentence pairs using the mBART-large-cc25 tokenizer.

mBART language codes:
  - English  : en_XX
  - Hindi    : hi_IN  ← we use this for Garhwali since it shares Devanagari script
                        and mBART has no dedicated Garhwali code (low-resource reality)

This is standard practice for low-resource languages: use the closest
high-resource language token as a proxy, then fine-tune.
"""

from transformers import MBartTokenizer
from datasets import DatasetDict


SRC_LANG = "en_XX"
TGT_LANG = "hi_IN"   # Proxy for Garhwali (Devanagari script, Indo-Aryan family)
MODEL_NAME = "facebook/mbart-large-cc25"
MAX_SRC_LEN = 128
MAX_TGT_LEN = 128


def get_tokenizer() -> MBartTokenizer:
    """Loads and configures the mBART tokenizer."""
    print(f"[INFO] Loading tokenizer: {MODEL_NAME}")
    tokenizer = MBartTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.src_lang = SRC_LANG
    return tokenizer


def preprocess_function(examples: dict, tokenizer: MBartTokenizer) -> dict:
    """
    Tokenizes a batch of (en, gbm) pairs.
    - Source: English (en_XX)
    - Target: Garhwali via Hindi proxy (hi_IN)

    Uses tokenizer context manager to set target language for decoder.
    """
    inputs = tokenizer(
        examples["en"],
        max_length=MAX_SRC_LEN,
        padding="max_length",
        truncation=True,
    )

    with tokenizer.as_target_tokenizer():
        targets = tokenizer(
            examples["gbm"],
            max_length=MAX_TGT_LEN,
            padding="max_length",
            truncation=True,
        )

    # Replace padding token ids in labels with -100 so they're ignored in loss
    labels = [
        [(t if t != tokenizer.pad_token_id else -100) for t in label]
        for label in targets["input_ids"]
    ]

    inputs["labels"] = labels
    return inputs


def tokenize_dataset(dataset: DatasetDict, tokenizer: MBartTokenizer,
                     num_proc: int = 1) -> DatasetDict:
    """
    Applies preprocess_function to all splits in the DatasetDict.
    Returns tokenized DatasetDict ready for Trainer.
    """
    print("[INFO] Tokenizing dataset...")

    tokenized = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer),
        batched=True,
        num_proc=num_proc,
        remove_columns=["en", "gbm"],  # Keep only model inputs
    )

    tokenized.set_format("torch")
    print(f"[INFO] Tokenization complete. Features: {tokenized['train'].features}")
    return tokenized
