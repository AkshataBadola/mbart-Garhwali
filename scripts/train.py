"""
train.py
--------
Fine-tunes facebook/mbart-large-cc25 on the English-Garhwali parallel corpus.

Key techniques implemented:
  - Gradient accumulation (simulate large batch on limited GPU memory)
  - Mixed precision training (fp16) for speed on CUDA
  - Linear LR warmup + decay
  - Checkpoint saving based on validation loss
  - Early stopping via HuggingFace Trainer callbacks

Run: python train.py
"""

import os
import torch
from transformers import (
    MBartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
from scripts.tokenize_data import get_tokenizer, tokenize_dataset, MODEL_NAME, TGT_LANG
from data.dataset import load_dataset_from_csv, build_hf_dataset
from utils.metrics import compute_bleu_metric


# ── Configuration ────────────────────────────────────────────────────────────
DATA_PATH          = "data/garhwali_corpus.csv"   # your CSV with 'en' and 'gbm' columns
OUTPUT_DIR         = "outputs/mbart_garhwali"
LOGGING_DIR        = "outputs/logs"

# Training hyperparameters
EPOCHS             = 10
BATCH_SIZE         = 4       # small batch due to mBART model size (~600M params)
GRAD_ACCUM_STEPS   = 8       # effective batch = 4 × 8 = 32 (simulates large batch)
LEARNING_RATE      = 5e-5
WARMUP_STEPS       = 50
WEIGHT_DECAY       = 0.01
MAX_GRAD_NORM      = 1.0     # gradient clipping

USE_FP16 = torch.cuda.is_available()   # auto-detect GPU
# ─────────────────────────────────────────────────────────────────────────────


def load_model(tokenizer):
    """Loads mBART and sets forced_bos_token_id for target language decoding."""
    print(f"[INFO] Loading model: {MODEL_NAME}")
    model = MBartForConditionalGeneration.from_pretrained(MODEL_NAME)

    # Force decoder to start with target language token
    model.config.forced_bos_token_id = tokenizer.lang_code_to_id[TGT_LANG]

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[INFO] Model loaded — {total_params:.1f}M parameters")
    print(f"[INFO] Using {'GPU (fp16)' if USE_FP16 else 'CPU (fp32)'}")
    return model


def get_training_args() -> Seq2SeqTrainingArguments:
    return Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,

        # Batch & accumulation
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,

        # Optimizer & scheduler
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        lr_scheduler_type="linear",

        # Mixed precision
        fp16=USE_FP16,

        # Evaluation & saving
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,

        # Generation settings for BLEU evaluation
        predict_with_generate=True,
        generation_max_length=128,

        # Logging
        logging_dir=LOGGING_DIR,
        logging_steps=10,
        report_to="none",   # set to "wandb" if you use Weights & Biases

        # Misc
        save_total_limit=2,        # keep only 2 checkpoints
        seed=42,
        dataloader_num_workers=0,
    )


def train():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOGGING_DIR, exist_ok=True)

    # 1. Load raw data
    df = load_dataset_from_csv(DATA_PATH)
    raw_dataset = build_hf_dataset(df)

    # 2. Tokenize
    tokenizer = get_tokenizer()
    tokenized_dataset = tokenize_dataset(raw_dataset, tokenizer)

    # 3. Load model
    model = load_model(tokenizer)

    # 4. Data collator (handles dynamic padding per batch)
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
    )

    # 5. Metrics
    metric_fn = compute_bleu_metric(tokenizer)

    # 6. Training arguments
    training_args = get_training_args()

    # 7. Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=metric_fn,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3)
        ],
    )

    print("\n" + "="*60)
    print("  Starting fine-tuning: mBART → English-Garhwali")
    print(f"  Effective batch size: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"  Gradient accumulation steps: {GRAD_ACCUM_STEPS}")
    print(f"  Epochs: {EPOCHS} | LR: {LEARNING_RATE}")
    print("="*60 + "\n")

    trainer.train()

    # 8. Save final model and tokenizer
    final_path = os.path.join(OUTPUT_DIR, "final")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\n[INFO] Model saved to: {final_path}")

    # 9. Evaluate on test set
    print("\n[INFO] Evaluating on test set...")
    test_results = trainer.evaluate(tokenized_dataset["test"])
    print(f"[RESULT] Test BLEU: {test_results.get('eval_bleu', 'N/A'):.2f}")
    print(f"[RESULT] Test Loss: {test_results.get('eval_loss', 'N/A'):.4f}")

    return trainer, model, tokenizer


if __name__ == "__main__":
    train()
