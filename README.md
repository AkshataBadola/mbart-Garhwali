# Multilingual Transformer Fine-Tuning for Low-Resource Translation
## English → Garhwali (गढ़वाली)

Fine-tunes **facebook/mbart-large-cc25** on English-Garhwali sentence pairs.
Garhwali is an Indo-Aryan language spoken in the Garhwal region
of Uttarakhand, India 

## Why Garhwali?
- Genuinely low-resource: no standard parallel corpus exists
- Critically endangered: younger generations shifting to Hindi
- Devanagari script (shared with Hindi) makes mBART's hi_IN token a valid proxy
- This project contributes toward preserving a culturally rich language through NLP

## Setup

```bash
pip install -r requirements.txt
```

> **GPU strongly recommended.** mBART-large has ~600M parameters.
> On CPU, training is very slow (use `--skip_training` to test decoding only).
> Google Colab (free T4 GPU) works well.

## Corpus

The project includes a **built-in seed corpus** of ~80 English-Garhwali sentence pairs
(real phrases covering greetings, nature, daily life, agriculture, education).

To use your own data, create `data/garhwali_corpus.csv` with columns:
- `en` — English sentence
- `gbm` — Garhwali translation (Devanagari script)

## Run

```bash
# Full pipeline: fine-tune + decoding comparison
python main.py

# Use your own corpus
python main.py --data data/garhwali_corpus.csv

# Skip training, only run decoding comparison (needs trained model)
python main.py --skip_training

# Translate a sentence (after training)
python inference.py "The mountains are covered in snow."

# Interactive translation mode
python inference.py --interactive

# Compare decoding strategies directly
python scripts/decode_strategies.py
```

## Project Structure

```
mbart_garhwali/
├── main.py                        # Entry point
├── inference.py                   # Translate new sentences
├── requirements.txt
├── data/
│   ├── dataset.py                 # Data loading + seed corpus
│   ├── garhwali_corpus.csv        # (your parallel data goes here)
│   ├── corpus.en                  # Aligned source file (auto-generated)
│   └── corpus.gbm                 # Aligned target file (auto-generated)
├── scripts/
│   ├── tokenize_data.py           # mBART tokenizer + preprocessing
│   ├── train.py                   # Fine-tuning with gradient accumulation
│   └── decode_strategies.py       # Beam search vs top-k/top-p comparison
├── utils/
│   └── metrics.py                 # sacrebleu BLEU computation
└── outputs/
    ├── mbart_garhwali/final/      # Saved fine-tuned model
    └── logs/                      # Training logs
```
