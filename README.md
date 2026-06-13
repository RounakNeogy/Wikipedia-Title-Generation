# 25CS60R55 — Assignment 3: Wikipedia Title Generation

Sequence-to-sequence models for automatic Wikipedia article title generation from article body text.

## Overview

Given a Wikipedia article's body text, generate its title. The pipeline covers text preprocessing (Task A) and several encoder-decoder architectures trained and evaluated with ROUGE metrics (Task B).

## Files

| File | Description |
|---|---|
| `taskA.ipynb` | Preprocessing pipeline — cleans raw CSV data and produces tokenized splits |
| `taskB.ipynb` | Model training and evaluation — all seq2seq variants |
| `25CS60R55_Assignment_3_Report.pdf` | Written report |

## Task A — Preprocessing

**Input:** `train.csv`, `test.csv` (Wikipedia article title + body text)

**Steps applied in order:**
1. Sample 5 000 training examples; hold out 500 as validation
2. Unicode normalization → ASCII-only lowercasing
3. Replace sentence-ending punctuation (`.`, `!`, `?`) with a `<sent>` boundary token
4. Remove all non-alphanumeric characters
5. Remove English stopwords (NLTK)
6. Lemmatize remaining tokens (WordNet)
7. Drop tokens of length ≤ 1 and pure digit tokens; truncate source to 320 tokens, target to 24 tokens

**Output splits:**

| Split | Rows | Avg source len | Avg target len |
|---|---|---|---|
| train | 4 500 | 298.2 | 2.1 |
| val | 500 | 299.8 | 2.1 |
| test | 100 | 300.6 | 2.3 |

## Task B — Seq2Seq Models

### Setup

- Vocabulary: tokens appearing in ≥ 1% of training documents (plus all title tokens) → **6 758 tokens**
- Embeddings: 300-d GloVe (`glove.6B.300d.txt`)
- Special tokens: `<pad>`, `<unk>`, `<bos>`, `<eos>`, `<sent>`
- Batch size: 32; optimizer: Adam; LR scheduler: ReduceLROnPlateau (patience = 1)
- Training: 10 epochs, teacher-forcing starting at 0.7 decaying by 0.95/epoch, gradient clipping at 1.0
- Loss: NLL (label-smoothed variant available)

### Architectures

**EncoderRNN** — bidirectional GRU; forward/backward hidden states concatenated and projected to `hidden_dim` via a linear bridge.

**DecoderRNN** — single unidirectional GRU; projects hidden state to vocabulary logits at each step.

**HierEncoderRNN (Task 6)** — word-level bidirectional GRU followed by a sentence-level GRU. Sentence representations are formed by mean-pooling word states between consecutive `<sent>` tokens. The final hidden state averages word-level and sentence-level representations.

**Decoder2RNN (Task 7)** — two stacked unidirectional GRUs; second GRU output is projected to vocabulary.

**Seq2seqAttention (Extra)** — Bahdanau-style dot-product attention. Encoder produces key vectors; at each decoding step the context vector is the attention-weighted sum of encoder outputs, concatenated with the decoder input embedding before the GRU.

### Decoding

- **Greedy:** argmax token at each step; stops at `<eos>`.
- **Beam search (k = 3):** maintains top-k hypotheses; stops when all beams emit `<eos>`.

### Hyperparameter Search

Three configurations were compared over 3 warm-up epochs; best selected by validation ROUGE-L:

| LR | Batch | Val ROUGE-L |
|---|---|---|
| **1e-3** | **32** | **0.178** ← selected |
| 8e-4 | 32 | 0.170 |
| 5e-4 | 64 | 0.124 |

### Results (test set)

| Model | Accuracy | ROUGE-1 | ROUGE-2 | ROUGE-L | Train time (s) |
|---|---|---|---|---|---|
| **Decoder2 (Task 7)** | **0.442** | **0.213** | 0.031 | **0.213** | 154 |
| Hierarchical Encoder (Task 6) | 0.399 | 0.193 | 0.020 | 0.193 | 631 |
| Baseline (Task B1) | 0.399 | 0.189 | **0.034** | 0.189 | 142 |
| Beam Search (Task 8) | 0.393 | 0.179 | **0.034** | 0.179 | 142 |
| Attention (Extra) | 0.381 | 0.160 | 0.031 | 0.160 | 182 |
| GloVe (Task 5) | 0.370 | 0.144 | 0.030 | 0.144 | 143 |
| Bonus (Hier + Dec2 + GloVe + LS) | 0.376 | 0.125 | 0.025 | 0.125 | 639 |
| All improvements (beam) | 0.342 | 0.099 | 0.020 | 0.099 | 639 |

**Key observations:**
- The two-stacked decoder (Decoder2) was the single biggest improvement (+2.4 ROUGE-L over baseline).
- Hierarchical encoding improved by +0.4 ROUGE-L at ~4× the training cost.
- GloVe embeddings *hurt* performance — the frozen vocabulary likely had poor coverage of Wikipedia-specific terminology after preprocessing.
- Beam search did not outperform greedy decoding; on this short-target task (avg 2.1 tokens), greedy was sufficient.
- Combining all improvements degraded performance, likely due to optimization difficulty from compounding slow-training components.

## Requirements

```
torch
pandas
numpy
nltk
rouge-score
```

The notebooks are designed to run on Google Colab with Google Drive mounted at `/content/drive/MyDrive/nlp_assignment/`.

Expected Drive layout:
```
nlp_assignment/
├── train.csv
├── test.csv
├── glove.6B.300d.txt
└── processed_data/          ← created by Task A
    ├── train_processed.csv
    ├── val_processed.csv
    └── test_processed.csv
```

## Reproducibility

All experiments use `SEED = 42` applied to Python `random`, NumPy, and PyTorch (including CUDA).
