# Task 1.1 — Modernizing the Machine Translation Model

English → French neural machine translation, built on top of the workshop notebook. The original version used random (frequency-based) embeddings; this version swaps that out for pre-trained FastText vectors and adds proper BLEU/ROUGE evaluation on top of the existing BiLSTM + attention architecture.

## Approach

The goal wasn't to redesign the model from scratch — it was to take the workshop pipeline and upgrade one specific piece of it: the word embeddings. Everything else (the BiLSTM encoder, the Luong attention, the LSTM decoder, teacher forcing, early stopping) stayed as it was. The idea is to isolate the effect of the embedding change rather than mixing it with a bunch of unrelated architecture changes.

What changed:
- `nn.Embedding` initialized randomly → `nn.Embedding.from_pretrained()` loaded with FastText 300-dimensional vectors
- Added corpus-level BLEU-1 through BLEU-4
- Added ROUGE-1, ROUGE-2, and ROUGE-L (precision/recall/F1)

Dataset: the Anki/Tatoeba English-French sentence pairs (same source as the PyTorch seq2seq tutorial), ~136K pairs after cleaning.

## Why FastText

I picked FastText over Word2Vec/GloVe mainly because of how it's built. Instead of learning one vector per whole word, it breaks each word into character n-grams and represents the word as the sum of those n-gram vectors. So "running" and "run" share sub-word chunks even though they're different tokens, which matters a lot for French — a language with heavy conjugation and gendered word forms that Word2Vec/GloVe would just treat as unrelated vocabulary items.

The other practical reason: pre-trained FastText vectors exist for both English and French out of the box, and the vectors are well-established (trained on Wikipedia + news data, 300 dimensions).

**One honest caveat worth flagging:** the pre-trained vectors used here (`fasttext-wiki-news-subwords-300` via gensim) are the pre-computed word-vector table, not the full FastText model with the n-gram hashing needed to generate vectors for genuinely unseen words. So words that exist in that ~1M-word table get real FastText vectors; words that don't (name coverage was 99.5% for English and 68.6% for French, mostly rarer inflected French forms) fall back to a random vector, same as the baseline. Coverage was high enough that this didn't hurt results, but it's not the "true" sub-word OOV handling FastText is known for — that would need the actual `.bin` model, which is a multi-gigabyte download and wasn't worth it for the gain here.

## Architecture

Nothing changed here from the workshop version — the point was to keep this fixed and only touch the embeddings.

**Encoder:** a bidirectional LSTM. It reads the English sentence forward and backward at the same time, so every word's representation carries context from both directions. The two directions are concatenated, giving hidden states of size 512 (256 per direction).

**Attention (Luong / dot-product):** at every decoding step, the decoder compares its current state against every encoder output using a dot product, turns those scores into weights with softmax, and takes a weighted sum of the encoder outputs as a "context vector." This is what lets the decoder look back at the relevant part of the source sentence instead of relying on a single compressed representation of the whole input — which is the usual bottleneck in plain seq2seq models.

**Decoder:** an LSTM that takes the previous French word (with FastText embeddings) plus the attention context at each step, and predicts the next word.

## Preprocessing and training

Preprocessing is fairly standard: lowercase everything, expand contractions in both languages (`I'm` → `i am`, `c'est` → `ce est`), strip out anything that isn't a letter or an accented character, collapse extra whitespace, then build a 10,000-word vocabulary per language with `<pad>`, `<unk>`, `<start>`, `<end>` reserved. Sentences are capped at 40 tokens.

Split: 10% held out for test, then the remaining 90% split again 90/10 into train/validation. That worked out to 110,031 train / 12,226 validation / 13,585 test sentences.

Training setup:

| Setting | Value |
|---|---|
| Embedding dim | 300 (FastText) |
| Encoder hidden | 256 per direction (512 total) |
| Decoder hidden | 512 |
| Batch size | 64 |
| Max epochs | 15 |
| Learning rate | 0.001 (Adam) |
| LR schedule | ReduceLROnPlateau (factor 0.5, patience 1) |
| Dropout | 0.2 |
| Gradient clipping | 1.0 |
| Early stopping patience | 3 epochs |

Teacher forcing is used during training — the decoder gets fed the actual previous French word instead of its own (possibly wrong) prediction, which makes training converge a lot faster.

Training ran on a Kaggle T4 GPU and stopped early at epoch 9 (best validation loss 1.1653), taking about 20 minutes total.

## Evaluation metrics

**BLEU** checks how many of the n-grams in the model's output actually show up in the reference translation — it's a precision-style metric, with a penalty applied if the model produces suspiciously short outputs to game the score. BLEU-1 through BLEU-4 look at unigrams up to 4-grams; BLEU-4 is the one usually quoted for MT quality, and anything above ~0.30 is generally considered a reasonable result for a neural model.

**ROUGE** is the flip side — it checks how much of the reference sentence is covered by the model's output, so it's recall-oriented. ROUGE-L specifically looks at the longest common subsequence, which captures word order and sentence structure rather than just overlapping words.

Using both gives a more complete picture: BLEU tells you whether the words the model produced are actually correct, ROUGE tells you whether it captured the full meaning of the reference rather than a partial translation.

## Results

Evaluated on the full 13,585-sentence test set:

| Metric | Score |
|---|---|
| BLEU-1 | 0.6527 |
| BLEU-2 | 0.5538 |
| BLEU-3 | 0.4741 |
| BLEU-4 | 0.4086 |
| ROUGE-1 (P / R / F1) | 0.6851 / 0.6565 / 0.6636 |
| ROUGE-2 (P / R / F1) | 0.4951 / 0.4746 / 0.4794 |
| ROUGE-L (P / R / F1) | 0.6756 / 0.6474 / 0.6545 |

BLEU-4 came in at 0.41, above the 0.30 mark that's usually considered decent for this kind of model, and ROUGE-L F1 of 0.65 suggests the model is generally capturing sentence structure reasonably well, not just guessing individual words correctly.

Looking through sample translations, a few patterns stood out:
- A lot of the "wrong" translations aren't actually wrong — they're valid paraphrases that just don't match the reference's exact wording. For example, the model translated "hurry up guys" as *"dépêchez vous les mecs"* while the reference was *"magnez vous les mecs"* — same meaning, different register/slang, and BLEU scored it near zero even though it's a fine translation. This is a known limitation of n-gram overlap metrics, not really a model failure.
- Verb tense and mood sometimes drift — e.g. producing a conditional form ("aurait aimé") where the reference used a simpler present-tense phrasing ("aimerais"). This tracks with French having a lot more verb forms than English does, which is exactly the kind of thing sub-word embeddings are supposed to help with, though clearly not perfectly here.
- The gap between English FastText coverage (99.5%) and French coverage (68.6%) is worth keeping in mind — the French side is doing more work with randomly-initialized vectors for the words it didn't recognize, which likely explains some of the rougher French outputs.

## Additional techniques

- **Teacher forcing** — sped up convergence noticeably compared to feeding the model's own predictions back in during training.
- **Early stopping** (patience 3) — stopped training at epoch 9 instead of running all 15 epochs, since validation loss had already flattened out.
- **ReduceLROnPlateau** — cut the learning rate automatically when validation loss stopped improving.
- **Gradient clipping** (max norm 1.0) — kept training stable, especially early on when gradients tend to spike.
- **Attention visualization** — plotted the attention weights as a heatmap to sanity-check that the decoder is actually attending to the right source words rather than just memorizing patterns.
- **Fine-tunable embeddings** (`freeze=False`) — the FastText vectors were used as a starting point but allowed to update during training, rather than kept frozen, so the model could adjust them for the translation task specifically.

## How to run

Recommended: Kaggle, with GPU enabled and internet access turned on (needed for the FastText download, which is a ~1GB one-time download). Google Colab with a T4 GPU also works. Running locally without a GPU is possible but will be very slow given the full dataset and 15-epoch training budget — better used for reviewing code than for actually training.

Dependencies: `torch`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `gensim`, `nltk`, `rouge-score`.

## 📁 Project Structure

```
Task1.1/
├── Notebook/
│ └── machine_translation.ipynb # Main notebook — forked & modernized
└── README.md # This file
```

---

## References

- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). *Enriching Word Vectors with Subword Information.*
- Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation.*
- Papineni, K., Roukos, S., Ward, T., & Zhu, W. J. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation.*
- Lin, C. Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.*
- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks.*

---
*MIA AI Team Training '27 — Task 1.1*
