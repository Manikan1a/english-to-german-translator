# English-to-German Neural Machine Translation

An end-to-end Neural Machine Translation (NMT) system implemented from scratch using PyTorch. This project explores the evolution of recurrent neural network architectures for sequence-to-sequence translation and evaluates their performance on the Multi30k dataset.

## Model Architectures

- Vanilla RNN Encoder-Decoder
- LSTM Encoder-Decoder
- LSTM Encoder-Decoder with Bahdanau Attention

All three architectures were implemented and trained without using pretrained translation models.

## Dataset

The Multi30k English-German parallel corpus was used for training and evaluation.

| Split | Sentence Pairs |
|---|---:|
| Training | 29,000 |
| Validation | 1,014 |
| Testing | 1,000 |

## Model Performance

| Metric | Vanilla RNN | LSTM | LSTM + Attention |
|---|---:|---:|---:|
| BLEU Score ↑ | 2.56 | 20.88 | **28.58** |
| Perplexity ↓ | 35.20 | 9.58 | **6.91** |
| Validation Loss ↓ | ~4.06 | 3.5289 | **3.0735
