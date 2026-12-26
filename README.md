# English-to-German Neural Machine Translation

An end-to-end Neural Machine Translation (NMT) system implemented from scratch using PyTorch, comparing three recurrent neural network architectures on the Multi30k dataset.

## Model Architectures

- Vanilla RNN Encoder-Decoder
- LSTM Encoder-Decoder
- LSTM Encoder-Decoder with Bahdanau Attention

All three architectures were implemented and trained without pretrained translation models.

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
| BLEU Score | 2.56 | 20.88 | **28.58** |
| Perplexity | 35.20 | 9.58 | **6.91** |
| Validation Loss | ~4.06 | 3.5289 | **3.0735** |
| Parameters | 8.34M | 10.70M | 18.31M |
| Inference Time | 6.87 ms | 59.85 ms | 14.17 ms |

Inference times were measured on an NVIDIA T4 GPU for the Vanilla RNN and attention models, and CPU for the standard LSTM. Therefore, latency results are not directly comparable.

## Key Results

- Achieved a BLEU score of 28.58 using Bahdanau Attention.
- Improved BLEU by 36.9% compared to the standard LSTM.
- Achieved approximately 11.17x higher BLEU than the Vanilla RNN baseline.
- Reduced perplexity by 80.4% compared to the Vanilla RNN.
- Achieved an average inference latency of 14.17 ms per sentence on an NVIDIA T4 GPU.

## Sample Translations

| English Input | German Prediction |
|---|---|
| A man is riding a bicycle. | ein mann fährt auf einem fahrrad . |
| A dog is running through the grass. | ein hund läuft durchs gras . |
| Two children are playing in a park. | zwei kinder spielen in einem park . |
| A woman is wearing a red dress. | eine frau trägt ein rotes kleid . |
| A man is playing a guitar. | ein mann spielt gitarre . |

## Implementation Details

- Custom tokenization and vocabulary construction
- Dynamic padding and batching
- Packed sequence processing
- Encoder-decoder architecture
- Teacher forcing
- Bahdanau additive attention
- Attention padding masks
- Gradient clipping
- Model checkpointing
- Greedy decoding
- Corpus-level BLEU and perplexity evaluation

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Embedding Dimension | 256 |
| Hidden Dimension | 512 |
| Batch Size | 32 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | Cross-Entropy Loss |
| Teacher Forcing Ratio | 0.5 |
| Epochs | 10 |
| Gradient Clipping | 1.0 |

## Tech Stack

- Python
- PyTorch
- spaCy
- Pandas
- SacreBLEU
- Google Colab
- NVIDIA T4 GPU

## Repository Contents

- Original Jupyter notebook containing the complete implementation, experimentation, training and evaluation.
- translation_config.pkl: Serialized English and German vocabularies and model configuration.

## Limitations

- The dataset primarily contains image-caption-style sentences, limiting generalization to other domains.
- Rare words are represented using unknown tokens.
- Inference uses greedy decoding rather than beam search.
- Overfitting was observed during later training epochs.
- The original Vanilla RNN checkpoint is unavailable, but its previously recorded results are retained for comparison.
- Trained model weights are not currently included in the repository.
- Dataset paths in the notebook may need to be updated before execution.

## Conclusion

The experimental results demonstrate the effectiveness of LSTM architectures and additive attention in improving neural machine translation.

Bahdanau Attention achieved the strongest translation performance among the three implemented architectures, demonstrating the benefits of dynamically accessing source sequence information during decoding.
