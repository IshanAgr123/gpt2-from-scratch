# GPT-2 Language Model (from Scratch)

A **30.04M-parameter** GPT-2 style Transformer decoder built from scratch in PyTorch and trained on Tiny Shakespeare (338,025 BPE tokens, 90% train / 10% validation), to measure what mixed precision and KV-caching do for speed.

## Architecture
- 6 layers, 6 heads, 384 embedding dimension, 256-token context, tied input and output embeddings
- 19.40M parameters in embeddings (64.6%) and 10.65M in Transformer blocks (35.4%)

## Training: FP32 vs Mixed Precision
400 steps on a Tesla T4. Only training steps are timed, and perplexity covers the whole validation split.

| Precision | Time per Step | Best Validation Perplexity | Speedup |
| :--- | :---: | :---: | :---: |
| FP32 | 268.3 ms | 132.3 | 1.00x |
| AMP (FP16) | 124.0 ms | 131.8 | **2.16x** |

## Inference: Without vs With KV-Cache
Generating 16 sequences at once, median of 9 runs, tokens per second per sequence:

| New Tokens | No Cache | KV-Cache | Speedup |
| :---: | :---: | :---: | :---: |
| 50 | 121.1 | 219.0 | 1.81x |
| 100 | 79.1 | 219.5 | 2.78x |
| 200 | 51.0 | 215.8 | **4.23x** |

- **The gain grows with length**, because without a cache the model reprocesses the whole sequence for every new token.
- **The comparison is fair:** both sides compute output scores for the last position only. Without that, the no-cache side does needless work and the speedup looks like 9.65x.
- **For a single sequence the gain is small and noisy** on this GPU (0.95x to 1.63x), because the model is small enough that recomputing is cheap.
- **Cached and uncached outputs match:** the largest logit difference is 1e-5.

## What Changed From the First Version
The first version reached a validation perplexity of only 655. PyTorch's default embedding initialization made the position embeddings about 34x larger than the token embeddings, which drowned the tokens out. Using GPT-2's initialization brought perplexity down to 132 with the same training budget.

The model is still small and briefly trained, so its text has Shakespeare's shape but does not make much sense.

## How to Run
Open `gpt2_from_scratch.ipynb` in Google Colab with a GPU runtime and run the cells in order. The notebook downloads the dataset itself.
