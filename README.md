# GPT-2 Language Model (from Scratch)

A **30.04M-parameter** autoregressive Transformer decoder built from scratch in PyTorch on the Tiny Shakespeare corpus (**338,025** BPE tokens using `gpt2` encoding, split **90%** train / **10%** validation) to benchmark training and inference optimizations.

## Architecture & Parameter Breakdown
- **Layers / Heads / Embedding Dim:** 6 layers, 6 heads, 384 embedding dim, 256 context window
- **Total Parameters:** 30.04M
  - **Embeddings (with weight-tying):** 19.40M (64.6%)
  - **Transformer Blocks:** 10.65M (35.4%)

## Benchmarks (16GB GPU, 400 Training Steps, 150-Token Generation)

### Training: FP32 vs. AMP (FP16)
| Precision | Training Time | Final Val Perplexity | Speedup |
| :--- | :---: | :---: | :---: |
| FP32 | 125.9s | 655.2 | 1.00x |
| AMP (FP16) | 60.9s | 655.1 | **2.07x** |

### Inference: Without vs. With KV-Cache
| Mode | Throughput | Generation Time (150 tokens) | Speedup |
| :--- | :---: | :---: | :---: |
| Without KV-Cache | 97.1 tokens/sec | 1.55s | 1.00x |
| With KV-Cache | 240.3 tokens/sec | 0.62s | **2.48x** |

## Reading the Results
This project measures training and inference speed, not language quality. AMP halves training time with no change in perplexity, and KV-caching speeds up generation.

Validation perplexity stays high (about 655) for a reason found later: the embeddings used PyTorch's default initialization, which made the position embeddings far larger than the token embeddings and drowned the tokens out. The [`v2-init-and-benchmarks`](https://github.com/IshanAgr123/gpt2-from-scratch/tree/v2-init-and-benchmarks) branch fixes this and adds stricter benchmarks and a check that cached and uncached outputs match. It has not been re-run yet, so the numbers above are still from the original version.

## How to Run
Open `gpt2_from_scratch.ipynb` in Google Colab with a GPU runtime (results above are from a Tesla T4) and run the cells in order. The notebook downloads the dataset itself.
