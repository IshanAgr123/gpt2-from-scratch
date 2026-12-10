# GPT-2 Language Model (from Scratch)

A **30.04M-parameter** autoregressive Transformer decoder built from scratch in PyTorch on the Tiny Shakespeare corpus (**338,025** BPE tokens using `gpt2` encoding, split **90%** train / **10%** validation) to benchmark training and inference optimizations[cite: 10].

## Architecture & Parameter Breakdown
- **Layers / Heads / Embedding Dim:** 6 layers, 6 heads, 384 embedding dim, 256 context window[cite: 10]
- **Total Parameters:** 30.04M[cite: 10]
  - **Embeddings (with weight-tying):** 19.40M (64.6%)[cite: 10]
  - **Transformer Blocks:** 10.65M (35.4%)[cite: 10]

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