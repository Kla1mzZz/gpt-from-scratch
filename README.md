<div align="center">

# 🧠 GPT From Scratch → ESP32

**A fully hand-built GPT transformer — trained in Python, running in C++, deploying to a microcontroller.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![C++](https://img.shields.io/badge/C++-17-00599C?logo=cplusplus)](https://isocpp.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C?logo=pytorch)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_Model-Hugging_Face-yellow)](https://huggingface.co/Kla1mzZ/tiny-llm/tree/main)

*No PyTorch at runtime. No ONNX. No ML libraries. Just math, memory, and C++.*

</div>

---

## 📖 What Is This?

Most ML projects call `model.generate()` and stop there.

This project goes all the way down:

1. **Designed** a GPT decoder-only transformer in PyTorch from scratch — every layer, every operation
2. **Built** a BPE tokenizer from scratch — training, encoding, decoding, serialization
3. **Trained** on tiny-shakespeare and measured the difference between char-level and BPE
4. **Ported** the entire inference pipeline to C++ with zero ML dependencies
5. **Targeting** ESP32 S3 (512KB RAM) with INT8 quantization

The goal: understand every number that flows through a language model, from training loss to tokens-per-second on bare metal.

---

## ⚡ Quick Start

```bash
# Build (requires g++ with C++17)
g++ -O3 main.cpp backend.cpp model.cpp tokenizer.cpp -o inference

# Run
./inference --prompt "Once upon a time" --max_tokens 120 --temperature 0.7
```

**Output:**
```
[Loading] Loading weights ... Done.
[Loading] Loading tokenizer (vocab: 2000, merges: 1935) ... Done.

Generating 120 tokens (temp=0.7)...

--- Generated Result ---
ward ted,
If ever hence and justice
To help my soul is most laws.
And amends your brothern contraitor, brothers,
QUEEN ELIZABETH:
Farewell, good Cound
Tell him; but this wayward by here,
At his by any meaning themselves, force,
Affections,
------------------------

Generation time:  936 ms
Performance:      128.2 tokens/sec
```

🤗 **Try it online:** [Hugging Face Space](https://huggingface.co/Kla1mzZ/tiny-llm/tree/main)

---

## 🏗️ Architecture

### Model

| Parameter     | Value                          |
|---------------|-------------------------------|
| Architecture  | GPT (decoder-only transformer) |
| Layers        | 6                              |
| Attention heads | 6                            |
| Embedding dim | 384                            |
| Context length | 256 tokens                   |
| Vocab size    | 2000 (BPE)                     |
| Parameters    | ~12M                           |
| Positional encoding | Learned embeddings       |
| Normalization | LayerNorm (pre-norm)           |
| Activation    | GELU                           |

### C++ Inference Engine

The inference engine is written entirely from scratch in C++ with no ML dependencies.

Every operation is implemented manually:

| Operation     | File            | Notes                                      |
|---------------|-----------------|--------------------------------------------|
| `matmul`      | `backend.cpp`   | Cache-friendly row-pointer implementation  |
| `softmax`     | `backend.cpp`   | Numerically stable (max subtraction)       |
| `layernorm`   | `backend.cpp`   | Full mean/variance normalization           |
| `gelu`        | `backend.cpp`   | tanh approximation                         |
| Forward pass  | `model.cpp`     | Embedding → Blocks → LayerNorm → LM Head   |
| BPE tokenizer | `tokenizer.cpp` | Load vocab.json, encode/decode             |

---

## 📊 Training Results

### Loss Curves

| Model          | Final Loss | Iterations | Notes                    |
|----------------|-----------|------------|--------------------------|
| Char-level GPT | 0.58      | 7,900      | Baseline                 |
| BPE GPT        | **0.21**  | 4,000      | 2.8x better, 2x faster   |

![Training Loss](assets/training_loss.png)

BPE converges faster and achieves lower loss because the model learns word-level patterns instead of character-by-character assembly.

### BPE Tokenizer Compression

```
Input:    "thou shall not pass"  →  19 characters
Encoded:  [185, 784, 136, 1885]  →  4 tokens

Compression ratio: 4.75x
```

The tokenizer learned Shakespeare-specific tokens like `"QUEEN MARGARET:\n"` as a single token — exactly what BPE is designed to do.

### Generated Text Comparison

**Char-level (iter 7900, loss 0.58):**
```
some say o'er in his aben's mablice,
And all your wordship drivinings, then am I
```

**BPE (iter 4000, loss 0.21):**
```
MENENIUS: Come, go to prepare you the old corse
CORIOLANUS: He makes my father will to access
```

---

## ⚙️ C++ Performance

Tested on CPU, no GPU, compiled with `-O3`:

```
Platform:        x86 CPU
Compiler:        g++ -O3
Precision:       float32
Generation time: 936 ms (120 tokens)
Throughput:      128.2 tokens/sec
```

---

## 📁 Project Structure

```
gpt-from-scratch-to-esp32/
│
├── src/                        # Python — training pipeline
│   ├── model.py                # GPT transformer (PyTorch)
│   ├── tokenizer.py            # BPE tokenizer from scratch
│   ├── dataset.py              # PyTorch Dataset + DataLoader
│   ├── train.py                # Training loop with logging
│   └── config.py               # Hyperparameters
│
├── cpp/                        # C++ — inference engine
│   ├── main.cpp                # CLI entry point (--prompt, --temp, --max_tokens)
│   ├── model.cpp               # Full forward pass
│   ├── model.h
│   ├── backend.cpp             # Math: matmul, softmax, layernorm, gelu
│   ├── backend.h
│   ├── tokenizer.cpp           # BPE encode/decode from vocab.json
│   └── tokenizer.h
│
├── assets/
│   └── training_loss.png       # Training loss curve
│
├── models/                     # Weights (see Hugging Face)
│   ├── 1_tokenizer/            # Char-level model
│   └── 2_bpe/                  # BPE model
│
└── datasets/
    └── tiny-shakespeare.txt
```

---

## 🗺️ Roadmap

**Training**
- [x] GPT transformer from scratch (PyTorch)
- [x] Custom BPE tokenizer from scratch
- [x] Char-level vs BPE training comparison
- [x] Temperature / top-k / top-p sampling

**C++ Inference**
- [x] Full inference engine with zero ML dependencies
- [x] Custom matmul, softmax, layernorm, gelu
- [x] BPE tokenizer in C++ (load vocab.json)
- [x] 128 tokens/sec on CPU

**Optimization & Embedded**
- [ ] INT8 quantization in C++
- [ ] INT4 quantization in C++
- [ ] Benchmark: float32 vs INT8 vs INT4 (size + speed)
- [ ] ESP32 S3 deployment (512KB RAM target)
- [ ] Inference on microcontroller demo video

---

## 🔬 Key Design Decisions

**Why C++ with raw `float*` instead of `std::vector`?**

The target platform is ESP32 S3 with 512KB RAM. `std::vector` adds heap fragmentation overhead that's unacceptable on a microcontroller. Raw pointers give deterministic memory layout and direct control over allocation.

**Why GPT and not Llama architecture?**

Llama uses RMSNorm and RoPE embeddings. GPT uses LayerNorm and learned positional embeddings — two different approaches with different tradeoffs. This project implements GPT specifically to understand those differences rather than copying a reference implementation.

**Why BPE from scratch?**

Most projects use `tiktoken` or HuggingFace tokenizers. Writing BPE from scratch (pair frequency counting, iterative merges, vocab serialization) exposes exactly what tokenization does and why compression ratio matters for context length.

---

## 📚 References

- [Attention Is All You Need — Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)
- [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165)
- [Neural Machine Translation with Subword Units (BPE) — Sennrich et al.](https://arxiv.org/abs/1508.07909)
- [Andrej Karpathy — nanoGPT](https://github.com/karpathy/nanoGPT)
- [Andrej Karpathy — llama2.c](https://github.com/karpathy/llama2.c)

---

<div align="center">

Built from scratch. Every weight, every operation, every token.

</div>