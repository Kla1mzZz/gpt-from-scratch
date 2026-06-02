# GPT From Scratch to ESP32

A character-level GPT transformer trained from scratch in PyTorch, with a full C++ inference engine and planned ESP32 S3 embedded deployment.

**No PyTorch. No ONNX. No dependencies.** Pure C++ inference with custom BPE tokenizer.

---

## Demo

Try the model on Hugging Face: [https://huggingface.co/Kla1mzZ/tiny-llm/tree/main](https://huggingface.co/Kla1mzZ/tiny-llm/tree/main)

---

## What's Inside

- GPT transformer trained from scratch in PyTorch on tiny-shakespeare
- Custom BPE tokenizer written from scratch (train, encode, decode, save, load)
- Full C++ inference engine — no PyTorch, no external ML libraries
- INT8 quantization (in progress)
- ESP32 S3 embedded deployment (in progress)

---

## Architecture

| Parameter     | Value |
|---------------|-------|
| Model         | GPT (decoder-only transformer) |
| Layers        | 6     |
| Heads         | 6     |
| Embedding dim | 384   |
| Block size    | 256   |
| Vocab size    | 2000 (BPE) |
| Parameters    | ~12M  |

---

## Training Results

| Model       | Loss  | Iterations |
|-------------|-------|------------|
| Char-level  | 0.58  | 7900       |
| BPE (2000)  | 0.21  | 4000       |

BPE tokenizer achieves **4.75x compression** (19 chars → 4 tokens for "thou shall not pass").

![Training Loss](assets/training_loss.png)

---

## C++ Inference Performance

Tested on CPU, compiled with `-O3`:

```
Generation time:  936 ms
Performance:      128 tokens/sec
```

---

## Generated Output

Prompt: `Once upon a time`

```
ward ted,
If ever hence and justice
To help my soul is most laws.
And amends your brothern contraitor, brothers,
QUEEN ELIZABETH:
Farewell, good Cound
Tell him; but this wayward by here,
At his by any meaning themselves, force,
Affections,
```

---

## Project Structure

```
├── src/                    # Python training code
│   ├── model.py            # GPT model (PyTorch)
│   ├── tokenizer.py        # BPE tokenizer
│   ├── dataset.py          # Dataset
│   └── train.py            # Training loop
├── cpp/                    # C++ inference engine
│   ├── main.cpp            # Entry point
│   ├── model.cpp           # Forward pass
│   ├── model.h
│   ├── tokenizer.cpp       # BPE tokenizer (C++)
│   ├── tokenizer.h
│   ├── backend.cpp         # Math ops (matmul, softmax, layernorm, gelu)
│   └── backend.h
├── assets/
│   └── training_loss.png
└── models/                 # Trained weights (see Hugging Face)
```

---

## Build & Run

**Requirements:** g++ with C++17 support

```bash
# Build
g++ -O3 main.cpp backend.cpp model.cpp tokenizer.cpp -o inference

# Run
./inference.exe --prompt "Once upon a time" --max_tokens 120 --temperature 0.7
```

**Output:**
```
[Loading] Loading weights from: ../models/2_bpe/weights.bin ... Done.
[Loading] Loading tokenizer from: ../models/2_bpe/vocab.json ... Done.
Generating 120 tokens (temp=0.7)...
Generation time: 936 ms
Performance:     128.205 tokens/sec
```

---

## Roadmap

- [x] GPT transformer in PyTorch
- [x] Custom BPE tokenizer from scratch
- [x] Character-level vs BPE training comparison
- [x] C++ inference engine (no dependencies)
- [x] Temperature sampling
- [ ] INT8 quantization in C++
- [ ] INT4 quantization in C++
- [ ] ESP32 S3 deployment
- [ ] Benchmark: float32 vs INT8 vs INT4 speed and size

---

## Why This Project

Most ML projects wrap existing APIs. This one goes deeper:

- Transformer architecture implemented line by line
- BPE tokenizer built from scratch without libraries
- C++ inference written without PyTorch or ONNX
- Target: running a language model on a microcontroller with 512KB RAM

---

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Andrej Karpathy — nanoGPT](https://github.com/karpathy/nanoGPT)
- [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909)