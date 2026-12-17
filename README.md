# InferenceGPT

**GPT-2 (124M) inference written from scratch in C++20**, in the `gpt_inference` repo. No PyTorch, no ONNX, no BLAS. Every part of the model is hand-written: the tokenizer, layer norm, multi-head causal attention, the MLP with GELU, the tied LM head and top-k sampling. Text streams to your terminal token by token as it is generated.

It is a learning project: the whole model lives in one readable file (`inference/main.cc`), so you can follow a prompt all the way from raw text to the next predicted word.

---

## Table of contents

1. [How it works at a glance](#1-how-it-works-at-a-glance)
2. [Repository layout](#2-repository-layout)
3. [Prerequisites](#3-prerequisites)
4. [Quick start](#4-quick-start)
5. [Using the program](#5-using-the-program)
6. [Concepts explained](#6-concepts-explained)
7. [Code map](#7-code-map)
8. [Model configuration](#8-model-configuration)
9. [Customizing](#9-customizing)
10. [Performance and limitations](#10-performance-and-limitations)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. How it works at a glance

The project has two stages. A one-time **export** step turns the Hugging Face model into plain text files. The **inference** program then reads those files and generates text.

```mermaid
flowchart LR
    subgraph EXPORT["Stage 1: export (Python, run once)"]
        HF["Hugging Face<br/>gpt2 model"] --> PY["modelLoader/main.py"]
        PY --> TXT["weights/*.txt<br/>one file per parameter"]
        PY --> TOK["weights/tokenizer/<br/>tokenizer.json"]
    end

    subgraph INFER["Stage 2: inference (C++, run any time)"]
        BIN["inference/main.cc<br/>(compiled to ./gpt2)"]
    end

    TXT --> BIN
    TOK --> BIN
    USER(["You: prompt + number of tokens"]) --> BIN
    BIN --> OUT(["Streamed text in the terminal"])
```

The generation loop that runs for every new token:

```mermaid
flowchart TD
    A(["Prompt text"]) --> B["tokenize()<br/>text to token ids"]
    B --> C["forwardModel()<br/>embeddings + 12 transformer blocks + final layer norm"]
    C --> D["logitsForLastToken()<br/>score all 50,257 vocabulary entries"]
    D --> E["sampleTopK()<br/>keep top 40, apply temperature, sample"]
    E --> F["Append new token id to the sequence"]
    F --> G["detokenize() and print immediately"]
    G --> H{"Reached the token limit,<br/>1024 context, or endoftext?"}
    H -- "No" --> C
    H -- "Yes" --> I(["Done, ask for next prompt"])
```

---

## 2. Repository layout

```
gpt_inference/
├── inference/
│   ├── main.cc               # the whole model: tokenizer, transformer, sampling, REPL
│   ├── Makefile              # make run from this directory
│   └── include/json.hpp      # nlohmann/json (single-header JSON parser)
├── modelLoader/
│   ├── main.py               # exports HF GPT-2 weights + tokenizer to ../weights
│   ├── pyproject.toml        # Python deps (torch, transformers), for uv or pip
│   ├── uv.lock
│   └── .python-version       # 3.12
├── weights/
│   ├── tokenizer/            # tokenizer.json + tokenizer_config.json (tracked in git)
│   └── *.txt                 # parameter dumps (generated, ~1.4 GB, git-ignored)
├── Makefile                  # make run: compile and start the prompt
├── .clangd                   # editor config: C++20, include path, warnings
└── .gitignore
```

| Path | Purpose |
|---|---|
| `inference/` | The C++ inference engine |
| `modelLoader/` | Python script that dumps the pretrained weights to text |
| `weights/` | Where weights and tokenizer files live. The `.txt` files are not in git, you generate them |

---

## 3. Prerequisites

| Needed for | Requirement |
|---|---|
| Building and running | `make`, and `g++` with C++20 support (GCC 10 or newer; `std::span` needs GCC 10+) |
| Exporting weights (once) | Python 3.12, plus `torch` and `transformers` |
| Disk space | About 1.4 GB for the weight text files, plus the downloaded model cache |
| Internet | Needed once to download `gpt2` from Hugging Face |

---

## 4. Quick start

```mermaid
flowchart LR
    S1["1. Clone"] --> S2["2. Export weights<br/>(Python, once)"] --> S3["3. make run"]
```

### Step 1: clone

```bash
git clone https://github.com/dograhimanshu/gpt_inference
cd gpt_inference
```

### Step 2: export the weights (one time)

Run this **from inside `modelLoader/`**, because the script writes to `../weights/`.

With `uv` (the repo ships a `pyproject.toml` and `uv.lock`):

```bash
cd modelLoader
uv sync
uv run python main.py
```

Or with plain `venv` and `pip`:

```bash
cd modelLoader
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers
python main.py
```

It prints every parameter name and shape as it writes it, and you end up with files such as `weights/transformer.wte.weight.txt` and `weights/transformer.h.0.attn.c_attn.weight.txt`, plus `weights/tokenizer/`.

### Step 3: run

`make run` works from the repo root or from `inference/`. Either way it compiles the program and opens the prompt.

```bash
make run
```

`make build` compiles without starting it. `make clean` removes the binary.

---

## 5. Using the program

On start-up it loads the tokenizer, then all weights (this takes a while because the weights are text, see [Performance](#10-performance-and-limitations)). After that you get a prompt loop:

```text
tokenizer loaded: vocab=50257 merges=50000
loading embedding weights...
loading layer 0...
...
weights loaded.
prompt (empty to quit): The meaning of life is
num tokens: 40
The meaning of life is ...generated text streams here...

prompt (empty to quit):
```

- **prompt:** the text to continue. Press Enter on an empty line to quit.
- **num tokens:** how many new tokens to generate (must be a positive number).
- Generation stops early if the model emits `<|endoftext|>` or the sequence reaches 1024 tokens.
- Sampling is random, so the same prompt gives different output each run.

### Try a short prompt

After `make run` prints `weights loaded.`, type a sentence and a small token count:

```text
prompt (empty to quit): The meaning of life is
num tokens: 20
```

Generated text follows the prompt, then the prompt comes back. Press Enter on an empty line to quit. The first start is slow because the program reads about 1.4 GB of text weights. A count of 10–20 tokens is enough to confirm it works. The wording changes between runs.

Loading messages go to `stderr` and the generated text goes to `stdout`.

---

## 6. Concepts explained

### 6.1 The GPT-2 model

GPT-2 is a **decoder-only transformer**. Given a sequence of tokens, it predicts a probability for every possible next token. Generating text is just repeating that: predict, pick one, append, repeat.

```mermaid
flowchart TD
    IN["Token ids"] --> EMB["Token embedding (wte)<br/>+ position embedding (wpe)"]
    EMB --> B1["Transformer block 1"]
    B1 --> B2["Transformer block 2"]
    B2 --> DOTS["... blocks 3 to 11 ..."]
    DOTS --> B12["Transformer block 12"]
    B12 --> LN["Final layer norm (ln_f)"]
    LN --> HEAD["LM head: hidden x wte transposed<br/>(weights shared with the embedding)"]
    HEAD --> LOGITS["Logits: one score per vocabulary entry"]
    LOGITS --> SAMP["Top-k sampling"]
    SAMP --> NEXT(["Next token id"])
```

### 6.2 One transformer block

Each of the 12 blocks has the same structure, with **residual connections** that add the input back to each sub-layer's output (`transformer()` in the code).

```mermaid
flowchart TD
    X["Input x"] --> LN1["LayerNorm (ln_1)"]
    LN1 --> ATT["Multi-head causal self-attention"]
    ATT --> ADD1(("+"))
    X --> ADD1
    ADD1 --> LN2["LayerNorm (ln_2)"]
    LN2 --> MLP["MLP: Linear 768 to 3072, GELU, Linear 3072 to 768"]
    MLP --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["Output"]
```

### 6.3 Multi-head causal attention

Attention lets each token look at earlier tokens to decide what matters. The 768-dim embedding is split across **12 heads of 64 dimensions** each. Every head runs the steps below, then the heads are concatenated and projected (`attention()` and `multiHeadAttention()`).

```mermaid
flowchart LR
    X["Normalized input<br/>(tokens x 768)"] --> Q["Q = x Wq + bq"]
    X --> K["K = x Wk + bk"]
    X --> V["V = x Wv + bv"]
    Q --> S["scores = Q K^T / sqrt(64)"]
    K --> S
    S --> M["causal mask<br/>(future positions = -inf)"]
    M --> SM["softmax per row"]
    SM --> O["weights x V"]
    V --> O
    O --> C["concatenate 12 heads"]
    C --> P["output projection<br/>(c_proj)"]
```

The **causal mask** is what makes it a language model. Token *i* may only attend to tokens 0 to *i*, never the future:

```text
            attends to →   t0   t1   t2   t3
token t0                   ✔    ✘    ✘    ✘
token t1                   ✔    ✔    ✘    ✘
token t2                   ✔    ✔    ✔    ✘
token t3                   ✔    ✔    ✔    ✔
```

### 6.4 Fused QKV weights

Hugging Face stores Q, K and V in one matrix called `c_attn`, of shape `(768, 2304)`, laid out as `[Q | K | V]` side by side. In HF's `Conv1D` convention, weights are stored as `(in, out)` and the layer computes `y = x @ W + b`. The loader (`loadFusedQkv`) splits each row into three 768-wide pieces:

```mermaid
flowchart LR
    W["c_attn.weight<br/>768 rows x 2304 cols"] --> Q["columns 0..767<br/>qWeights"]
    W --> K["columns 768..1535<br/>kWeights"]
    W --> V["columns 1536..2303<br/>vWeights"]
```

### 6.5 Tokenizer (byte-level BPE)

Models work on integer ids, not text. GPT-2 uses **byte-level Byte Pair Encoding**, re-implemented in C++:

```mermaid
flowchart TD
    T["Raw text"] --> PRE["preTokenize()<br/>split into word-like pieces"]
    PRE --> BYTE["Map each byte to a printable unicode char<br/>(buildByteEncoder)"]
    BYTE --> BPE["bpe(): repeatedly merge the<br/>lowest-rank adjacent pair"]
    BPE --> LOOK["Look up each resulting token in the vocab"]
    LOOK --> IDS(["Token ids"])
```

- **Vocab and merges** are read from `weights/tokenizer/tokenizer.json` (50,257 tokens and the ranked merge list).
- **Byte-level** means any input text can be represented, with no "unknown word" problem.
- **Detokenizing** reverses it: ids to token strings, then unicode chars back to raw bytes.

Example of BPE merging, simplified: `l o w e r` → `lo w e r` → `low e r` → `low er` → `lower`, merging the pair with the best rank at each step.

### 6.6 Sampling: temperature and top-k

The model outputs **logits**, raw scores over 50,257 tokens. `sampleTopK()` turns them into a choice:

1. Keep only the **top-k = 40** highest-scoring tokens.
2. Divide the scores by the **temperature = 0.8**, then softmax into probabilities.
3. Randomly draw one token using those probabilities.

| Setting | Effect |
|---|---|
| Lower temperature (e.g. 0.3) | More predictable, repetitive output |
| Higher temperature (e.g. 1.2) | More varied, riskier output |
| Smaller top-k | Fewer candidate words, safer output |
| Larger top-k | More candidate words, more creative output |

### 6.7 Weight export format

`modelLoader/main.py` loads `GPT2LMHeadModel` and writes every parameter to its own file, flattened and space-separated, named after the parameter:

```text
weights/transformer.wte.weight.txt            token embeddings      (50257 x 768)
weights/transformer.wpe.weight.txt            position embeddings   (1024 x 768)
weights/transformer.h.{0..11}.ln_1.{weight,bias}.txt
weights/transformer.h.{0..11}.attn.c_attn.{weight,bias}.txt
weights/transformer.h.{0..11}.attn.c_proj.{weight,bias}.txt
weights/transformer.h.{0..11}.ln_2.{weight,bias}.txt
weights/transformer.h.{0..11}.mlp.c_fc.{weight,bias}.txt
weights/transformer.h.{0..11}.mlp.c_proj.{weight,bias}.txt
weights/transformer.ln_f.{weight,bias}.txt
```

There is no separate LM-head file because GPT-2 **ties** it to the token embedding matrix. The code reuses `wte` for the output scores.

---

## 7. Code map

Everything below is in [`inference/main.cc`](inference/main.cc).

| Area | Functions / types | What it does |
|---|---|---|
| Constants | `EMBEDDING_DIMENSION`, `NUM_LAYERS`, `NUM_HEADS`, ... | Model hyperparameters |
| Weights | `TransformerInput`, `gptWeights` | Hold and load all parameters from the text files |
| Math helpers | `matMul`, `transpose`, `dotProduct`, `addVectors` | Basic linear algebra on `std::vector<float>` |
| Layers | `layerNorm`, `softmax`, `gelu`, `forwardPass` | Core neural-net operations |
| Attention | `attention`, `multiHeadAttention` | Per-head and combined causal attention |
| MLP | `mlp` | Feed-forward layer (768 → 3072 → 768) |
| Block | `transformer` | One full block with residuals |
| Tokenizer | `loadVocab`, `preTokenize`, `bpe`, `tokenize`, `detokenize` | Text ↔ token ids |
| Model | `getTokenEmbedding`, `forwardModel`, `logitsForLastToken` | Full forward pass to logits |
| Sampling | `sampleTopK`, `gpt` | Pick the next token |
| Entry | `main` | Interactive prompt loop |

A good reading order: `main` → `gpt` → `forwardModel` → `transformer` → `multiHeadAttention`.

---

## 8. Model configuration

These are fixed to GPT-2 "small" (`constexpr` values at the top of `main.cc`):

| Parameter | Value |
|---|---|
| Embedding dimension | 768 |
| Layers (blocks) | 12 |
| Attention heads | 12 (64 dims each) |
| MLP hidden size | 3072 (4 × 768) |
| Vocabulary size | 50,257 |
| Context length | 1024 tokens |
| LayerNorm epsilon | 1e-5 |
| Sampling | top-k 40, temperature 0.8 |

---

## 9. Customizing

**Change sampling:** edit these two lines at the top of `main()` and recompile.

```cpp
constexpr int topK = 40;
constexpr float temperature = 0.8f;
```

**Make output repeatable:** replace the random seed with a fixed one.

```cpp
std::mt19937 rng{42};   // instead of std::random_device{}()
```

**Use a different GPT-2 size** (medium, large): change the model name in `modelLoader/main.py` (`"gpt2-medium"`), then update `EMBEDDING_DIMENSION`, `NUM_LAYERS` and `NUM_HEADS` in `main.cc` to match. The MLP and attention code is written in terms of those constants. Medium and larger weights are much bigger and slower to load, and this has not been tested.

**Editor support:** `.clangd` is configured for C++20 with `-Iinference/include`, so clangd-based editors work from the repo root.

---

## 10. Performance and limitations

Be aware of these trade-offs. They are deliberate simplifications for readability:

- **No KV cache.** Every new token re-runs the model over the *entire* sequence, so cost grows as the text gets longer. This is the biggest speed limit.
- **Single-threaded, naive matrix multiplication** with plain loops. Compiling with `-O3` helps, but this is not an optimized math library.
- **Slow start-up.** Weights are ~1.4 GB of text parsed with `>>`, which takes much longer than loading a binary format like safetensors.
- **Memory.** All weights are held in memory as `float`. Expect at least about 0.5 GB of RAM for the model plus working memory.
- **Approximate pre-tokenizer.** `preTokenize()` imitates GPT-2's regex splitting for common Latin text, and its own comment says it matches Hugging Face "loosely". Unusual unicode, punctuation runs or whitespace patterns may tokenize differently from the reference tokenizer.
- **Fixed paths.** Weights and tokenizer are loaded from `../weights/...`, so the program must run from `inference/`.
- **No automated tests** and no comparison harness against the PyTorch output.
- **Not a chat model.** GPT-2 only continues text. It is small and often incoherent, and it does not follow instructions.

No benchmark numbers are given here because none were measured for this README.

---

## 11. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `failed to open ../weights/transformer.wte.weight.txt` | Weights not exported yet, or the binary was started outside `inference/`. Run the export step, then `make run` from the repo root. |
| `failed to open tokenizer.json` | Same two causes. The tokenizer is tracked in git under `weights/tokenizer/`, so check that the folder exists and that you are in `inference/`. |
| Compile errors about `std::span` or `<span>` | Compiler is too old. Use GCC 10+ (GCC 11+ recommended) with `-std=c++20`. |
| `ModuleNotFoundError: transformers` or `torch` | Python dependencies are not installed in the active environment. Activate your venv, or use `uv sync`. |
| Export writes to the wrong place or fails to open files | Run `main.py` from inside `modelLoader/`, since it writes to `../weights/`. |
| Very long wait before the first prompt | Expected. Parsing about 1.4 GB of text weights takes a while. Messages `loading layer N...` show progress. |
| `need a positive token count` | The "num tokens" answer was not a positive integer. |
| `unknown token in vocab` | The approximate pre-tokenizer produced a piece that the vocab doesn't contain. Try simpler text. |
| Output looks random or nonsensical | Normal for GPT-2 small at temperature 0.8. Lower the temperature or top-k, or give a longer, clearer prompt. |

---

## Credits

- Model weights and tokenizer: [OpenAI GPT-2](https://huggingface.co/openai-community/gpt2) via Hugging Face `transformers`.
- JSON parsing: [nlohmann/json](https://github.com/nlohmann/json), bundled as `inference/include/json.hpp`.
