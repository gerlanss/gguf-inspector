# gguf-inspector

**[☕ Support on Ko-fi](https://ko-fi.com/otimitare)**

GGUF inspector — read GGUF model metadata without a GPU: architecture, quantization, context length, tokens and tensors.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green)

GGUF file metadata inspector, no GPU needed. It reads the header of a
`.gguf` file (magic, version, tensor count, key/value metadata and the
tensor index) and shows a readable summary — or JSON.

> **Scope:** metadata reading only. No inference, no VRAM estimation,
> and it does not run the model.

## What it shows

- **File:** name and size
- **Format:** GGUF version (2 or 3)
- **Model:** architecture (`general.architecture`), name
  (`general.name`), quantization (`general.file_type`, e.g. `MOSTLY_Q4_0`)
  and quantization version, when present in the metadata
- **Context and structure:** `context_length`, `embedding_length`,
  `block_count` (layers), `feed_forward_length`, `attention.head_count`,
  `attention.head_count_kv`, `rope.dimension_count`, `rope.freq_base`
  (all in the `<architecture>.<field>` format, e.g. `llama.context_length`)
- **Vocabulary / tokenizer:** tokenizer model, token count
  (`tokenizer.ggml.tokens`), `bos_token_id` and `eos_token_id`
- **Tensors:** count, types (e.g. `Q4_0 x12, F32 x3`), total parameters
  (sum of the elements of all tensors) and estimated tensor data size
- With `--metadata`, it also lists **all** metadata key/value pairs

Fields missing from the file's metadata show up as
"not provided in metadata" — the inspector never invents values.

## Installation

Requirement: Python 3.10+ (tested with 3.12). No external dependencies —
standard library only.

```bash
cd ~/workspace/projects/gguf-inspector
# nothing to install; optional: check the syntax
python3 -m py_compile inspector.py
```

## How to run

```bash
# Readable summary
python3 inspector.py model.gguf

# JSON output
python3 inspector.py model.gguf --json

# Summary + all metadata
python3 inspector.py model.gguf --metadata
```

Example with the synthetic file included in the project:

```bash
python3 inspector.py samples/sintetico.gguf
```

Example output:

```
File: sintetico.gguf (982 B)
Format: GGUF v3
Architecture: llama
Model name: Synthetic Test Model
Quantization (general.file_type): MOSTLY_Q4_0 (value 2)
Quantization version: 2

Context and structure:
  context_length: 4096
  embedding_length: 2048
  block_count (layers): 12
  feed_forward_length: 5504
  attention.head_count: 16
  attention.head_count_kv: 4
  rope.dimension_count: 128
  rope.freq_base: 10000.0

Vocabulary / tokenizer:
  tokenizer model: llama
  tokens (tokenizer.ggml.tokens): 5
  bos_token_id: 1
  eos_token_id: 2

Tensors:
  count: 2
  total parameters (sum of elements): 12288
  types: F32 x1, Q4_0 x1
  estimated tensor data size: 13.62 KB
```

Errors (missing file, invalid magic, truncated file, unsupported version)
print a message to stderr and exit with code 2.

## Files

| File | Role |
|---|---|
| `inspector.py` | The inspector: GGUF parser + CLI (`--json`, `--metadata`) |
| `README.md` | This file |
| `make_sample.py` | Generates `samples/sintetico.gguf` |
| `samples/sintetico.gguf` | Minimal synthetic GGUF (982 B), generated for tests |
| `samples/stories260K.gguf` | Very small real GGUF (~1.1 MB), TinyLlama stories260K, for testing |
| `tests/synthetic.py` | Synthetic GGUF builder (valid GGUF v3 bytes) |
| `tests/test_inspector.py` | Tests (synthetic + real + errors) |

## Real file (testing with a real GGUF)

The project includes a tiny real model, downloaded from Hugging Face
(repository `ggml-org/models`, folder `tinyllamas`):

- **File:** `samples/stories260K.gguf` — **1,185,376 bytes (~1.13 MB)**
- **Source:** https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf
- **What it is:** TinyLlama with ~260 thousand parameters, a llama.cpp
  test model, in F32. It only serves to validate the parser against a real
  file — it is not a useful model for use.

To download it again (or verify the source):

```bash
curl -L -o samples/stories260K.gguf \
  https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf
```

Before downloading, the size was checked with `HEAD` (`Content-Length`):
the other `tinyllamas` files were larger (stories15M-Q4_0: ~19 MB;
stories15M-Q8_0: ~27 MB), so stories260K was the smallest available.
**No multi-GB model was downloaded.**

Inspector result on that file (2026-12-09):

```
File: stories260K.gguf (1.13 MB)
Format: GGUF v3
Architecture: llama
Context: 2048 | embedding: 64 | layers: 5
Tokens: 512 | tensors: 48 (all F32) | parameters: 292800
```

Detail: this old model **has no** `general.file_type` in its metadata,
and the inspector shows that as "not provided in metadata" — expected
behavior, not an error.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests use a minimal valid synthetic GGUF (built in
`tests/synthetic.py`, with magic `GGUF`, version 3, 18 metadata entries
and 2 tensors in the index) and check:

- all extracted fields (architecture, name, file_type, context,
  layers, tokenizer, tokens, tensors, parameters, estimated size);
- the readable output and the `--json` output via the CLI;
- the `--metadata` flag;
- errors: missing file, invalid magic, truncated file and unsupported
  version (exit code 2 with a clear message);
- the real file `samples/stories260K.gguf`, when present
  (the test is skipped if the file has not been downloaded).

**Result on 2026-12-09: 10 tests, all passed (10/10, OK).**

## Limitations

- **No inference.** The inspector only reads metadata and the tensor
  index; the weights are never loaded or executed.
- **No GPU needed** — and it does not use one: pure Python, standard
  library only.
- **No VRAM estimation.** There is no inference-memory calculation: the
  only size computed is the tensor data size in the file, estimated from
  each tensor's type and dimensions (only for types with a known block
  size; unknown types get no estimate).
- **Total parameters = sum of the tensor elements** in the index.
  It is what the file declares; it may differ from the model's "marketing"
  number (e.g. stories260K sums to 292,800 elements).
- **Reads at most 64 MB from the start of the file** by default (the
  header of any real model fits in that); the weights, which come after,
  are never read. Files with a header larger than that are not supported.
- **Supported GGUF versions: 2 and 3.** Other versions return a clear error.
- **The synthetic file is not a real model:** `samples/sintetico.gguf`
  has valid metadata and index, but no weight data — it only serves to
  test the parser.
- **The quantization shown is the one declared in the metadata**
  (`general.file_type`) and/or the tensor types in the index. If the
  metadata does not include `general.file_type`, the inspector reports
  the absence instead of guessing.
