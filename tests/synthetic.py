"""Construtor de um arquivo GGUF sintético mínimo, para testes.

Gera um GGUF v3 válido com metadados conhecidos (arquitetura llama,
contexto, tokenizer, etc.) e dois tensores no índice — sem dados de pesos
(o inspector só lê cabeçalho/metadados/índice de tensores, então o arquivo
termina após o índice). Não é um modelo real: não serve para inferência.
"""

import struct
from pathlib import Path

# Tipos de valor de metadados GGUF usados aqui.
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_STRING = 8
VT_ARRAY = 9

# Tipos de tensor GGUF usados aqui.
TENSOR_F32 = 0
TENSOR_Q4_0 = 2


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _string(value):
    raw = value.encode("utf-8")
    return _u64(len(raw)) + raw


def _value(value_type, value):
    if value_type == VT_UINT32:
        return _u32(value_type) + _u32(value)
    if value_type == VT_INT32:
        return _u32(value_type) + struct.pack("<i", value)
    if value_type == VT_FLOAT32:
        return _u32(value_type) + struct.pack("<f", value)
    if value_type == VT_STRING:
        return _u32(value_type) + _string(value)
    if value_type == VT_ARRAY:
        elem_type, items = value
        out = _u32(value_type) + _u32(elem_type) + _u64(len(items))
        for item in items:
            if elem_type == VT_STRING:
                out += _string(item)
            elif elem_type == VT_INT32:
                out += struct.pack("<i", item)
            elif elem_type == VT_UINT32:
                out += _u32(item)
            else:  # pragma: no cover - só os tipos acima são usados aqui
                raise ValueError(f"tipo de array não suportado: {elem_type}")
        return out
    raise ValueError(f"tipo de valor não suportado: {value_type}")


def _kv(key, value_type, value):
    return _string(key) + _value(value_type, value)


def _tensor_info(name, dimensions, tensor_type, offset):
    out = _string(name) + _u32(len(dimensions))
    for dim in dimensions:
        out += _u64(dim)
    out += _u32(tensor_type) + _u64(offset)
    return out


def build_synthetic_gguf_bytes():
    """Retorna os bytes de um GGUF v3 sintético mínimo."""
    metadata = b"".join([
        _kv("general.architecture", VT_STRING, "llama"),
        _kv("general.name", VT_STRING, "Modelo Sintetico de Teste"),
        _kv("general.file_type", VT_UINT32, 2),  # MOSTLY_Q4_0
        _kv("general.quantization_version", VT_UINT32, 2),
        _kv("llama.context_length", VT_UINT32, 4096),
        _kv("llama.embedding_length", VT_UINT32, 2048),
        _kv("llama.block_count", VT_UINT32, 12),
        _kv("llama.feed_forward_length", VT_UINT32, 5504),
        _kv("llama.attention.head_count", VT_UINT32, 16),
        _kv("llama.attention.head_count_kv", VT_UINT32, 4),
        _kv("llama.rope.dimension_count", VT_UINT32, 128),
        _kv("llama.rope.freq_base", VT_FLOAT32, 10000.0),
        _kv("llama.attention.layer_norm_rms_epsilon", VT_FLOAT32, 1e-5),
        _kv("tokenizer.ggml.model", VT_STRING, "llama"),
        _kv("tokenizer.ggml.tokens", VT_ARRAY,
            (VT_STRING, ["<unk>", "<s>", "</s>", "olá", "mundo"])),
        _kv("tokenizer.ggml.token_type", VT_ARRAY,
            (VT_INT32, [1, 3, 3, 1, 1])),
        _kv("tokenizer.ggml.bos_token_id", VT_UINT32, 1),
        _kv("tokenizer.ggml.eos_token_id", VT_UINT32, 2),
    ])
    metadata_kv_count = 18

    # token_embd.weight: 2048 x 5 elementos em Q4_0 (32 elem/bloco, 18 B/bloco)
    # -> 10240 elementos = 320 blocos x 18 B = 5760 bytes de dados.
    tensors = b"".join([
        _tensor_info("token_embd.weight", [2048, 5], TENSOR_Q4_0, 0),
        _tensor_info("blk.0.attn_norm.weight", [2048], TENSOR_F32, 5760),
    ])
    tensor_count = 2

    header = b"GGUF" + _u32(3) + _u64(tensor_count) + _u64(metadata_kv_count)
    return header + metadata + tensors


def build_synthetic_gguf(path):
    """Escreve o GGUF sintético em `path` e retorna o caminho."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_synthetic_gguf_bytes())
    return path
