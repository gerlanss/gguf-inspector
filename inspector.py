#!/usr/bin/env python3
"""gguf-inspector — GGUF file metadata inspector, no GPU.

Reads only the header and metadata of a GGUF file (magic, version,
tensor count, metadata key/value pairs and the tensor index)
and shows a readable summary or JSON.

No inference, no tensor weights loaded into memory, no GPU needed.
Python standard library only.

Usage:
    python inspector.py model.gguf
    python inspector.py model.gguf --json
    python inspector.py model.gguf --metadata   # lists all metadata
"""

import argparse
import json
import os
import struct
import sys
from collections import Counter

# GGUF metadata value types (GGUF specification).
VALUE_TYPES = {
    0: "uint8",
    1: "int8",
    2: "uint16",
    3: "int16",
    4: "uint32",
    5: "int32",
    6: "float32",
    7: "bool",
    8: "string",
    9: "array",
    10: "uint64",
    11: "int64",
    12: "float64",
}

# struct formats (little-endian) of the scalar metadata types.
_SCALAR_FORMATS = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}

# GGUF tensor types (ggml_type) and, when known, the block size:
# (elements per block, bytes per block). Only used to estimate the
# tensor data size; unknown types get no estimate.
TENSOR_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    4: ("Q4_2", 32, 20),
    5: ("Q4_3", 32, 22),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 50),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 74),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

# general.file_type -> description (values defined by the GGUF specification).
FILE_TYPES = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    4: "MOSTLY_Q4_1_SOME_F16",
    5: "MOSTLY_Q4_2",
    6: "MOSTLY_Q4_3",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q4_K_S",
    9: "MOSTLY_Q4_K_M",
    10: "MOSTLY_Q5_K_S",
    11: "MOSTLY_Q5_K_M",
    12: "MOSTLY_Q6_K",
    13: "MOSTLY_IQ2_XXS",
    14: "MOSTLY_IQ2_XS",
    15: "MOSTLY_Q2_K",
    16: "MOSTLY_IQ3_XS",
    17: "MOSTLY_Q2_K_S",
    18: "MOSTLY_Q3_K_S",
    19: "MOSTLY_Q3_K_M",
    20: "MOSTLY_Q3_K_L",
    21: "MOSTLY_IQ3_XXS",
    22: "MOSTLY_IQ1_S",
    23: "MOSTLY_IQ4_NL",
    24: "MOSTLY_IQ3_S",
    25: "MOSTLY_IQ2_S",
    26: "MOSTLY_IQ4_XS",
    27: "MOSTLY_I8",
    28: "MOSTLY_I16",
    29: "MOSTLY_I32",
    30: "MOSTLY_I64",
    31: "MOSTLY_F64",
    32: "MOSTLY_IQ1_M",
    33: "MOSTLY_BF16",
    34: "MOSTLY_Q4_0_4_4",
    35: "MOSTLY_Q4_0_4_8",
    36: "MOSTLY_Q4_0_8_8",
    37: "MOSTLY_TQ1_0",
    38: "MOSTLY_TQ2_0",
    39: "MOSTLY_MXFP4",
}


class GGUFError(ValueError):
    """Invalid, truncated file, or outside the supported GGUF format."""


class _Reader:
    """Sequential little-endian reader over in-memory bytes."""

    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    @property
    def pos(self) -> int:
        return self._pos

    def read(self, size: int) -> bytes:
        if size < 0 or self._pos + size > len(self._data):
            raise GGUFError(
                f"truncated file: tried to read {size} bytes at position "
                f"{self._pos} of {len(self._data)} bytes"
            )
        chunk = self._data[self._pos:self._pos + size]
        self._pos += size
        return chunk

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size))[0]

    def read_string(self) -> str:
        length = self.unpack("<Q")
        raw = self.read(length)
        return raw.decode("utf-8", errors="replace")

    def read_value(self, value_type: int):
        """Reads a metadata value of the given type."""
        if value_type == 8:  # string
            return self.read_string()
        if value_type == 9:  # array
            elem_type = self.unpack("<I")
            count = self.unpack("<Q")
            return [self.read_value(elem_type) for _ in range(count)]
        if value_type in _SCALAR_FORMATS:
            fmt, _size = _SCALAR_FORMATS[value_type]
            return self.unpack(fmt)
        raise GGUFError(f"unknown metadata value type: {value_type}")


def _num_elements(dimensions) -> int:
    total = 1
    for dim in dimensions:
        total *= dim
    return total


def parse_gguf(path: str, max_header_bytes: int = 64 * 1024 * 1024) -> dict:
    """Reads the header, metadata and tensor index of a GGUF.

    Reads at most ``max_header_bytes`` from the start of the file (the
    default, 64 MB, covers the header of any real model; the weights,
    which come after, are never read). Returns a dict with the extracted data.
    """
    file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(max_header_bytes)

    reader = _Reader(head)

    magic = reader.read(4)
    if magic != b"GGUF":
        raise GGUFError(
            f"invalid magic: expected b'GGUF', found {magic!r}"
        )

    version = reader.unpack("<I")
    if version not in (2, 3):
        raise GGUFError(f"unsupported GGUF version: {version} (supported: 2 and 3)")

    # In v3 the counts are uint64; in v2, uint32.
    count_fmt = "<Q" if version == 3 else "<I"
    tensor_count = reader.unpack(count_fmt)
    metadata_kv_count = reader.unpack(count_fmt)

    metadata = {}
    for _ in range(metadata_kv_count):
        key = reader.read_string()
        value_type = reader.unpack("<I")
        if value_type not in VALUE_TYPES:
            raise GGUFError(f"unknown metadata value type: {value_type}")
        metadata[key] = reader.read_value(value_type)

    tensors = []
    for _ in range(tensor_count):
        name = reader.read_string()
        n_dims = reader.unpack("<I")
        dimensions = [reader.unpack("<Q") for _ in range(n_dims)]
        tensor_type = reader.unpack("<I")
        offset = reader.unpack("<Q")
        tensors.append({
            "name": name,
            "dimensions": dimensions,
            "elements": _num_elements(dimensions),
            "type_id": tensor_type,
            "type": TENSOR_TYPES.get(tensor_type, (f"UNKNOWN_{tensor_type}", None, None))[0],
            "offset": offset,
        })

    return _summarize(path, file_size, version, metadata, tensors)


def _summarize(path, file_size, version, metadata, tensors) -> dict:
    architecture = metadata.get("general.architecture")
    arch_prefix = f"{architecture}." if isinstance(architecture, str) else ""

    def arch_key(suffix):
        return metadata.get(f"{arch_prefix}{suffix}")

    tokens = metadata.get("tokenizer.ggml.tokens")
    token_count = len(tokens) if isinstance(tokens, list) else None

    type_counts = Counter(t["type"] for t in tensors)
    total_elements = sum(t["elements"] for t in tensors)

    # Estimated tensor data size (only for known types).
    tensor_data_bytes = 0
    tensor_data_known = True
    for tensor in tensors:
        _name, block_elems, block_bytes = TENSOR_TYPES.get(
            tensor["type_id"], (None, None, None)
        )
        if block_elems is None:
            tensor_data_known = False
            continue
        blocks = -(-tensor["elements"] // block_elems)  # ceiling division
        tensor_data_bytes += blocks * block_bytes

    file_type = metadata.get("general.file_type")
    file_type_name = FILE_TYPES.get(file_type) if isinstance(file_type, int) else None

    return {
        "file": os.path.basename(path),
        "path": os.path.abspath(path),
        "file_size_bytes": file_size,
        "file_size_human": _human_size(file_size),
        "gguf_version": version,
        "architecture": architecture,
        "name": metadata.get("general.name"),
        "file_type": file_type,
        "file_type_name": file_type_name,
        "quantization_version": metadata.get("general.quantization_version"),
        "context_length": arch_key("context_length"),
        "embedding_length": arch_key("embedding_length"),
        "block_count": arch_key("block_count"),
        "feed_forward_length": arch_key("feed_forward_length"),
        "attention_head_count": arch_key("attention.head_count"),
        "attention_head_count_kv": arch_key("attention.head_count_kv"),
        "rope_dimension_count": arch_key("rope.dimension_count"),
        "rope_freq_base": arch_key("rope.freq_base"),
        "tokenizer_model": metadata.get("tokenizer.ggml.model"),
        "tokenizer_token_count": token_count,
        "tokenizer_bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "tokenizer_eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "tensor_count": len(tensors),
        "tensor_types": dict(sorted(type_counts.items())),
        "total_parameters": total_elements if tensors else None,
        "tensor_data_bytes_estimated": tensor_data_bytes if tensor_data_known else None,
        "tensor_data_human_estimated": (
            _human_size(tensor_data_bytes) if tensor_data_known else None
        ),
        "metadata": metadata,
        "tensors": tensors,
    }


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.2f} TB"


def _fmt(value) -> str:
    if value is None:
        return "not provided in metadata"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def format_summary(info: dict, show_metadata: bool = False) -> str:
    """Readable summary of the :func:`parse_gguf` result."""
    lines = [
        f"File: {info['file']} ({info['file_size_human']})",
        f"Format: GGUF v{info['gguf_version']}",
        f"Architecture: {_fmt(info['architecture'])}",
        f"Model name: {_fmt(info['name'])}",
        "Quantization (general.file_type): "
        f"{_fmt(info['file_type_name'])}"
        + (f" (value {info['file_type']})" if info["file_type"] is not None else ""),
        f"Quantization version: {_fmt(info['quantization_version'])}",
        "",
        "Context and structure:",
        f"  context_length: {_fmt(info['context_length'])}",
        f"  embedding_length: {_fmt(info['embedding_length'])}",
        f"  block_count (layers): {_fmt(info['block_count'])}",
        f"  feed_forward_length: {_fmt(info['feed_forward_length'])}",
        f"  attention.head_count: {_fmt(info['attention_head_count'])}",
        f"  attention.head_count_kv: {_fmt(info['attention_head_count_kv'])}",
        f"  rope.dimension_count: {_fmt(info['rope_dimension_count'])}",
        f"  rope.freq_base: {_fmt(info['rope_freq_base'])}",
        "",
        "Vocabulary / tokenizer:",
        f"  tokenizer model: {_fmt(info['tokenizer_model'])}",
        f"  tokens (tokenizer.ggml.tokens): {_fmt(info['tokenizer_token_count'])}",
        f"  bos_token_id: {_fmt(info['tokenizer_bos_token_id'])}",
        f"  eos_token_id: {_fmt(info['tokenizer_eos_token_id'])}",
        "",
        "Tensors:",
        f"  count: {info['tensor_count']}",
        f"  total parameters (sum of elements): {_fmt(info['total_parameters'])}",
        "  types: "
        + (
            ", ".join(f"{name} x{count}" for name, count in info["tensor_types"].items())
            if info["tensor_types"] else "not provided"
        ),
        "  estimated tensor data size: "
        f"{_fmt(info['tensor_data_human_estimated'])}",
    ]
    if show_metadata:
        lines += ["", "Metadata (all):"]
        for key in sorted(info["metadata"]):
            value = info["metadata"][key]
            if isinstance(value, list) and len(value) > 10:
                value = f"<list with {len(value)} items> {value[:10]!r} ..."
            lines.append(f"  {key} = {value!r}")
    return "\n".join(lines)


def _public_json(info: dict) -> dict:
    """JSON version: full metadata, but without the raw tensor list."""
    data = {key: value for key, value in info.items() if key != "tensors"}
    data["tensors"] = [
        {
            "name": t["name"],
            "dimensions": t["dimensions"],
            "elements": t["elements"],
            "type": t["type"],
        }
        for t in info["tensors"]
    ]
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="GGUF file metadata inspector (no GPU, no inference)."
    )
    parser.add_argument("file", help=".gguf file path")
    parser.add_argument("--json", action="store_true", help="prints the result as JSON")
    parser.add_argument(
        "--metadata", action="store_true",
        help="in the readable summary, also lists all metadata",
    )
    args = parser.parse_args(argv)

    if not os.path.isfile(args.file):
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 2

    try:
        info = parse_gguf(args.file)
    except GGUFError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: could not read the file: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(_public_json(info), ensure_ascii=False, indent=2))
    else:
        print(format_summary(info, show_metadata=args.metadata))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
