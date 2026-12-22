#!/usr/bin/env python3
"""Generate deterministic Safetensors fixtures used by the Blood test suite.

This script uses only the Python standard library and deliberately writes the
format from scratch (rather than using a Safetensors library) so the fixtures
act as an independent reference for the Blood loader.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "safetensors" / "fixtures"


def build(tensors, metadata=None, *, pad_to=8, header_order=None):
    """tensors: list of (name, dtype, shape, payload bytes)."""
    offsets = {}
    data = bytearray()
    for name, dtype, shape, payload in tensors:
        start = len(data)
        data.extend(payload)
        offsets[name] = (start, len(data))
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    order = header_order or [t[0] for t in tensors]
    for name in order:
        dtype, shape = next((t[1], t[2]) for t in tensors if t[0] == name)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": list(offsets[name]),
        }
    raw_header = json.dumps(header, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    if pad_to:
        raw_header += b" " * ((-len(raw_header)) % pad_to)
    return struct.pack("<Q", len(raw_header)) + raw_header + bytes(data)


def f32_bytes(values):
    return b"".join(struct.pack("<f", v) for v in values)


def f64_bytes(values):
    return b"".join(struct.pack("<d", v) for v in values)


def u16s(values):
    return b"".join(struct.pack("<H", v) for v in values)


def i16s(values):
    return b"".join(struct.pack("<h", v) for v in values)


def u32s(values):
    return b"".join(struct.pack("<I", v) for v in values)


def i32s(values):
    return b"".join(struct.pack("<i", v) for v in values)


def u64s(values):
    return b"".join(struct.pack("<Q", v) for v in values)


def i64s(values):
    return b"".join(struct.pack("<q", v) for v in values)


def reference():
    # Data order is intentionally different from header order.
    tensors = [
        ("z.f32", "F32", [2, 2], f32_bytes([1.0, -2.5, 0.0, 3.25])),
        ("specials.f32", "F32", [4], u32s([0x00000000, 0x80000000, 0x7F800000, 0x7FC00001])),
        ("h.f16", "F16", [4], u16s([0x3C00, 0xBC00, 0x0001, 0x7C00])),
        ("bf.bf16", "BF16", [3], u16s([0x3F80, 0xBF80, 0x7F7F])),
        ("i.i32", "I32", [3], i32s([-1, 0, 2147483647])),
        ("u.u8", "U8", [3], bytes([0, 127, 255])),
        ("e.empty", "F32", [0, 5], b""),
        ("d.f64", "F64", [2], f64_bytes([1.5, -2.25])),
        ("q.i64", "I64", [2], i64s([-9223372036854775808, 9223372036854775807])),
        ("flag.bool", "BOOL", [3], bytes([1, 0, 1])),
        ("half.u16", "U16", [2], u16s([0, 65535])),
        ("short.i16", "I16", [2], i16s([-32768, 32767])),
        ("word.u32", "U32", [2], u32s([0, 4294967295])),
        ("wide.u64", "U64", [1], u64s([0x0123456789ABCDEF])),
        ("tiny.i8", "I8", [2], bytes([0x80, 0x7F])),
        ("fp8.e4m3", "F8_E4M3", [2], bytes([0x38, 0xB8])),
        ("fp8.e5m2", "F8_E5M2", [1], bytes([0x3C])),
        ("fp8.e8m0", "F8_E8M0", [1], bytes([127])),
        ("unicode.\u00b5", "F32", [1], f32_bytes([math.pi])),
    ]
    order = [
        "unicode.\u00b5", "flag.bool", "z.f32", "e.empty", "wide.u64",
        "bf.bf16", "tiny.i8", "word.u32", "specials.f32", "fp8.e5m2",
        "h.f16", "short.i16", "u.u8", "q.i64", "i.i32", "half.u16",
        "d.f64", "fp8.e4m3", "fp8.e8m0",
    ]
    metadata = {"format": "pt", "note": "reference fixture", "unicode": "caf\u00e9"}
    return build(tensors, metadata, pad_to=8, header_order=order)


def shard_a():
    return build(
        [
            ("a.weight", "F32", [2, 2], f32_bytes([1.0, 2.0, 3.0, 4.0])),
            ("shared.embed", "F32", [3], f32_bytes([0.5, -0.5, 0.25])),
        ],
        {"shard": "a"},
    )


def shard_b():
    return build(
        [
            ("b.weight", "F16", [2], u16s([0x3C00, 0x4000])),
            ("b.matrix", "I32", [2, 2], i32s([7, 8, 9, 10])),
        ],
        None,
    )


def shard_index():
    return json.dumps(
        {
            "metadata": {"total_size": 16 + 12 + 4 + 16},
            "weight_map": {
                "a.weight": "model-00001-of-00002.safetensors",
                "shared.embed": "model-00001-of-00002.safetensors",
                "b.weight": "model-00002-of-00002.safetensors",
                "b.matrix": "model-00002-of-00002.safetensors",
            },
        },
        indent=2,
        ensure_ascii=True,
    ).encode("utf-8") + b"\n"


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "reference.safetensors").write_bytes(reference())
    shards = FIXTURES / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    (shards / "model-00001-of-00002.safetensors").write_bytes(shard_a())
    (shards / "model-00002-of-00002.safetensors").write_bytes(shard_b())
    (shards / "model.safetensors.index.json").write_bytes(shard_index())
    print("wrote fixtures to", FIXTURES)


if __name__ == "__main__":
    main()
