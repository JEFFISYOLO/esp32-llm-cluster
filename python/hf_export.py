"""Exports a Llama-style Hugging Face model (such as uLM-28M) for the C++ engine.

  python3 -I python/hf_export.py <model dir> <output .tlm> [--seq N] [--layers FIRST COUNT]
                                 [--no-embedding]

Needs only numpy. Weights are quantised to int8 with one scale per row (as in export.py).
The query and key rows are reordered so that the engine's rotary embedding, which pairs
neighbouring values, gives the same result as the model's, which pairs the two halves of
each head. --layers and --no-embedding write only part of the model (for one board).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC, BLOCK = 0x314D4C54, 32
DTYPES = {"F32": np.float32, "F16": np.float16}


def read_safetensors(path):
    """Reads every tensor of a .safetensors file as float32 (no other library needed)."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        if header_len > size - 8:
            raise ValueError("bad safetensors header")
        header = json.loads(f.read(header_len))
    base = 8 + header_len
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = DTYPES.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"{name}: unsupported dtype {info['dtype']}")
        start, end = info["data_offsets"]
        count = int(np.prod(info["shape"]))
        if end - start != count * np.dtype(dtype).itemsize or base + end > size:
            raise ValueError(f"{name}: bad offsets")
        data = np.fromfile(path, dtype=dtype, count=count, offset=base + start)
        tensors[name] = data.astype(np.float32).reshape(info["shape"])
    return tensors


def interleave_heads(w, heads):
    """Reorders rows within each head from (first half, second half) pairs to neighbour pairs."""
    rows, cols = w.shape
    head = rows // heads
    return w.reshape(heads, 2, head // 2, cols).transpose(0, 2, 1, 3).reshape(rows, cols)


def quantise_rows(a):
    scale = np.abs(a).max(axis=-1, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    return np.rint(a / scale).astype(np.int8), scale[:, 0]


def export(model_dir, out_path, seq, first, count, embedding):
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    dim, hidden, layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    heads, kv_heads, vocab = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["vocab_size"]
    count = count or layers - first
    assert 0 <= first and first + count <= layers, "layer range outside the model"
    assert seq <= cfg.get("max_position_embeddings", seq), "seq longer than the model supports"
    W = read_safetensors(model_dir / "model.safetensors")
    assert "lm_head.weight" not in W or np.array_equal(W["lm_head.weight"], W["model.embed_tokens.weight"]), \
        "only tied input/output embeddings are supported"

    out = bytearray(struct.pack("<8I", MAGIC, dim, hidden, layers, heads, kv_heads, vocab, seq))
    out += struct.pack("<I", 0)  # word 8: no vocabulary stored (the PC tokenises)
    out += struct.pack("<f", cfg.get("rope_theta", 10000.0))  # word 9
    out += struct.pack("<3I", first, count, 0 if embedding else 1)  # words 10..12
    out += bytes(64 - len(out))

    def section(raw):
        out.extend(bytes(-len(out) % 16))
        out.extend(raw)

    def floats(a):
        section(np.ascontiguousarray(a, "<f4").tobytes())

    def matrix(w):
        rows, cols = w.shape
        q, scale = quantise_rows(w)
        padded = np.zeros((rows, (cols + BLOCK - 1) // BLOCK * BLOCK), np.int8)
        padded[:, :cols] = q
        floats(scale)
        section(padded.tobytes())

    floats(W["model.norm.weight"])
    floats(np.stack([W[f"model.layers.{i}.input_layernorm.weight"] for i in range(layers)]))
    floats(np.stack([W[f"model.layers.{i}.post_attention_layernorm.weight"] for i in range(layers)]))
    if embedding:
        matrix(W["model.embed_tokens.weight"])
    for i in range(first, first + count):
        p = f"model.layers.{i}."
        matrix(interleave_heads(W[p + "self_attn.q_proj.weight"], heads))
        matrix(interleave_heads(W[p + "self_attn.k_proj.weight"], kv_heads))
        matrix(W[p + "self_attn.v_proj.weight"])
        matrix(W[p + "self_attn.o_proj.weight"])
        matrix(W[p + "mlp.gate_proj.weight"])  # w1
        matrix(W[p + "mlp.down_proj.weight"])  # w2
        matrix(W[p + "mlp.up_proj.weight"])    # w3
    Path(out_path).write_bytes(out)
    return len(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("output")
    ap.add_argument("--seq", type=int, default=512, help="context length to allow (default 512)")
    ap.add_argument("--layers", type=int, nargs=2, metavar=("FIRST", "COUNT"), default=[0, 0])
    ap.add_argument("--no-embedding", action="store_true")
    a = ap.parse_args()
    n = export(a.model_dir, a.output, a.seq, a.layers[0], a.layers[1], not a.no_embedding)
    print(f"wrote {n:,} bytes to {a.output}")
