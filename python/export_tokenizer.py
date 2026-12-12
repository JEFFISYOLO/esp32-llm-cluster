"""Writes a compact tokenizer file for the web page (tokenizer.js).

  python3 -I python/export_tokenizer.py <tokenizer.json> <output.json>
Byte-level BPE: the vocabulary as a list of strings in id order, the merges as pairs of ids
in rank order, and the ids of the special tokens.
"""
import json
import sys

t = json.load(open(sys.argv[1]))
assert t["model"]["type"] == "BPE" and t["pre_tokenizer"]["type"] == "ByteLevel"
vocab = t["model"]["vocab"]
tokens = [None] * (max(vocab.values()) + 1)
for piece, i in vocab.items():
    tokens[i] = piece
assert all(p is not None for p in tokens), "gaps in the vocabulary"
merges = []
for m in t["model"]["merges"]:
    a, b = m if isinstance(m, list) else m.split(" ")
    merges.append([vocab[a], vocab[b]])
    assert vocab[a + b] is not None
special = {a["content"]: a["id"] for a in t["added_tokens"]}
out = {"tokens": tokens, "merges": merges, "special": special}
text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
open(sys.argv[2], "w", encoding="utf-8").write(text)
print(f"{len(tokens)} tokens, {len(merges)} merges, special {special}, {len(text.encode()):,} bytes")
