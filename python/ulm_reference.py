"""NumPy reference for uLM-28M-style models, written from the model's published layout.

It keeps the original Hugging Face weight layout and the original rotary pairing (two
halves of each head), so it independently checks hf_export.py's row reordering. In int8
mode it mirrors the C++ engine: int8 weights with one scale per row, and each input
vector quantised to int8 before every matrix product.

  python3 -I python/ulm_reference.py <model dir> <name> [answer tokens]
Writes build/<name>.ref.json and build/<name>/prompts.h for tests/run_tests_hf.sh.
Needs numpy and the `tokenizers` package (to apply the chat template).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))  # needed in isolated (-I) mode
from hf_export import read_safetensors

SYSTEM = "You are a helpful assistant"
PROMPTS = [
    "What is the capital of France?",
    "Explain photosynthesis in two sentences.",
    "Give me three tips for studying better.",
    "Why is the sky blue?",
    "Describe how rain forms.",
    "Suggest a name for a pet cat and say why.",
]


def quantise_rows(a):
    scale = np.abs(a).max(axis=-1, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    return np.rint(a / scale), scale


class Linear:
    def __init__(self, w, int8):
        self.int8 = int8
        if int8:
            q, s = quantise_rows(w)
            self.q, self.s = q.astype(np.float64), s[:, 0]  # integers are exact in float64
        else:
            self.w = w

    def __call__(self, x):  # x: (T, in)
        if not self.int8:
            return x @ self.w.T
        xq, xs = quantise_rows(x)
        sums = (xq.astype(np.float64) @ self.q.T).astype(np.float32)  # engine: (float)int32 sum
        return sums * xs * self.s  # same order as the engine: sum * input scale * row scale


def rms_norm(x, w, eps):
    return w * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class UlmModel:
    def __init__(self, model_dir, int8=True):
        model_dir = Path(model_dir)
        c = json.loads((model_dir / "config.json").read_text())
        self.dim, self.heads, self.kv_heads = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
        self.layers, self.vocab, self.eps = c["num_hidden_layers"], c["vocab_size"], c["rms_norm_eps"]
        self.head_size = self.dim // self.heads
        W = read_safetensors(model_dir / "model.safetensors")
        emb = W["model.embed_tokens.weight"]
        if int8:
            q, s = quantise_rows(emb)
            self.emb = (q * s).astype(np.float32)
        else:
            self.emb = emb
        self.out = Linear(emb, int8)  # tied output head
        self.final_norm = W["model.norm.weight"]
        self.blocks = []
        for i in range(self.layers):
            p = f"model.layers.{i}."
            self.blocks.append(dict(
                att_norm=W[p + "input_layernorm.weight"], ffn_norm=W[p + "post_attention_layernorm.weight"],
                wq=Linear(W[p + "self_attn.q_proj.weight"], int8), wk=Linear(W[p + "self_attn.k_proj.weight"], int8),
                wv=Linear(W[p + "self_attn.v_proj.weight"], int8), wo=Linear(W[p + "self_attn.o_proj.weight"], int8),
                gate=Linear(W[p + "mlp.gate_proj.weight"], int8), up=Linear(W[p + "mlp.up_proj.weight"], int8),
                down=Linear(W[p + "mlp.down_proj.weight"], int8)))
        freqs = 1.0 / float(c["rope_theta"]) ** (np.arange(0, self.head_size, 2) / self.head_size)
        self.freqs = freqs  # float64, as the engine computes its table

    def rope(self, x, start):  # x: (T, heads, head_size); pairs element i with i + head_size / 2
        angle = np.outer(np.arange(start, start + x.shape[0]), self.freqs)
        cos = np.cos(angle).astype(np.float32)[:, None, :]
        sin = np.sin(angle).astype(np.float32)[:, None, :]
        a, b = x[..., : self.head_size // 2], x[..., self.head_size // 2:]
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)

    def new_cache(self):
        empty = np.zeros((0, self.kv_heads, self.head_size), np.float32)
        return [(empty, empty) for _ in range(self.layers)]

    def forward(self, tokens, cache):
        start, t, hs = cache[0][0].shape[0], len(tokens), self.head_size
        x = self.emb[np.asarray(tokens)]
        mask = np.arange(start + t)[None, :] > (start + np.arange(t))[:, None]
        for i, b in enumerate(self.blocks):
            h = rms_norm(x, b["att_norm"], self.eps)
            q = self.rope(b["wq"](h).reshape(t, self.heads, hs), start)
            k = self.rope(b["wk"](h).reshape(t, self.kv_heads, hs), start)
            v = b["wv"](h).reshape(t, self.kv_heads, hs)
            k, v = np.concatenate([cache[i][0], k]), np.concatenate([cache[i][1], v])
            cache[i] = (k, v)
            rep = self.heads // self.kv_heads
            kr, vr = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
            score = q.transpose(1, 0, 2) @ kr.transpose(1, 2, 0) / np.float32(np.sqrt(hs))
            score = np.where(mask[None], -np.inf, score)
            att = softmax(score) @ vr.transpose(1, 0, 2)
            x = x + b["wo"](att.transpose(1, 0, 2).reshape(t, self.dim))
            h = rms_norm(x, b["ffn_norm"], self.eps)
            g = b["gate"](h)
            x = x + b["down"](g / (1.0 + np.exp(-g)) * b["up"](h))
        return self.out(rms_norm(x, self.final_norm, self.eps))


def chat_ids(tokenizer, user):
    text = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n")
    return tokenizer.encode(text, add_special_tokens=False).ids


def main():
    from tokenizers import Tokenizer
    model_dir, name = sys.argv[1], sys.argv[2]
    answer_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    ends = {tok.token_to_id("<|im_end|>"), 2}
    reference, floating = UlmModel(model_dir, int8=True), UlmModel(model_dir, int8=False)

    cases = []
    for user in PROMPTS:
        ids = chat_ids(tok, user)
        cache, logits, answer = floating.new_cache(), None, []
        logits = floating.forward(ids, cache)[-1]
        for _ in range(answer_tokens):  # the float32 model's own greedy answer
            nxt = int(np.argmax(logits))
            if nxt in ends:
                break
            answer.append(nxt)
            logits = floating.forward([nxt], cache)[-1]
        inputs = ids + answer[:-1]
        cache, tops, best = reference.new_cache(), [], []
        for token in inputs:  # int8 reference, one token at a time as on the board
            lg = reference.forward([token], cache)[0]
            tops.append(int(np.argmax(lg)))
            best.append(float(lg.max()))
        cases.append(dict(prompt=user, ids=ids, out=answer, top=tops, best_logit=best, inputs=inputs))
        print(f"{user!r}: {len(ids)} prompt + {len(answer)} answer tokens -> {tok.decode(answer)[:60]!r}", flush=True)

    build = ROOT / "build"
    (build / name).mkdir(parents=True, exist_ok=True)
    (build / f"{name}.ref.json").write_text(json.dumps(cases))
    lines = ["// Generated by python/ulm_reference.py: the tokens fed in at each step", "#pragma once",
             f"static const int CASE_COUNT = {len(cases)};", "static const int STEPS_DEMO = 200;"]
    for i, c in enumerate(cases):
        lines.append(f"static const int CASE_{i}[] = {{{', '.join(map(str, c['inputs']))}}};")
    lines.append("static const int* const CASE_TOKENS[] = {" + ", ".join(f"CASE_{i}" for i in range(len(cases))) + "};")
    lines.append("static const int CASE_LEN[] = {" + ", ".join(str(len(c["inputs"])) for c in cases) + "};")
    (build / name / "prompts.h").write_text("\n".join(lines) + "\n")
    print(f"wrote build/{name}.ref.json and build/{name}/prompts.h")


if __name__ == "__main__":
    main()
