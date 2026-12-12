"""Writes test cases for web/tokenizer.js using the Hugging Face tokenizer as the reference.

  python3 -I tests/make_tokenizer_cases.py <tokenizer.json> <output.json>
"""
import json
import random
import sys

from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
FIXED = [
    "", " ", "Hello", "Hello, world!", "What is the capital of France?", "don't I'll we've she's I'm you're he'd",
    "12345 and 3.14159, then 1,000,000", "line one\nline two\n\nline four", "a   b    c", "  leading and trailing  ",
    "\ttabbed\tvalues\t", "naïve café résumé", "中文测试，你好吗？", "日本語のテキスト", "مرحبا بالعالم", "یہ ایک اردو جملہ ہے",
    "emoji 😀 and 🚀 and 👨‍👩‍👧‍👦", "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "https://example.com/path?x=1&y=2#frag", "email@example.com", "C:\\Users\\name\\file.txt", "{\"key\": [1, 2, 3], \"ok\": true}",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n", "<|im_end|><|im_end|>", "text<|endoftext|>more text",
    "<|im_start|", "<|im_star", "\u00a0nbsp and \u2003 em space", "ALL CAPS AND MiXeD cAsE", "a" * 300, "word " * 80,
]
random.seed(1)
POOL = ([chr(c) for c in range(32, 127)] * 6 + list("\n\n\t  ") * 3 + [chr(c) for c in range(0xA1, 0x180)]
        + [chr(c) for c in range(0x400, 0x460)] + [chr(c) for c in range(0x600, 0x640)] + [chr(c) for c in range(0x4E00, 0x4E80)]
        + ["😀", "🚀", "é", "ß", "\u200d", "\u2019", "'s", "'t", "<|im_end|>", "<|im_start|>"])
fuzz = ["".join(random.choice(POOL) for _ in range(random.randint(1, 60))) for _ in range(600)]
cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids,
          "decoded": tok.decode(tok.encode(t, add_special_tokens=False).ids, skip_special_tokens=True)} for t in FIXED + fuzz]
json.dump(cases, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print(len(cases), "cases")
