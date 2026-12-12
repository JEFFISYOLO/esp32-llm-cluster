// Byte-level BPE tokenizer (GPT-2 style) for uLM-28M, usable in a browser and in Node.js.
// Data comes from tokenizer.json made by python/export_tokenizer.py.
// Tested against the Hugging Face `tokenizers` library: see web/test_tokenizer.js.
(function (root) {
  "use strict";

  // GPT-2's reversible mapping of the 256 byte values to printable characters.
  function byteTable() {
    const keep = [];
    for (let b = 33; b <= 126; b++) keep.push(b);
    for (let b = 161; b <= 172; b++) keep.push(b);
    for (let b = 174; b <= 255; b++) keep.push(b);
    const toChar = new Array(256);
    let extra = 0;
    for (let b = 0; b < 256; b++) toChar[b] = String.fromCodePoint(keep.includes(b) ? b : 256 + extra++);
    const toByte = new Map(toChar.map((c, b) => [c, b]));
    return { toChar, toByte };
  }

  // The pre-tokenizer pattern of byte-level BPE.
  const WORD = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class Tokenizer {
    constructor(data) {
      this.tokens = data.tokens;
      this.special = data.special;
      this.id = new Map(this.tokens.map((t, i) => [t, i]));
      this.merge = new Map();  // "a,b" -> [rank, merged id]
      data.merges.forEach(([a, b], rank) => {
        const merged = this.id.get(this.tokens[a] + this.tokens[b]);
        if (merged !== undefined) this.merge.set(a + "," + b, [rank, merged]);
      });
      const table = byteTable();
      this.toChar = table.toChar;
      this.toByte = table.toByte;
      const names = Object.keys(this.special).map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
      this.specialPattern = new RegExp("(" + names.join("|") + ")");
      this.cache = new Map();
      this.reverseSpecial = new Set(Object.values(this.special));
    }

    // Token ids of one pre-tokenised word.
    word(text) {
      const cached = this.cache.get(text);
      if (cached) return cached;
      const bytes = new TextEncoder().encode(text);
      let parts = Array.from(bytes, (b) => this.id.get(this.toChar[b]));
      for (;;) {
        let best = null, at = -1;
        for (let i = 0; i + 1 < parts.length; i++) {
          const m = this.merge.get(parts[i] + "," + parts[i + 1]);
          if (m && (best === null || m[0] < best[0])) { best = m; at = i; }
        }
        if (best === null) break;
        parts.splice(at, 2, best[1]);
      }
      if (this.cache.size < 50000) this.cache.set(text, parts);
      return parts;
    }

    encode(text) {
      const ids = [];
      for (const piece of text.split(this.specialPattern)) {
        if (piece === "") continue;
        if (Object.prototype.hasOwnProperty.call(this.special, piece)) { ids.push(this.special[piece]); continue; }
        for (const m of piece.matchAll(WORD)) ids.push(...this.word(m[0]));
      }
      return ids;
    }

    // Text for a list of ids. Special tokens are skipped. A character split across tokens may
    // end in U+FFFD until its last byte arrives.
    decode(ids) {
      const bytes = [];
      for (const id of ids) {
        if (this.reverseSpecial.has(id)) continue;
        for (const ch of this.tokens[id]) bytes.push(this.toByte.get(ch));
      }
      return new TextDecoder("utf-8").decode(Uint8Array.from(bytes));
    }
  }

  root.Tokenizer = Tokenizer;
  if (typeof module !== "undefined") module.exports = { Tokenizer };
})(typeof window !== "undefined" ? window : globalThis);
