// node web/test_tokenizer.js web/tokenizer.json cases.json
const fs = require("fs");
const { Tokenizer } = require("./tokenizer.js");
const tok = new Tokenizer(JSON.parse(fs.readFileSync(process.argv[2], "utf8")));
const cases = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
let bad = 0;
for (const c of cases) {
  const ids = tok.encode(c.text);
  const decoded = tok.decode(c.ids);
  if (JSON.stringify(ids) !== JSON.stringify(c.ids) || decoded !== c.decoded) {
    if (bad++ < 5) console.log("MISMATCH", JSON.stringify(c.text), "\n  want", c.ids.slice(0, 20), "\n  got ", ids.slice(0, 20),
      decoded !== c.decoded ? "\n  decode differs: " + JSON.stringify(decoded) + " vs " + JSON.stringify(c.decoded) : "");
  }
}
console.log(`${cases.length - bad}/${cases.length} cases identical to the Hugging Face tokenizer`);
process.exit(bad ? 1 : 0);
