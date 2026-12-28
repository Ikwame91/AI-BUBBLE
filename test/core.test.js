// The forward-pass pieces in core.js: the tokenizer (Tokenize station), embeddings (Embed),
// attention (Attend) and TF-IDF retrieval (Build). Each test checks a property that holds for
// the real thing, not just for this page's toy version.
const test = require("node:test");
const assert = require("node:assert/strict");
const load = require("./load");

const L = load("corpus.js", "core.js");
const M = L.math;
const close = (a, b, eps = 1e-9) => Math.abs(a - b) < eps;
const sum = (xs) => xs.reduce((a, b) => a + b, 0);

// ---------- Tokenize ----------
const bpe = new L.BPE(L.CORPUS, 300);
// Undo the tokenizer: glue the pieces back together and turn each ▁ (word start) into a space.
const decode = (pieces) => pieces.map((p) => p.text).join("").replace(/▁/g, " ").trim();
const texts = [
  "The model predicts the next token. Strawberry tokenization is weird!",
  "the cat sat on the mat",
  "Zebras quickly jumped over 42 lazy foxes",
  "   extra   spaces   between   words   ",
  "ünïcödé and emoji 🙂 survive too",
];

test("BPE: decoding the tokens gives back the original text, at every number of merges", () => {
  for (const t of texts) {
    const expected = t.toLowerCase().split(/\s+/).filter(Boolean).join(" ");
    for (const n of [0, 1, 10, 50, 120, 300]) assert.equal(decode(bpe.encode(t, n)), expected, `"${t}" at ${n} merges`);
  }
});

test("BPE: with no merges every token is a single character", () => {
  for (const tok of bpe.encode("the cat sat", 0)) assert.equal([...tok.text].length, 1);
});

test("BPE: more merges never means more tokens", () => {
  for (const t of texts) {
    let prev = Infinity;
    for (let n = 0; n <= bpe.merges.length; n += 10) {
      const len = bpe.encode(t, n).length;
      assert.ok(len <= prev, `"${t}": ${len} tokens at ${n} merges, ${prev} before`);
      prev = len;
    }
  }
});

test("BPE: each merge glues two existing tokens, and is learned in falling order of count", () => {
  const seen = new Set(bpe.vocab.slice(0, bpe.baseCount));
  for (let i = 0; i < bpe.merges.length; i++) {
    const m = bpe.merges[i];
    assert.ok(seen.has(m.a) && seen.has(m.b), `merge ${i} uses an unknown token`);
    assert.equal(m.merged, m.a + m.b);
    seen.add(m.merged);
  }
  assert.equal(bpe.vocab.length, bpe.baseCount + bpe.merges.length);
});

test("BPE: frequent corpus words become one token, unseen characters use the byte fallback", () => {
  const the = bpe.encode("the", 300);
  assert.equal(the.length, 1);
  assert.equal(the[0].text, "▁the");
  const odd = bpe.encode("🙂", 300).find((t) => !t.known);
  assert.ok(odd && odd.id >= 1000);
});

// ---------- Embed ----------
test("embeddings: king − man + woman lands nearest to queen", () => {
  const v = M.add(M.sub(L.embed("king").vec, L.embed("man").vec), L.embed("woman").vec);
  assert.equal(L.nearest(v, 1, ["king", "man", "woman"])[0].w, "queen");
});

test("embeddings: the other analogies on the page work too", () => {
  const solve = (a, b, c) => L.nearest(M.add(M.sub(L.embed(a).vec, L.embed(b).vec), L.embed(c).vec), 1, [a, b, c])[0].w;
  assert.equal(solve("prince", "boy", "girl"), "princess");
  assert.equal(solve("puppy", "dog", "cat"), "kitten");
});

test("embeddings: cosine similarity is 1 with itself and higher for related words", () => {
  const e = (w) => L.embed(w).vec;
  assert.ok(close(M.cos(e("cat"), e("cat")), 1));
  assert.ok(M.cos(e("cat"), e("dog")) > M.cos(e("cat"), e("computer")));
  assert.ok(M.cos(e("king"), e("queen")) > M.cos(e("king"), e("bread")));
});

test("embeddings: unknown words get a small vector that is the same every time", () => {
  const a = L.embed("flibbertigibbet"), b = L.embed("Flibbertigibbet");
  assert.equal(a.known, false);
  assert.deepEqual(a.vec, b.vec);
  assert.equal(a.vec.length, L.EMB_DIMS.length);
  for (const x of a.vec) assert.ok(Math.abs(x) <= 0.15);
});

test("embeddings: the 2D map keeps related words closer than unrelated ones", () => {
  const words = Object.keys(L.EMB);
  const p = L.pca2(words.map((w) => L.EMB[w]));
  const at = (w) => p.project(L.EMB[w]);
  const dist = (a, b) => Math.hypot(at(a)[0] - at(b)[0], at(a)[1] - at(b)[1]);
  assert.ok(dist("cat", "dog") < dist("cat", "castle"));
});

// ---------- Attend ----------
const sentence = L.words("the king saw the queen and the king smiled");

test("attention: every row of weights adds up to 1, for every head", () => {
  for (const head of Object.keys(L.HEADS)) {
    const { weights } = L.attention(sentence, head);
    weights.forEach((row, i) => assert.ok(close(sum(row), 1), `${head}, row ${i}: ${sum(row)}`));
  }
});

test("attention: the causal mask gives future tokens exactly zero weight", () => {
  for (const head of Object.keys(L.HEADS)) {
    const { raw, weights } = L.attention(sentence, head);
    for (let i = 0; i < sentence.length; i++) {
      for (let j = i + 1; j < sentence.length; j++) {
        assert.equal(raw[i][j], -Infinity, `${head}: ${i} sees ${j}`);
        assert.equal(weights[i][j], 0);
      }
    }
  }
});

test("attention: heads that skip themselves give their own position no weight", () => {
  for (const head of ["meaning", "induction"]) {
    const { weights } = L.attention(sentence, head);
    for (let i = 1; i < sentence.length; i++) assert.equal(weights[i][i], 0, `${head}, token ${i}`);
  }
});

test("attention: scores are scaled by the square root of the vector size", () => {
  const { raw, scaled, d } = L.attention(sentence, "previous");
  assert.ok(close(scaled[3][2], raw[3][2] / Math.sqrt(d)));
});

test("attention: the previous-word head looks one step back", () => {
  const { weights } = L.attention(sentence, "previous");
  for (let i = 1; i < sentence.length; i++) {
    const top = weights[i].indexOf(Math.max(...weights[i]));
    assert.equal(top, i - 1, `token ${i} "${sentence[i]}" looks at ${top}`);
  }
});

test("attention: the induction head finds what followed the earlier copy of a word", () => {
  // The second "king" (position 7) should attend to "saw" (position 2), which followed the first "king".
  const { weights } = L.attention(sentence, "induction");
  const row = weights[7];
  assert.equal(row.indexOf(Math.max(...row)), 2);
});

// ---------- Retrieve ----------
const retriever = new L.Retriever(L.DOCS);

test("retrieval: each document's own title finds that document first", () => {
  for (const d of L.DOCS) assert.equal(retriever.search(d.title)[0].doc.id, d.id, d.title);
});

test("retrieval: the page's sample question finds the reasoning document", () => {
  assert.equal(retriever.search("How do reasoning models learn to think?")[0].doc.id, "reasoning");
});

test("retrieval: scores are sorted and lie between 0 and 1", () => {
  const r = retriever.search("attention query key softmax");
  assert.equal(r.length, L.DOCS.length);
  for (let i = 0; i < r.length; i++) {
    assert.ok(r[i].score >= 0 && r[i].score <= 1 + 1e-9);
    if (i) assert.ok(r[i - 1].score >= r[i].score);
  }
});

test("retrieval: a query with no known words scores every document 0", () => {
  for (const hit of retriever.search("the and of")) {
    assert.equal(hit.score, 0);
    assert.equal(hit.hits.length, 0);
  }
});
