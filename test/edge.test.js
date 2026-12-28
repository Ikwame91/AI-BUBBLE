// The Edge station: quantizing weights to fewer bits (L.quantize in core.js) and scoring the
// quantized copy of the Pretrain CharModel (CharModel.withWeights in learn.js).
const test = require("node:test");
const assert = require("node:assert/strict");
const load = require("./load");

const L = load("corpus.js", "core.js", "learn.js");
const trained = L.CharModel.fromText(L.CORPUS).step(0.5, 300);
const W = trained.weights;
const n = W.length * W.length;
const lossAt = (bits, per = "row") => trained.withWeights(L.quantize(W, bits, { per }).rows).loss;
const agreement = (bits, per = "row") => {
  const g = trained.topGuesses();
  return trained.withWeights(L.quantize(W, bits, { per }).rows).topGuesses().filter((c, i) => c === g[i]).length;
};

test("32 bits leaves every weight exactly as it was", () => {
  const q = L.quantize(W, 32);
  assert.equal(q.bytes, n * 4);
  assert.equal(q.maxError, 0);
  q.rows.forEach((r, i) => r.forEach((x, j) => assert.equal(x, W[i][j])));
});

test("codes stay in range and every weight is within half a step of the original", () => {
  for (const bits of [8, 4, 3, 2]) {
    for (const per of ["row", "tensor"]) {
      const q = L.quantize(W, bits, { per });
      const qmax = 2 ** (bits - 1) - 1;
      q.codes.forEach((r, i) => r.forEach((c, j) => {
        const scale = q.scales[per === "tensor" ? 0 : i];
        assert.ok(Number.isInteger(c) && Math.abs(c) <= qmax, `${bits}-bit ${per}: code ${c}`);
        assert.ok(Math.abs(c * scale - W[i][j]) <= scale / 2 + 1e-12, `${bits}-bit ${per}: weight ${i},${j}`);
        assert.equal(q.rows[i][j], c * scale);
      }));
      assert.equal(q.levels, 2 * qmax + 1);
    }
  }
});

test("8 bits is about four times smaller than 32-bit floats", () => {
  const q = L.quantize(W, 8, { per: "tensor" });
  assert.equal(q.bytes, n + 4); // one byte per weight plus one float scale
  assert.ok(q.floatBytes / q.bytes > 3.9);
  assert.equal(L.quantize(W, 4, { per: "row" }).bytes, n / 2 + W.length * 4);
});

test("8-bit weights write and score almost exactly like the original", () => {
  assert.ok(Math.abs(lossAt(8) - trained.loss) < 0.005, `${lossAt(8)} vs ${trained.loss}`);
  assert.equal(agreement(8), trained.size);
});

test("fewer bits never makes the model better", () => {
  for (const per of ["row", "tensor"]) {
    let prev = trained.loss - 1e-9;
    for (const bits of [8, 4, 3, 2]) {
      const loss = lossAt(bits, per);
      assert.ok(loss >= prev, `${per}: ${bits}-bit loss ${loss} below ${prev}`);
      prev = loss;
    }
  }
});

test("a scale per row loses less than one scale for the whole matrix", () => {
  for (const bits of [4, 3, 2]) assert.ok(lossAt(bits, "row") < lossAt(bits, "tensor"), `${bits}-bit`);
  const rowScales = L.quantize(W, 4, { per: "row" }).scales, tensorScale = L.quantize(W, 4, { per: "tensor" }).scales[0];
  rowScales.forEach((s) => assert.ok(s <= tensorScale + 1e-12));
});

test("an all-zero row stays zero instead of dividing by zero", () => {
  const q = L.quantize([[0, 0, 0], [1, -2, 0.5]], 4);
  assert.deepEqual(Array.from(q.rows[0]), [0, 0, 0]);
  q.rows.flat().forEach((x) => assert.ok(Number.isFinite(x)));
});

test("1 bit or a fraction of a bit is refused", () => {
  assert.throws(() => L.quantize(W, 1), { name: "RangeError" });
  assert.throws(() => L.quantize(W, 2.5), { name: "RangeError" });
});

test("withWeights scores a copy and leaves the original model alone", () => {
  const before = trained.loss;
  const zeros = W.map((r) => r.map(() => 0));
  const flat = trained.withWeights(zeros);
  assert.ok(Math.abs(flat.loss - trained.uniformLoss) < 1e-9); // all-equal weights = random guessing
  assert.equal(trained.loss, before);
  assert.throws(() => trained.withWeights([[1]]), { name: "RangeError" });
});
