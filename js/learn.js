// How models learn: the CharModel trained live in the Pretrain station, and the Feedback
// signals shown in the Align and Reason stations.
// No DOM in this file; stations drive these models and draw what they report.
window.LLM = window.LLM || {};

(function (L) {
  const M = L.math;

  // A next-character model: one weight per (current char, next char) pair, trained by
  // full-batch gradient descent on cross-entropy loss over the corpus.
  class CharModel {
    // Build from raw text. Lowercases and keeps a–z, space and full stop: that is the vocabulary.
    static fromText(text, { seed = 7 } = {}) {
      return new CharModel(text.toLowerCase().replace(/\s+/g, " ").replace(/[^a-z .]/g, ""), seed);
    }

    constructor(clean, seed) {
      const chars = [...new Set(clean)].sort();
      const V = chars.length, ix = new Map(chars.map((c, i) => [c, i]));
      const C = [...Array(V)].map(() => new Float64Array(V));
      for (let i = 0; i < clean.length - 1; i++) C[ix.get(clean[i])][ix.get(clean[i + 1])]++;
      this.chars = chars;
      this._ix = ix;
      this._C = C;
      this._N = clean.length - 1;
      this._rowN = C.map((r) => r.reduce((a, b) => a + b, 0));
      // Lowest reachable loss: the entropy of the true next-char counts.
      let best = 0;
      C.forEach((r, a) => r.forEach((c, b) => { if (c) best -= c * Math.log(c / this._rowN[a]); }));
      this.bestLoss = best / this._N;
      this.uniformLoss = Math.log(V);
      const rng = M.rng(seed);
      this._W = [...Array(V)].map(() => new Float64Array(V).map(() => (rng() - 0.5) * 0.2));
      this.steps = 0;
      this._forward();
    }

    get size() { return this.chars.length; }
    // Raw loss; Infinity or NaN once training has blown up.
    get loss() { return this._loss; }
    get diverged() { return !Number.isFinite(this._loss) || this._loss > this.uniformLoss + 0.5; }
    // probs[a][b] = P(next char b | current char a)
    get probs() { return this._P; }

    // A copy of the weight matrix: changing it does not touch the model.
    get weights() { return this._W.map((r) => Float64Array.from(r)); }

    // The same model (vocabulary, counts, step count) with different weights, scored on the
    // same Corpus. The Edge station uses it to measure a quantized copy.
    withWeights(W) {
      if (W.length !== this.size || W.some((r) => r.length !== this.size)) throw new RangeError("weights must be " + this.size + "×" + this.size);
      const copy = Object.create(CharModel.prototype);
      Object.assign(copy, this);
      copy._W = W.map((r) => Float64Array.from(r));
      copy._forward();
      return copy;
    }

    // For each current character, the next character this model thinks most likely.
    topGuesses() { return this._P.map((row) => this.chars[row.indexOf(Math.max(...row))]); }

    step(lr, n = 1) {
      const V = this.size, W = this._W, C = this._C, rowN = this._rowN, N = this._N;
      for (let k = 0; k < n; k++) {
        const P = this._P; // fresh predictions each step; _forward() replaces them
        // Gradient of mean cross-entropy w.r.t. each weight: (predicted − actual) counts / N.
        for (let a = 0; a < V; a++) for (let b = 0; b < V; b++) W[a][b] -= lr * V * (rowN[a] * P[a][b] - C[a][b]) / N;
        this.steps++;
        this._forward();
      }
      return this;
    }

    sample(rng, length = 150, start = "t") {
      let c = this._ix.has(start) ? this._ix.get(start) : 0, s = this.chars[c];
      for (let i = 0; i < length; i++) {
        c = M.sampleIndex(this._P[c], rng());
        s += this.chars[c];
      }
      return s;
    }

    _forward() {
      let loss = 0;
      this._P = this._W.map((row, a) => {
        const p = M.softmax(Array.from(row));
        for (let b = 0; b < p.length; b++) if (this._C[a][b]) loss -= this._C[a][b] * Math.log(Math.max(p[b], 1e-12));
        return p;
      });
      this._loss = loss / this._N;
    }
  }

  L.CharModel = CharModel;

  // ---------- Feedback: the learning signals behind RLHF and reasoning RL ----------
  const Feedback = (L.Feedback = {});

  // Fit a reward model to human comparisons. prefs: [{ win: traits[], lose: traits[] }].
  // Bradley–Terry: P(win preferred) = sigmoid(w · (win − lose)), fitted by gradient ascent
  // with light L2, so a single comparison cannot push weights to infinity.
  Feedback.fitRewardModel = function (prefs) {
    const dims = prefs.length ? prefs[0].win.length : 0;
    let w = new Array(dims).fill(0);
    for (let it = 0; it < 400 && prefs.length; it++) {
      const g = w.map((x) => -0.05 * x);
      for (const { win, lose } of prefs) {
        const d = M.sub(win, lose);
        const p = M.sigmoid(M.dot(w, d));
        d.forEach((x, i) => (g[i] += (1 - p) * x));
      }
      w = w.map((x, i) => x + 0.3 * g[i]);
    }
    return { weights: w, score: (traits) => (dims ? M.dot(w, traits) : 0) };
  };

  // Draw one answer from [{ answer, p, correct }] using a roll in [0, 1).
  Feedback.drawAnswer = function (odds, roll) {
    let acc = 0;
    for (const o of odds) { acc += o.p; if (roll < acc) return o; }
    return odds[odds.length - 1];
  };

  // Majority vote over answer strings. Ties are broken with rng(), so call sites that
  // simulate and call sites that display follow the same rule.
  Feedback.majorityVote = function (answers, rng) {
    const counts = new Map();
    for (const a of answers) counts.set(a, (counts.get(a) || 0) + 1);
    const max = Math.max(...counts.values());
    const tied = [...counts].filter(([, c]) => c === max).map(([a]) => a);
    return { counts, tied, winner: tied[Math.floor(rng() * tied.length)] };
  };

  // Self-consistency: how often does a majority vote over `paths` sampled answers land on
  // a correct one? Monte Carlo over `trials` runs.
  Feedback.votingAccuracy = function (odds, paths, trials, rng) {
    let ok = 0;
    for (let t = 0; t < trials; t++) {
      const answers = [];
      for (let i = 0; i < paths; i++) answers.push(Feedback.drawAnswer(odds, rng()).answer);
      const winner = Feedback.majorityVote(answers, rng).winner;
      if (odds.find((o) => o.answer === winner).correct) ok++;
    }
    return ok / trials;
  };

  // GRPO: each answer's advantage is its reward minus the group mean, divided by the
  // group's spread. Zero spread means every answer scored the same: no learning signal.
  Feedback.groupAdvantages = function (rewards) {
    const mean = M.mean(rewards), spread = M.std(rewards);
    return { mean, spread, advantages: rewards.map((r) => (spread > 0 ? (r - mean) / spread : 0)) };
  };
})(window.LLM);
