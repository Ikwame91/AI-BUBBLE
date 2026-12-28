// Part 3: building with LLMs — retrieval, the assembled prompt, and the tool-use loop.
window.LLM = window.LLM || {};

(function (L) {
  const U = L.ui;
  const S = (L.sections = L.sections || {});

  S.build = function () {
    const retriever = new L.Retriever(L.DOCS);
    const q = U.$("#rag-q");
    const SYSTEM = "You are a helpful assistant. Answer using only the sources below and cite them like [1]. If the sources do not contain the answer, say so.";
    const HISTORY = [["user", "What is a token?"], ["assistant", "A token is a chunk of text, often a word or part of one, that the model reads as a single unit [1]."]];
    const WINDOW = 2048;

    function render() {
      const res = retriever.search(q.value);
      const picked = res.filter((r) => r.score > 0).slice(0, 3);
      U.$("#rag-results").innerHTML = res.slice(0, 5).map((r, i) => {
        const inPrompt = picked.includes(r);
        let text = U.esc(r.doc.text);
        r.hits.forEach((h) => (text = text.replace(new RegExp(`\\b(${h}[a-z]*)`, "gi"), "<mark>$1</mark>")));
        return `<div class="rag-doc${inPrompt ? " in" : ""}"><header><span>${inPrompt ? `[${picked.indexOf(r) + 1}] ` : ""}${U.esc(r.doc.title)}</span><span class="num">similarity ${r.score.toFixed(3)}${inPrompt ? " · sent" : ""}</span></header><p>${text}</p></div>`;
      }).join("") + `<p class="hint">Ranking uses TF-IDF word overlap across ${L.DOCS.length} documents. Production systems use embedding vectors (Step 2) and a reranker, but the job is the same: pick the few passages worth pasting into the prompt.</p>`;

      const sources = picked.map((r, i) => `<source id="${i + 1}" title="${r.doc.title}">\n${r.doc.text}\n</source>`).join("\n");
      const hist = HISTORY.map(([r, t]) => `${r}: ${t}`).join("\n");
      const parts = [
        ["system", SYSTEM, "var(--accent)"],
        ["sources", sources || "(no matching sources)", "var(--pick)"],
        ["history", hist, "var(--muted)"],
        ["question", q.value, "var(--good)"],
      ];
      const toks = parts.map(([, t]) => L.estimateTokens(t));
      const used = toks.reduce((a, b) => a + b, 0);
      U.$("#ctx-bar").innerHTML = parts.map(([, , c], i) => `<i style="width:${(toks[i] / WINDOW) * 100}%;background:${c}"></i>`).join("");
      U.$("#ctx-bar").nextElementSibling?.classList.contains("ctx-legend") && U.$("#ctx-bar").nextElementSibling.remove();
      U.$("#ctx-bar").insertAdjacentHTML("afterend", `<div class="ctx-legend">${parts.map(([n, , c], i) => `<span><i style="background:${c}"></i>${n} ${toks[i]}</span>`).join("")}<span>free for the answer: ${WINDOW - used} of a ${WINDOW.toLocaleString()}-token window</span></div>`);
      U.$("#rag-prompt").innerHTML =
        `<span class="k">system:</span> ${U.esc(SYSTEM)}\n\n` +
        (sources ? `<span class="p">${U.esc(sources)}</span>\n\n` : `<span class="c">(no sources matched)</span>\n\n`) +
        `<span class="c"># earlier turns are re-sent every time</span>\n${HISTORY.map(([r, t]) => `<span class="k">${r}:</span> ${U.esc(t)}`).join("\n")}\n` +
        `<span class="k">user:</span> ${U.esc(q.value)}\n<span class="k">assistant:</span> <span class="c">▌ the model starts generating here, one token at a time</span>`;
    }
    q.addEventListener("input", render);
    render();
    agent();
    U.copy(U.$("#copy-chat"), () => U.$("#chat-code").textContent);
  };

  // ---------- agent loop walkthrough ----------
  const STEPS = [
    ["The app sends the question and a tool list", "the model sees tool names, descriptions, and JSON schemas",
`POST /v1/messages
{
  "model": "claude-opus-5-5",
  "tools": [{
    "name": "get_forecast",
    "description": "Weather forecast for a city",
    "input_schema": {"type": "object",
      "properties": {"city": {"type": "string"},
                     "day": {"enum": ["today", "tomorrow"]}}}
  }],
  "messages": [
    {"role": "user",
     "content": "Do I need an umbrella in Lisbon tomorrow?"}
  ]
}`],
    ["The model asks for a tool instead of answering", "it is still next-token prediction: it was trained to write this JSON shape",
`{
  "role": "assistant",
  "stop_reason": "tool_use",
  "content": [
    {"type": "text", "text": "Let me check the forecast."},
    {"type": "tool_use", "id": "toolu_01A",
     "name": "get_forecast",
     "input": {"city": "Lisbon", "day": "tomorrow"}}
  ]
}`],
    ["Your code runs the tool", "the model never runs anything itself; your program does",
`# in your app, not in the model
result = get_forecast(city="Lisbon", day="tomorrow")
# → {"rain_chance": 0.7, "high_c": 17}`],
    ["The app sends everything back, plus the result", "the full history again, since the model has no memory",
`"messages": [
  {"role": "user", "content": "Do I need an umbrella..."},
  {"role": "assistant", "content": [ ...tool_use toolu_01A... ]},
  {"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": "toolu_01A",
     "content": "{\\"rain_chance\\": 0.7, \\"high_c\\": 17}"}
  ]}
]`],
    ["The model writes the final answer", "stop_reason is end_turn, so the loop stops",
`{
  "role": "assistant",
  "stop_reason": "end_turn",
  "content": [{"type": "text", "text":
    "Yes, take one. There's a 70% chance of rain in Lisbon tomorrow, with a high of 17 °C."}]
}`],
    ["An agent is this loop, repeated", "coding agents, research agents and computer-use agents all work this way",
`while response.stop_reason == "tool_use":
    run every tool the model asked for
    append the results to messages
    response = call the model again

# Claude Code: tools = read_file, edit_file, run_tests, ...
# Perplexity-style search: tools = web_search, fetch_page
# MCP (Model Context Protocol) is a standard way to plug
# tools and data sources into any model app.`],
  ];
  function agent() {
    let i = 0;
    const list = U.$("#agent-steps");
    list.innerHTML = STEPS.map(([t, s], k) => `<li data-k="${k}"><div>${U.esc(t)}<small>${U.esc(s)}</small></div></li>`).join("");
    function show() {
      list.querySelectorAll("li").forEach((li, k) => li.classList.toggle("on", k === i));
      U.$("#agent-msg").textContent = STEPS[i][2];
      U.$("#agent-prev").disabled = i === 0;
      U.$("#agent-next").textContent = i === STEPS.length - 1 ? "Start over" : "Next step";
    }
    list.onclick = (e) => { const li = e.target.closest("li"); if (li) { i = +li.dataset.k; show(); } };
    U.$("#agent-next").onclick = () => { i = (i + 1) % STEPS.length; show(); };
    U.$("#agent-prev").onclick = () => { i = Math.max(0, i - 1); show(); };
    show();
  }

  // ================= 9 EDGE: quantize the Pretrain model and measure what it costs =================
  S.edge = function () {
    const M = L.math;
    const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    // The same CharModel the Pretrain station trains, taken to 300 steps so it writes word-ish text.
    const base = L.CharModel.fromText(L.CORPUS).step(0.5, 300);
    const W = base.weights;
    const guesses = base.topGuesses();
    const label = (c) => (c === " " ? "␣" : c);
    let bits = 8, per = "row", row = Math.max(0, base.chars.indexOf("t"));

    const kb = (b) => (b >= 1000 ? (b / 1000).toFixed(2) + " KB" : b + " B");
    U.$("#edge-row").innerHTML = base.chars.map((c, i) => `<option value="${i}"${i === row ? " selected" : ""}>${label(c)}</option>`).join("");

    function render() {
      const q = L.quantize(W, bits, { per });
      const small = base.withWeights(q.rows);
      const agree = small.topGuesses().filter((c, i) => c === guesses[i]).length;
      const dLoss = small.loss - base.loss;
      U.$("#edge-stats").innerHTML =
        `<div><span>Size</span><strong>${kb(q.bytes)}</strong><small>${bits >= 32 ? "the original" : `${(q.floatBytes / q.bytes).toFixed(1)}× smaller than ${kb(q.floatBytes)}, counting ${q.scales.length} scale${q.scales.length === 1 ? "" : "s"}`}</small></div>` +
        `<div class="${dLoss > 0.05 ? "worse" : ""}"><span>Loss on the Corpus</span><strong>${small.loss.toFixed(3)}</strong><small>${bits >= 32 ? `best possible ${base.bestLoss.toFixed(3)}` : `${dLoss >= 0 ? "+" : ""}${dLoss.toFixed(3)} vs the original`}</small></div>` +
        `<div class="${agree < base.size ? "worse" : ""}"><span>Same top guess</span><strong>${agree} of ${base.size}</strong><small>letters whose likeliest next letter is unchanged</small></div>`;

      // One row: original weights (hollow) against their rounded values (filled), on the grid of allowed levels.
      const svg = U.$("#edge-chart"), Wd = 440, H = 170, padL = 30, padR = 8, padT = 10, padB = 22;
      const orig = Array.from(W[row]), rounded = q.rows[row];
      const top = Math.max(1e-9, ...orig.map(Math.abs), ...rounded.map(Math.abs)) * 1.08;
      const X = (j) => padL + (j + 0.5) * ((Wd - padL - padR) / orig.length);
      const Y = (v) => padT + (1 - (v + top) / (2 * top)) * (H - padT - padB);
      let g = `<line x1="${padL}" x2="${Wd - padR}" y1="${Y(0)}" y2="${Y(0)}" style="stroke:var(--line)"/>`;
      g += `<text x="${padL - 4}" y="${Y(top / 1.08) + 3}" text-anchor="end">${(top / 1.08).toFixed(1)}</text><text x="${padL - 4}" y="${Y(0) + 3}" text-anchor="end">0</text><text x="${padL - 4}" y="${Y(-top / 1.08) + 3}" text-anchor="end">${(-top / 1.08).toFixed(1)}</text>`;
      if (q.levels <= 31) {
        const sc = q.scales[per === "tensor" ? 0 : row], qmax = (q.levels - 1) / 2;
        for (let k = -qmax; k <= qmax; k++) if (Math.abs(k * sc) <= top) g += `<line x1="${padL}" x2="${Wd - padR}" y1="${Y(k * sc).toFixed(1)}" y2="${Y(k * sc).toFixed(1)}" style="stroke:var(--pick);opacity:0.35" stroke-dasharray="2 3"/>`;
      }
      const acc = css("--accent") || "#2a3acf", pick = css("--pick") || "#b4530a";
      orig.forEach((v, j) => {
        g += `<line x1="${X(j)}" x2="${X(j)}" y1="${Y(v).toFixed(1)}" y2="${Y(rounded[j]).toFixed(1)}" style="stroke:${pick}" stroke-width="1.5"/>`;
        g += `<circle cx="${X(j)}" cy="${Y(v).toFixed(1)}" r="3.4" style="fill:none;stroke:${acc}" stroke-width="1.5"/>`;
        if (bits < 32) g += `<rect x="${X(j) - 2.2}" y="${(Y(rounded[j]) - 2.2).toFixed(1)}" width="4.4" height="4.4" style="fill:${pick}"/>`;
        g += `<text x="${X(j)}" y="${H - 6}" text-anchor="middle">${label(base.chars[j])}</text>`;
      });
      svg.innerHTML = g;
      U.$("#edge-legend").innerHTML = bits >= 32
        ? `Circles are the trained weights for each possible next letter after "${U.esc(label(base.chars[row]))}". Pick fewer bits to round them.`
        : `Circles are the trained weights, squares are what is stored after rounding to ${q.levels} levels${q.levels <= 31 ? " (dotted lines)" : ""}. Largest rounding error anywhere in the matrix: ${q.maxError.toFixed(3)}.`;

      U.$("#edge-sample-float").textContent = base.sample(M.rng(5), 120);
      U.$("#edge-sample-q-label").textContent = bits >= 32 ? "32-bit (pick fewer bits)" : `${bits}-bit, ${per === "row" ? "one scale per row" : "one scale for everything"}`;
      U.$("#edge-sample-q").textContent = small.sample(M.rng(5), 120);
    }

    U.seg(U.$("#edge-bits"), [["32", "32-bit float"], ["8", "8-bit"], ["4", "4-bit"], ["3", "3-bit"], ["2", "2-bit"]], String(bits), (k) => { bits = +k; render(); });
    U.seg(U.$("#edge-per"), [["row", "One scale per row"], ["tensor", "One scale for the whole matrix"]], per, (k) => { per = k; render(); });
    U.$("#edge-row").onchange = (e) => { row = +e.target.value; render(); };
    L.onTheme.push(render);
    render();
  };
})(window.LLM);
