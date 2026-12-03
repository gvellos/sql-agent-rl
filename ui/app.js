// Chat UI for the SQL agent API: pick a model and a database, ask, watch the agent's steps stream in.
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
};

const state = { models: [], databases: [], exampleId: null, exampleText: null };

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

// ---------- pickers, schema, examples ----------
async function init() {
  [state.models, state.databases] = await Promise.all([getJSON("api/models"), getJSON("api/databases")]);
  const remembered = (k) => { try { return localStorage.getItem(k); } catch { return null; } };

  for (const m of state.models) $("model").append(el("option", { value: m.name, text: m.name }));
  for (const d of state.databases) $("database").append(el("option", { value: d.id, text: d.id }));
  const m = remembered("model"), d = remembered("database");
  if (m && state.models.some((x) => x.name === m)) $("model").value = m;
  if (d && state.databases.some((x) => x.id === d)) $("database").value = d;

  $("model").addEventListener("change", onModel);
  $("database").addEventListener("change", onDatabase);
  onModel();
  await onDatabase();
}

function remember(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } }

function onModel() {
  const m = state.models.find((x) => x.name === $("model").value);
  $("model-note").textContent = m ? m.description : "";
  remember("model", $("model").value);
}

async function onDatabase() {
  const db = $("database").value;
  remember("database", db);
  clearExample();
  const [schema, examples] = await Promise.all([
    getJSON(`api/databases/${encodeURIComponent(db)}/schema`),
    getJSON(`api/databases/${encodeURIComponent(db)}/examples`),
  ]);
  $("table-count").textContent = `· ${schema.tables.length} tables`;
  $("schema").replaceChildren(...schema.tables.map((t) => el("details", {},
    el("summary", { text: t.name }),
    el("ul", {}, ...t.columns.map((c) =>
      el("li", { class: c.primary_key ? "pk" : "", text: `${c.name}${c.type ? " " + c.type : ""}${c.primary_key ? " · key" : ""}` }))))));

  const list = $("examples");
  list.replaceChildren();
  if (!examples.length) list.append(el("li", { class: "muted", text: "No examples for this database." }));
  for (const ex of examples) {
    const b = el("button", { type: "button" }, ex.question, el("span", { class: "level", text: ex.difficulty }));
    b.addEventListener("click", () => {
      $("question").value = ex.question;
      $("evidence").value = ex.evidence;
      $("evidence").closest("details").open = Boolean(ex.evidence);
      state.exampleId = ex.id;
      state.exampleText = ex.question;
      $("question").focus();
    });
    list.append(el("li", {}, b));
  }
}

function clearExample() { state.exampleId = null; state.exampleText = null; }

// ---------- asking ----------
$("ask").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const body = { question, db_id: $("database").value, model: $("model").value, evidence: $("evidence").value.trim() };
  // Only an unedited example can be checked against its reference answer.
  if (state.exampleId && state.exampleText === question) body.example_id = state.exampleId;
  $("submit").disabled = true;
  $("empty").hidden = true;
  const run = newRun(body);
  try {
    await stream(body, run);
  } catch (err) {
    run.fail(String(err.message || err));
  } finally {
    $("submit").disabled = false;
  }
});

$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("ask").requestSubmit();
});

async function stream(body, run) {
  const r = await fetch("api/ask/stream", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new Error(detail.detail || `HTTP ${r.status}`);
  }
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const frame = buf.slice(0, i);
      buf = buf.slice(i + 2);
      const kind = /^event: (.*)$/m.exec(frame)?.[1];
      const data = /^data: (.*)$/m.exec(frame)?.[1];
      if (!kind || data == null) continue;
      const payload = JSON.parse(data);
      if (kind === "step") run.step(payload);
      else if (kind === "done") return run.done(payload);
      else if (kind === "error") return run.fail(payload.text);
    }
  }
  run.fail("The connection closed before the agent finished.");
}

// ---------- rendering one run ----------
function newRun(body) {
  const started = performance.now();
  const steps = el("ol", { class: "steps" });
  const working = el("div", { class: "working", text: `${body.model} is working` });
  const meta = el("span", { class: "run-meta", text: `${body.model} · ${body.db_id}` });
  const card = el("article", { class: "run" },
    el("div", { class: "run-head" }, el("div", { class: "run-q", text: body.question }), meta),
    steps, working);
  $("runs").prepend(card);
  let n = 0;

  const addStep = (dotClass, dotText, ...content) =>
    steps.append(el("li", { class: "step" }, el("span", { class: `dot ${dotClass}`, text: dotText }), el("div", {}, ...content)));

  return {
    step(e) {
      if (e.role === "assistant") {
        if (e.text && e.text.trim()) addStep("", "…", el("div", { class: "step-title", text: "Model" }), el("p", { class: "thought", text: e.text.trim() }));
        for (const c of e.tool_calls) {
          n += 1;
          const sql = c.args && c.args.query;
          const arg = c.args && c.args.table ? `(${c.args.table})` : "";
          addStep("call", String(n), el("div", { class: "step-title" }, el("b", { text: c.name + arg })),
            sql ? el("pre", { class: "sql", text: sql }) : null);
        }
      } else if (e.role === "tool") {
        addStep(e.is_error ? "err" : "", e.is_error ? "!" : "↳",
          el("div", { class: "step-title", text: e.is_error ? `${e.name} failed` : `${e.name} result` }),
          el("pre", { class: e.is_error ? "err" : "", text: e.content }));
      } else if (e.role === "user") {
        addStep("", "↻", el("div", { class: "step-title", text: "Nudge: " + e.text }));
      } else if (e.role === "error") {
        addStep("err", "!", el("div", { class: "step-title", text: "Error" }), el("pre", { class: "err", text: e.text }));
      }
      steps.lastElementChild?.scrollIntoView({ block: "nearest" });
    },

    done(a) {
      working.remove();
      const secs = ((performance.now() - started) / 1000).toFixed(1);
      meta.textContent = `${body.model} · ${body.db_id} · ${a.turns} turn${a.turns === 1 ? "" : "s"} · ${a.output_tokens} tokens written · ${secs}s`;
      const badges = el("div", { class: "badges" });
      const stops = { submitted: ["Answer submitted", "neutral"], max_turns: ["Ran out of turns", "warn"],
        no_tool_calls: ["Stopped without submitting", "warn"], refused: ["Refused", "warn"], error: ["Error", "bad"] };
      const [label, cls] = stops[a.stop] || [a.stop, "neutral"];
      badges.append(el("span", { class: `badge ${cls}`, text: label }));
      if (a.correct === true) badges.append(el("span", { class: "badge good", text: "✓ Matches the reference answer" }));
      if (a.correct === false) badges.append(el("span", { class: "badge bad", text: "✗ Differs from the reference answer" }));

      const box = el("section", { class: "answer" }, badges);
      if (a.submitted_sql) box.append(el("h3", { text: "Final SQL" }), el("pre", { class: "sql", text: a.submitted_sql }));
      if (a.result && a.result.error) box.append(el("pre", { class: "err", text: a.result.error }));
      else if (a.result) box.append(el("h3", { text: resultTitle(a.result) }), resultTable(a.result));
      if (a.reference_sql) {
        box.append(el("details", { class: "reference" }, el("summary", { text: "Reference SQL" }), el("pre", { class: "sql", text: a.reference_sql })));
      }
      card.append(box);
    },

    fail(msg) {
      working.remove();
      card.append(el("section", { class: "answer" },
        el("div", { class: "badges" }, el("span", { class: "badge bad", text: "Request failed" })),
        el("pre", { class: "err", text: msg })));
    },
  };
}

function resultTitle(r) {
  const n = r.rows.length;
  return `Result · ${n}${r.truncated ? "+" : ""} row${n === 1 ? "" : "s"}${r.truncated ? " (first " + n + " shown)" : ""}`;
}

function resultTable(r) {
  const head = el("tr", {}, ...r.columns.map((c) => el("th", { text: c })));
  const rows = r.rows.map((row) => el("tr", {}, ...row.map((v) => {
    if (v === null) return el("td", { class: "null", text: "NULL" });
    return el("td", { class: typeof v === "number" ? "num" : "", text: String(v) });
  })));
  if (!rows.length) rows.push(el("tr", {}, el("td", { class: "null", colspan: String(r.columns.length || 1), text: "(no rows)" })));
  return el("div", { class: "table-wrap" }, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)));
}

init().catch((err) => {
  $("empty").textContent = `Could not reach the API: ${err.message}`;
});
