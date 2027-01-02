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
  const health = await getJSON("api/health");
  [state.models, state.databases] = await Promise.all([getJSON("api/models"), getJSON("api/databases")]);
  $("own-data").hidden = !health.workspace;
  const remembered = (k) => { try { return localStorage.getItem(k); } catch { return null; } };

  for (const m of state.models) $("model").append(el("option", { value: m.name, text: m.name }));
  fillDatabases();
  const m = remembered("model"), d = remembered("database"), n = remembered("attempts");
  if (n && [...$("attempts").options].some((o) => o.value === n)) $("attempts").value = n;
  $("attempts").addEventListener("change", () => remember("attempts", $("attempts").value));
  if (m && state.models.some((x) => x.name === m)) $("model").value = m;
  if (d && state.databases.some((x) => x.id === d)) $("database").value = d;

  $("model").addEventListener("change", onModel);
  $("database").addEventListener("change", onDatabase);
  onModel();
  await onDatabase();
}

function fillDatabases() {
  const group = (label, own) => {
    const dbs = state.databases.filter((d) => Boolean(d.own) === own);
    return dbs.length ? el("optgroup", { label }, ...dbs.map((d) => el("option", { value: d.id, text: d.id }))) : "";
  };
  $("database").replaceChildren(group("Your data", true), group("Examples", false));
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
  if (!db) return;
  const [schema, examples] = await Promise.all([
    getJSON(`api/databases/${encodeURIComponent(db)}/schema`),
    getJSON(`api/databases/${encodeURIComponent(db)}/examples`),
  ]);
  if ($("database").value !== db) return;   // another one was picked meanwhile
  const own = Boolean(state.databases.find((d) => d.id === db)?.own);
  $("own-tools").hidden = !own;
  $("notes").value = schema.notes || "";
  $("notes-state").textContent = "";
  showSaved(db, []);
  if (own) loadSaved(db);
  $("table-count").textContent = `· ${schema.tables.length} table${schema.tables.length === 1 ? "" : "s"}`;
  $("schema").replaceChildren(...schema.tables.map((t) => el("details", {},
    el("summary", { text: t.name }),
    el("ul", {}, ...t.columns.map((c) =>
      el("li", { class: c.primary_key ? "pk" : "", text: `${c.name}${c.type ? " " + c.type : ""}${c.primary_key ? " · key" : ""}` }))))));

  const list = $("examples");
  list.replaceChildren();
  list.closest("section").hidden = !examples.length;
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

// ---------- your own data ----------
$("add-data").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => { addFiles([...$("file").files]); $("file").value = ""; });
for (const kind of ["dragover", "dragleave", "drop"]) {
  $("add-data").addEventListener(kind, (e) => {
    e.preventDefault();
    $("add-data").classList.toggle("over", kind === "dragover");
    if (kind === "drop") addFiles([...e.dataTransfer.files]);
  });
}

async function addFiles(files) {
  if (!files.length) return;
  const isDatabase = (f) => /\.(sqlite3?|db)$/i.test(f.name);
  const current = state.databases.find((d) => d.id === $("database").value);
  const log = $("import-log");
  log.replaceChildren();
  let target = null;
  for (const f of files) {
    const base = f.name.replace(/\.[^.]+$/, "").normalize("NFKD").toLowerCase()
      .replace(/ø/g, "o").replace(/æ/g, "ae").replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 50) || "my_data";
    // Files added while one of your databases is open become more tables of it, so they can be joined.
    let db = target || base;
    if (!target && !isDatabase(f) && current?.own && confirm(`Add ${f.name} to "${current.id}"?\n\nCancel makes a new database.`)) db = current.id;
    if (isDatabase(f)) db = base;
    if (db !== current?.id && db !== target) {
      for (let i = 2, b = db; state.databases.some((d) => d.id === db); i++) db = `${b}_${i}`;
    }
    const line = el("p", { text: `Reading ${f.name}…` });
    log.append(line);
    try {
      const r = await fetch(`api/databases/${db}/files/${encodeURIComponent(f.name)}`, { method: "PUT", body: f });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
      line.replaceWith(...body.notes.map((n) => el("p", { text: n })));
      if (!isDatabase(f)) target = db;
      state.databases = await getJSON("api/databases");
      fillDatabases();
      $("database").value = db;
    } catch (err) {
      line.className = "failed";
      line.textContent = err.message.includes(f.name) ? err.message : `${f.name}: ${err.message}`;
    }
  }
  await onDatabase();
}

let notesTimer;
$("notes").addEventListener("input", () => {
  const db = $("database").value;
  $("notes-state").textContent = "Saving…";
  clearTimeout(notesTimer);
  notesTimer = setTimeout(() => saveNotes(db), 500);
});

async function saveNotes(db) {
  clearTimeout(notesTimer);
  notesTimer = null;
  const r = await fetch(`api/databases/${db}/notes`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("notes").value }),
  }).catch(() => null);
  $("notes-state").textContent = r?.ok ? "Saved" : "Not saved";
}

// Notes drafted from the data (totals mixed in with rows, codes, one column per period ...), added
// below the user's own; what the data can't tell, such as units, is left for the user to write.
$("suggest-notes").addEventListener("click", async () => {
  const db = $("database").value;
  const button = $("suggest-notes");
  button.disabled = true;
  $("notes-state").textContent = "Looking at the data…";
  try {
    const { text } = await getJSON(`api/databases/${encodeURIComponent(db)}/suggested-notes`);
    if ($("database").value !== db) return;
    const have = new Set($("notes").value.split("\n").map((l) => l.trim()));
    const add = text.split("\n").filter((l) => l.trim() && !have.has(l.trim()));
    if (!add.length) {
      $("notes-state").textContent = "Nothing new to suggest.";
      return;
    }
    $("notes").value = [$("notes").value.trim(), ...add].filter(Boolean).join("\n").slice(0, 2000);
    await saveNotes(db);
    $("notes-state").textContent = `Added ${add.length} note${add.length === 1 ? "" : "s"} from the data. ` +
      "Check them, and add what the data can't tell: units, what codes mean.";
  } catch (err) {
    $("notes-state").textContent = `Couldn't suggest notes: ${err.message}`;
  } finally {
    button.disabled = false;
  }
});

// Queries the user marked as correct; the API gives the most similar ones to the model as examples.
async function loadSaved(db) {
  const saved = await getJSON(`api/databases/${encodeURIComponent(db)}/saved-queries`).catch(() => []);
  if ($("database").value === db) showSaved(db, saved);
}

function showSaved(db, saved) {
  $("saved-count").textContent = saved.length ? `· ${saved.length}` : "";
  $("saved-list").replaceChildren(...saved.map((x) => {
    const forget = el("button", { type: "button", class: "link danger", text: "Remove", "aria-label": `Remove: ${x.question}` });
    forget.addEventListener("click", async () => {
      const r = await fetch(`api/databases/${encodeURIComponent(db)}/saved-queries/${x.id}`, { method: "DELETE" });
      if (r.ok && $("database").value === db) showSaved(db, await r.json());
    });
    return el("li", {}, el("span", { title: x.sql, text: x.question }), forget);
  }));
}

$("delete-db").addEventListener("click", async () => {
  const db = $("database").value;
  if (!confirm(`Delete "${db}" from this app? Your original files are not touched.`)) return;
  await fetch(`api/databases/${db}`, { method: "DELETE" });
  state.databases = await getJSON("api/databases");
  fillDatabases();
  $("import-log").replaceChildren();
  await onDatabase();
});

// ---------- asking ----------
$("ask").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  if (notesTimer) await saveNotes($("database").value);
  const body = { question, db_id: $("database").value, model: $("model").value, evidence: $("evidence").value.trim(),
    attempts: Number($("attempts").value) };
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
    working, el("details", { class: "how", open: "" }, el("summary", { text: "How it got there" }), steps));
  $("runs").prepend(card);
  let n = 0, attempt = 1;

  const addStep = (dotClass, dotText, ...content) =>
    steps.append(el("li", { class: "step" }, el("span", { class: `dot ${dotClass}`, text: dotText }), el("div", {}, ...content)));

  return {
    step(e) {
      if (body.attempts > 1 && (e.attempt !== attempt || !steps.childElementCount)) {
        attempt = e.attempt;
        n = 0;
        working.textContent = `${body.model} is working · attempt ${attempt} of ${body.attempts}`;
        steps.append(el("li", { class: "attempt", text: `Attempt ${attempt}` }));
      }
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
          el("div", { class: "step-title", text: e.is_error ? `${e.name} failed` : e.preloaded ? `${e.name} (looked up before the model starts)` : `${e.name} result` }),
          el("pre", { class: e.is_error ? "err" : "", text: e.content }));
      } else if (e.role === "user") {
        addStep("", "↻", el("div", { class: "step-title", text: "Nudge: " + e.text }));
      } else if (e.role === "error") {
        addStep("err", "!", el("div", { class: "step-title", text: "Error" }), el("pre", { class: "err", text: e.text }));
      }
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

      const trust = agreement(a);
      if (trust) badges.append(el("span", { class: `badge ${trust[1]}`, text: trust[0] }));
      if (a.typed_in) badges.append(el("span", { class: "badge warn", text: "Numbers typed in, not computed by the query" }));
      if (a.totals_sent_back) badges.append(el("span", { class: "badge", text: "Sent back once for counting total rows twice" }));
      const used = a.saved_examples || [];
      if (used.length) {
        badges.append(el("span", { class: "badge neutral", title: used.join("\n"),
          text: used.length === 1 ? "Given 1 saved query as an example" : `Given ${used.length} saved queries as examples` }));
      }

      const box = el("section", { class: "answer" }, badges);
      // After an error or no answer, the last query that worked is a start for the user's own.
      const sql = a.submitted_sql || a.last_ok_sql;
      const result = el("div", { class: "result" });
      if (a.result) showResult(result, a.result);
      box.append(result);
      if (sql) box.append(sqlEditor(body.db_id, sql, Boolean(a.submitted_sql), result, body.question));
      if (a.reference_sql) {
        box.append(el("details", { class: "reference" }, el("summary", { text: "Reference SQL" }), el("pre", { class: "sql", text: a.reference_sql })));
      }
      card.querySelector(".run-head").after(box);   // the answer first, the steps below it
      if (a.stop === "submitted") card.querySelector(".how").open = false;
    },

    fail(msg) {
      working.remove();
      card.querySelector(".run-head").after(el("section", { class: "answer" },
        el("div", { class: "badges" }, el("span", { class: "badge bad", text: "Request failed" })),
        el("pre", { class: "err", text: msg })));
    },
  };
}

// Agreement between attempts: measured on the benchmark (docs/results.md, "When to trust it").
function agreement(a) {
  if (!(a.attempts > 1)) return null;
  if (a.agree === a.attempts) return [`All ${a.attempts} attempts agree`, "good"];
  if (a.agree > a.attempts / 2) return [`${a.agree} of ${a.attempts} attempts agree: check the SQL`, "warn"];
  return ["The attempts disagree: don't rely on this answer", "bad"];
}

function showResult(node, r) {
  if (r.error) return node.replaceChildren(el("pre", { class: "err", text: r.error }));
  node.replaceChildren(el("h3", { text: resultTitle(r) }), resultTable(r), r.rows.length ? downloadButton(r) : "");
}

function sqlEditor(db, sql, submitted, result, question) {
  const text = el("textarea", { class: "sql", rows: String(Math.min(12, Math.max(2, sql.split("\n").length + Math.floor(sql.length / 110)))),
    spellcheck: "false", "aria-label": "SQL" });
  text.value = sql;
  const run = el("button", { type: "button", class: "link", text: submitted ? "Run edited SQL" : "Run this SQL" });
  run.hidden = submitted;
  // On your own data: keep a query that answers the question, as an example for similar ones.
  const save = el("button", { type: "button", class: "link", text: "Save as correct" });
  const saveState = el("span", { class: "muted" });
  save.hidden = !state.databases.find((d) => d.id === db)?.own;
  save.addEventListener("click", async () => {
    save.disabled = true;
    try {
      const r = await fetch(`api/databases/${encodeURIComponent(db)}/saved-queries`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, sql: text.value }) });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
      saveState.textContent = "Saved. The model will see it as an example for similar questions.";
      if ($("database").value === db) showSaved(db, body);
    } catch (err) {
      saveState.textContent = `Not saved: ${err.message}`;
    } finally {
      save.disabled = false;
    }
  });
  text.addEventListener("input", () => { run.hidden = false; saveState.textContent = ""; });
  run.addEventListener("click", async () => {
    run.disabled = true;
    try {
      const r = await fetch(`api/databases/${encodeURIComponent(db)}/query`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sql: text.value }) });
      showResult(result, r.ok ? await r.json() : { error: `HTTP ${r.status}` });
      result.prepend(el("span", { class: "badge neutral", text: submitted ? "From your edited SQL" : "From a query the model did not submit" }));
    } catch (err) {
      showResult(result, { error: String(err.message || err) });
    } finally {
      run.disabled = false;
    }
  });
  return el("div", { class: "result" }, el("h3", { text: submitted ? "SQL" : "Last query that worked (not submitted as the answer)" }), text,
    el("div", { class: "sql-actions" }, run, save, saveState));
}

function downloadButton(r) {
  const b = el("button", { type: "button", class: "link", text: r.truncated ? `Download these ${r.rows.length} rows (CSV)` : "Download CSV" });
  b.addEventListener("click", () => {
    const cell = (v) => {
      let s = v === null ? "" : String(v);
      if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s;   // a spreadsheet must not run it as a formula
      return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const text = [r.columns, ...r.rows].map((row) => row.map(cell).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob(["\ufeff" + text], { type: "text/csv" }));
    el("a", { href: url, download: "result.csv" }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  return b;
}

function resultTitle(r) {
  const n = r.rows.length;
  return r.truncated ? `Result · ${r.row_count.toLocaleString()} rows, first ${n} shown` : `Result · ${n} row${n === 1 ? "" : "s"}`;
}

function resultTable(r) {
  const numeric = (i) => r.rows.some((row) => typeof row[i] === "number");
  const head = el("tr", {}, ...r.columns.map((c, i) => el("th", { class: numeric(i) ? "num" : "", text: c })));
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
