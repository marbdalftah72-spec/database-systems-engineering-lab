/* Mega 5/5 DB+OS dashboard — vanilla JS, no dependencies.
   Arabic RTL by default, English LTR toggle.
   Query console: POST /api/query and GET /api/tables when a backend is
   present; otherwise a local mock engine over demo tables is used. */
"use strict";

/* ============================ i18n ============================ */
const I18N = {
  ar: {
    title: "مختبر هندسة قواعد البيانات والأنظمة",
    subtitle: "Mega 5/5 — مختبر تعليمي لفهم داخليات قواعد البيانات وأنظمة التشغيل — ليس بديلًا إنتاجيًا",
    tabTables: "الجداول", tabQuery: "وحدة الاستعلام", tabBtree: "شجرة B+",
    tabScheduler: "جدولة المعالج", tabPaging: "الترحيل (Paging)",
    tablesTitle: "الجداول", refresh: "تحديث", tableList: "قائمة الجداول",
    tableDetail: "بيانات الجدول",
    queryTitle: "وحدة الاستعلام SQL",
    queryHint: "تتصل بـ /api/query إن وُجدت، وإلا تعمل محليًا على بيانات تجريبية",
    sqlLabel: "جملة SQL", run: "تشغيل ▶",
    btreeTitle: "تصوّر شجرة B+",
    btreeHint: "درجة الشجرة (order) = 4 — أقصى مفاتيح في العقدة 3",
    keyLabel: "المفتاح", insert: "إدخال", insertRandom: "إدخال عشوائي ×5",
    reset: "إعادة تعيين",
    schedulerTitle: "جدولة المعالج — مخطط Gantt",
    algoLabel: "الخوارزمية", quantumLabel: "الكمّ (Quantum)",
    procsLabel: "العمليات (اسم, زمن الوصول, زمن التنفيذ) — سطر لكل عملية",
    pagingTitle: "استبدال الصفحات — FIFO / LRU / OPT",
    refsLabel: "سلسلة المراجع", framesLabel: "الإطارات",
    footer: "مختبر تعليمي — ليس قاعدة بيانات إنتاجية. ملفات ثابتة (HTML/CSS/JS) بدون مكتبات خارجية. شغّلها بـ: python3 cli.py serve",
    apiLive: "● API متصلة", apiMock: "● وضع تجريبي (Mock)",
    rows: "صف", columns: "عمود", noRows: "لا توجد صفوف",
    ranViaApi: "نُفّذ عبر API", ranViaMock: "نُفّذ محليًا (Mock)",
    error: "خطأ", inserted: "تم إدخال المفتاح", duplicate: "المفتاح موجود مسبقًا",
    treeReset: "أُعيد تعيين الشجرة", height: "الارتفاع", keys: "مفتاح",
    process: "العملية", arrival: "الوصول", burst: "التنفيذ",
    completion: "الإنهاء", turnaround: "الدوران", waiting: "الانتظار",
    avgWaiting: "متوسط الانتظار", avgTurnaround: "متوسط الدوران",
    algorithm: "الخوارزمية", faults: "أخطاء الصفحات", hits: "إصابات",
    faultRatio: "نسبة الخطأ", idle: "خامل",
  },
  en: {
    title: "Database + Systems Engineering Lab",
    subtitle: "Mega 5/5 — educational lab for database & OS internals — not a production replacement",
    tabTables: "Tables", tabQuery: "Query Console", tabBtree: "B+ Tree",
    tabScheduler: "CPU Scheduler", tabPaging: "Paging",
    tablesTitle: "Tables", refresh: "Refresh", tableList: "Table list",
    tableDetail: "Table data",
    queryTitle: "SQL Query Console",
    queryHint: "Uses /api/query when present, otherwise runs locally on demo data",
    sqlLabel: "SQL statement", run: "Run ▶",
    btreeTitle: "B+ Tree Visualizer",
    btreeHint: "Order = 4 — max 3 keys per node",
    keyLabel: "Key", insert: "Insert", insertRandom: "Insert random ×5",
    reset: "Reset",
    schedulerTitle: "CPU Scheduler — Gantt Chart",
    algoLabel: "Algorithm", quantumLabel: "Quantum",
    procsLabel: "Processes (name, arrival, burst) — one per line",
    pagingTitle: "Page Replacement — FIFO / LRU / OPT",
    refsLabel: "Reference string", framesLabel: "Frames",
    footer: "Educational lab — not a production database. Fully static files (HTML/CSS/JS), no external libraries. Serve with: python3 cli.py serve",
    apiLive: "● API connected", apiMock: "● Mock mode",
    rows: "rows", columns: "columns", noRows: "No rows",
    ranViaApi: "Executed via API", ranViaMock: "Executed locally (mock)",
    error: "Error", inserted: "Inserted key", duplicate: "Key already exists",
    treeReset: "Tree reset", height: "height", keys: "keys",
    process: "Process", arrival: "Arrival", burst: "Burst",
    completion: "Completion", turnaround: "Turnaround", waiting: "Waiting",
    avgWaiting: "Avg waiting", avgTurnaround: "Avg turnaround",
    algorithm: "Algorithm", faults: "Page faults", hits: "Hits",
    faultRatio: "Fault ratio", idle: "idle",
  },
};
let lang = "ar";
const t = (key) => (I18N[lang] && I18N[lang][key]) || I18N.ar[key] || key;

/* ============================ mock data + engine ============================ */
const MOCK_DB = {
  users: {
    columns: ["id", "name", "city"],
    rows: [[1, "amr", "Cairo"], [2, "sara", "Giza"], [3, "omar", "Alexandria"],
           [4, "laila", "Cairo"], [5, "youssef", "Mansoura"]],
  },
  orders: {
    columns: ["id", "user_id", "item", "total"],
    rows: [[101, 1, "keyboard", 850], [102, 2, "mouse", 420],
           [103, 1, "monitor", 5200], [104, 4, "headset", 1350]],
  },
  products: {
    columns: ["id", "name", "price", "stock"],
    rows: [[1, "keyboard", 850, 34], [2, "mouse", 420, 57],
           [3, "monitor", 5200, 12]],
  },
};

function parseValue(token) {
  const s = String(token).trim();
  if (/^'.*'$/.test(s) || /^".*"$/.test(s)) return s.slice(1, -1);
  if (/^-?\d+$/.test(s)) return parseInt(s, 10);
  if (/^-?\d*\.\d+$/.test(s)) return parseFloat(s);
  if (/^null$/i.test(s)) return null;
  return s;
}
function splitValues(text) {
  const out = []; let buf = ""; let quote = null;
  for (const ch of text) {
    if (quote) { buf += ch; if (ch === quote) quote = null; }
    else if (ch === "'" || ch === '"') { quote = ch; buf += ch; }
    else if (ch === ",") { out.push(buf.trim()); buf = ""; }
    else buf += ch;
  }
  if (buf.trim()) out.push(buf.trim());
  return out;
}

/** Tiny SQL subset over MOCK_DB — mirrors cli.py's FallbackDB. */
function mockExecute(sql) {
  const stmt = String(sql).trim().replace(/;$/, "").trim();
  let m;
  if (/^show tables$/i.test(stmt)) {
    const names = Object.keys(MOCK_DB).sort();
    return { columns: ["table"], rows: names.map((n) => [n]),
             message: names.length + " table(s)" };
  }
  if ((m = stmt.match(/^create table (?:if not exists )?(\w+)\s*\((.+)\)$/i))) {
    const name = m[1].toLowerCase();
    if (MOCK_DB[name]) throw new Error("table already exists: " + name);
    const columns = splitValues(m[2]).map((c) => c.split(/\s+/)[0].toLowerCase());
    MOCK_DB[name] = { columns, rows: [] };
    return { columns: [], rows: [], message: "created table " + name };
  }
  if ((m = stmt.match(/^insert into (\w+)\s*(?:\(([^)]*)\))?\s*values\s*\((.+)\)$/i))) {
    const table = MOCK_DB[m[1].toLowerCase()];
    if (!table) throw new Error("no such table: " + m[1]);
    const values = splitValues(m[3]).map(parseValue);
    let row;
    if (m[2]) {
      row = table.columns.map(() => null);
      m[2].split(",").map((c) => c.trim().toLowerCase()).forEach((col, i) => {
        const idx = table.columns.indexOf(col);
        if (idx < 0) throw new Error("no such column: " + col);
        row[idx] = values[i];
      });
    } else {
      if (values.length !== table.columns.length)
        throw new Error("expected " + table.columns.length + " values");
      row = values;
    }
    table.rows.push(row);
    return { columns: [], rows: [], message: "1 row inserted" };
  }
  if ((m = stmt.match(/^select (.+?) from (\w+)(?:\s+where\s+(.+))?$/i))) {
    const table = MOCK_DB[m[2].toLowerCase()];
    if (!table) throw new Error("no such table: " + m[2]);
    let rows = table.rows.slice();
    if (m[3]) {
      const w = m[3].match(/^(\w+)\s*(=|!=|<>|>=|<=|>|<)\s*(.+)$/);
      if (!w) throw new Error("WHERE supports: col <op> value");
      const idx = table.columns.indexOf(w[1].toLowerCase());
      if (idx < 0) throw new Error("no such column: " + w[1]);
      const val = parseValue(w[3]);
      const ops = { "=": (a) => a === val, "!=": (a) => a !== val,
        "<>": (a) => a !== val, ">": (a) => a > val, "<": (a) => a < val,
        ">=": (a) => a >= val, "<=": (a) => a <= val };
      rows = rows.filter((r) => ops[w[2]](r[idx]));
    }
    if (m[1].trim() === "*") return { columns: table.columns, rows,
                                      message: rows.length + " row(s)" };
    const columns = m[1].split(",").map((c) => c.trim().toLowerCase());
    const idxs = columns.map((c) => {
      const i = table.columns.indexOf(c);
      if (i < 0) throw new Error("no such column: " + c);
      return i;
    });
    return { columns, rows: rows.map((r) => idxs.map((i) => r[i])),
             message: rows.length + " row(s)" };
  }
  if ((m = stmt.match(/^drop table (?:if exists )?(\w+)$/i))) {
    if (!MOCK_DB[m[1].toLowerCase()]) throw new Error("no such table: " + m[1]);
    delete MOCK_DB[m[1].toLowerCase()];
    return { columns: [], rows: [], message: "dropped table " + m[1] };
  }
  throw new Error("unsupported SQL: " + stmt.slice(0, 60));
}

/* ============================ API wiring (optional backend) ============================ */
const API = { base: "", live: false };
async function apiFetch(path, options, timeoutMs) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs || 1500);
  try {
    const res = await fetch(API.base + path,
      Object.assign({ signal: ctrl.signal }, options || {}));
    if (!res.ok) throw new Error("HTTP " + res.status);
    return await res.json();
  } finally { clearTimeout(timer); }
}
async function detectApi() {
  try {
    const data = await apiFetch("/api/tables");
    API.live = true;
    return Array.isArray(data) ? data : (data.tables || []);
  } catch (_) {
    API.live = false;
    return null;
  }
}
async function runQuery(sql) {
  if (API.live) {
    try {
      const data = await apiFetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sql }),
      }, 5000);
      return { result: data, via: "api" };
    } catch (_) { API.live = false; /* fall through to mock */ }
  }
  return { result: mockExecute(sql), via: "mock" };
}

/* ============================ B+tree (order 4) ============================ */
const BTREE_ORDER = 4;
const BTREE_MAX_KEYS = BTREE_ORDER - 1;
function newNode(leaf) { return { leaf, keys: [], children: [], next: null }; }

class BPlusTree {
  constructor() { this.root = newNode(true); this.size = 0; }
  contains(key) {
    let node = this.root;
    while (!node.leaf) node = node.children[this._childIndex(node, key)];
    return node.keys.includes(key);
  }
  _childIndex(node, key) {
    let i = 0;
    while (i < node.keys.length && key >= node.keys[i]) i++;
    return i;
  }
  insert(key) {
    if (this.contains(key)) return false;
    const split = this._insert(this.root, key);
    if (split) {
      const root = newNode(false);
      root.keys = [split.key];
      root.children = [this.root, split.right];
      this.root = root;
    }
    this.size++;
    return true;
  }
  _insert(node, key) {
    if (node.leaf) {
      const at = node.keys.findIndex((k) => key < k);
      node.keys.splice(at < 0 ? node.keys.length : at, 0, key);
      if (node.keys.length <= BTREE_MAX_KEYS) return null;
      const mid = Math.ceil(node.keys.length / 2);
      const right = newNode(true);
      right.keys = node.keys.splice(mid);
      right.next = node.next;
      node.next = right;
      return { key: right.keys[0], right };
    }
    const idx = this._childIndex(node, key);
    const split = this._insert(node.children[idx], key);
    if (!split) return null;
    node.keys.splice(idx, 0, split.key);
    node.children.splice(idx + 1, 0, split.right);
    if (node.keys.length <= BTREE_MAX_KEYS) return null;
    const mid = Math.floor(node.keys.length / 2);
    const right = newNode(false);
    const promoted = node.keys[mid];
    right.keys = node.keys.splice(mid + 1);
    node.keys.splice(mid, 1);
    right.children = node.children.splice(mid + 1);
    return { key: promoted, right };
  }
  levels() {
    const out = [];
    let level = [this.root];
    while (level.length) {
      out.push(level);
      const next = [];
      level.forEach((n) => { if (!n.leaf) next.push(...n.children); });
      level = next;
    }
    return out;
  }
  get height() { return this.levels().length; }
}

/* ============================ CPU scheduling ============================ */
function parseProcesses(text) {
  return text.split("\n").map((line) => line.trim()).filter(Boolean)
    .map((line, i) => {
      const [name, arrival, burst] = line.split(/[,\s]+/).filter(Boolean);
      const proc = { name: name || "P" + (i + 1),
                     arrival: Number(arrival) || 0,
                     burst: Math.max(1, Number(burst) || 1) };
      return proc;
    });
}
function schedule(procs, algo, quantum) {
  const jobs = procs.map((p) => ({ ...p, remaining: p.burst, completion: 0 }));
  const blocks = []; // {name, start, end}
  let time = 0, done = 0;
  const push = (name, start, end) => {
    if (end <= start) return;
    const last = blocks[blocks.length - 1];
    if (last && last.name === name && last.end === start) last.end = end;
    else blocks.push({ name, start, end });
  };
  if (algo === "rr") {
    const q = Math.max(1, quantum || 2);
    const queue = [];
    const pending = jobs.slice().sort((a, b) => a.arrival - b.arrival);
    while (done < jobs.length) {
      while (pending.length && pending[0].arrival <= time) queue.push(pending.shift());
      if (!queue.length) {
        const nextAt = pending[0].arrival;
        push("idle", time, nextAt); time = nextAt; continue;
      }
      const job = queue.shift();
      const run = Math.min(q, job.remaining);
      push(job.name, time, time + run);
      time += run; job.remaining -= run;
      while (pending.length && pending[0].arrival <= time) queue.push(pending.shift());
      if (job.remaining > 0) queue.push(job);
      else { job.completion = time; done++; }
    }
  } else { // fcfs | sjf (non-preemptive)
    const pending = jobs.slice();
    while (done < jobs.length) {
      const ready = pending.filter((j) => j.arrival <= time && !j.completion);
      if (!ready.length) {
        const nextAt = Math.min(...pending.filter((j) => !j.completion)
                                           .map((j) => j.arrival));
        push("idle", time, nextAt); time = nextAt; continue;
      }
      ready.sort(algo === "sjf"
        ? (a, b) => a.burst - b.burst || a.arrival - b.arrival
        : (a, b) => a.arrival - b.arrival);
      const job = ready[0];
      push(job.name, time, time + job.burst);
      time += job.burst; job.completion = time; done++;
    }
  }
  const metrics = jobs.map((j) => ({
    name: j.name, arrival: j.arrival, burst: j.burst,
    completion: j.completion,
    turnaround: j.completion - j.arrival,
    waiting: j.completion - j.arrival - j.burst,
  }));
  const avg = (key) => metrics.reduce((s, m) => s + m[key], 0) / metrics.length;
  return { blocks, metrics, avgWaiting: avg("waiting"),
           avgTurnaround: avg("turnaround"), makespan: time };
}

/* ============================ paging ============================ */
function simulatePaging(refs, frames, algo) {
  const slots = []; const queue = []; const lastUsed = new Map();
  let faults = 0; const cumulative = [];
  refs.forEach((page, i) => {
    if (slots.includes(page)) {
      lastUsed.set(page, i);
    } else {
      faults++;
      if (slots.length < frames) {
        slots.push(page); queue.push(page);
      } else {
        let victim;
        if (algo === "fifo") victim = queue.shift();
        else if (algo === "lru")
          victim = slots.reduce((a, b) =>
            (lastUsed.get(a) ?? -1) <= (lastUsed.get(b) ?? -1) ? a : b);
        else // opt: farthest next use
          victim = slots.reduce((a, b) => {
            const na = refs.indexOf(a, i + 1), nb = refs.indexOf(b, i + 1);
            return (na < 0 ? Infinity : na) >= (nb < 0 ? Infinity : nb) ? a : b;
          });
        slots[slots.indexOf(victim)] = page;
        queue.splice(queue.indexOf(victim), 1); queue.push(page);
        lastUsed.delete(victim);
      }
      lastUsed.set(page, i);
    }
    cumulative.push(faults);
  });
  return { algo, faults, hits: refs.length - faults, cumulative };
}
function pagingAll(refs, frames) {
  return ["fifo", "lru", "opt"].map((a) => simulatePaging(refs, frames, a));
}

/* ============================ DOM rendering ============================ */
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v === null || v === undefined ? "NULL" : v)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function renderTable(tableEl, columns, rows) {
  tableEl.querySelector("thead").innerHTML = columns.length
    ? "<tr>" + columns.map((c) => "<th>" + esc(c) + "</th>").join("") + "</tr>" : "";
  tableEl.querySelector("tbody").innerHTML = rows.length
    ? rows.map((r) => "<tr>" + r.map((c) => "<td>" + esc(c) + "</td>").join("") + "</tr>").join("")
    : '<tr><td class="muted">' + esc(t("noRows")) + "</td></tr>";
}

let currentTable = "users";
async function refreshTables() {
  const apiTables = await detectApi();
  updateApiBadge();
  const names = apiTables && apiTables.length
    ? apiTables.map((x) => (typeof x === "string" ? x : x.name))
    : Object.keys(MOCK_DB).sort();
  if (!names.includes(currentTable)) currentTable = names[0];
  $("table-list").innerHTML = names.map((name) => {
    const count = MOCK_DB[name] ? MOCK_DB[name].rows.length : "?";
    return '<li><button type="button" data-table="' + esc(name) + '"' +
      (name === currentTable ? ' class="is-active"' : "") + ">" + esc(name) +
      ' <span class="count">(' + count + " " + esc(t("rows")) + ")</span></button></li>";
  }).join("");
  document.querySelectorAll("#table-list button").forEach((btn) =>
    btn.addEventListener("click", () => { currentTable = btn.dataset.table; refreshTables(); }));
  if (currentTable) {
    const { result } = await runQuery("SELECT * FROM " + currentTable + ";");
    $("table-detail-title").textContent = currentTable;
    renderTable($("data-table"), result.columns || [], result.rows || []);
    $("table-meta").textContent =
      (result.rows || []).length + " " + t("rows") + " · " +
      (result.columns || []).length + " " + t("columns");
  }
}
function updateApiBadge() {
  const badge = $("api-status");
  badge.textContent = API.live ? t("apiLive") : t("apiMock");
  badge.className = "badge " + (API.live ? "badge-live" : "badge-mock");
}

async function onRunQuery() {
  const sql = $("sql-input").value;
  try {
    const { result, via } = await runQuery(sql);
    updateApiBadge();
    renderTable($("query-result"), result.columns || [], result.rows || []);
    $("query-status").textContent =
      (via === "api" ? t("ranViaApi") : t("ranViaMock")) +
      (result.message ? " — " + result.message : "");
    refreshTables();
  } catch (err) {
    $("query-status").textContent = t("error") + ": " + err.message;
    renderTable($("query-result"), [], []);
  }
}

/* ---------- B+tree SVG ---------- */
const tree = new BPlusTree();
[10, 20, 5, 6, 12, 30, 7, 17].forEach((k) => tree.insert(k));
function renderTree() {
  const levels = tree.levels();
  const nodeW = 92, nodeH = 34, gapX = 18, gapY = 56;
  const widest = Math.max(...levels.map((l) => l.length));
  const width = Math.max(560, widest * (nodeW + gapX) + gapX);
  const height = levels.length * (nodeH + gapY) + 10;
  const pos = new Map();
  levels.forEach((level, depth) => {
    const total = level.length * nodeW + (level.length - 1) * gapX;
    let x = (width - total) / 2;
    level.forEach((node) => {
      pos.set(node, { x, y: 10 + depth * (nodeH + gapY) });
      x += nodeW + gapX;
    });
  });
  let svg = '<svg width="' + width + '" height="' + height +
            '" role="img" aria-label="B+ tree">';
  levels.flat().forEach((node) => {
    const p = pos.get(node);
    if (!node.leaf) node.children.forEach((child) => {
      const c = pos.get(child);
      svg += '<line class="btree-edge" x1="' + (p.x + nodeW / 2) +
             '" y1="' + (p.y + nodeH) + '" x2="' + (c.x + nodeW / 2) +
             '" y2="' + c.y + '"/>';
    });
    if (node.leaf && node.next && pos.has(node.next)) {
      const c = pos.get(node.next);
      svg += '<line class="btree-link" x1="' + (p.x + nodeW) +
             '" y1="' + (p.y + nodeH / 2) + '" x2="' + c.x +
             '" y2="' + (c.y + nodeH / 2) + '"/>';
    }
  });
  levels.flat().forEach((node) => {
    const p = pos.get(node);
    svg += '<g class="btree-node' + (node.leaf ? " leaf" : "") + '">' +
      '<rect x="' + p.x + '" y="' + p.y + '" width="' + nodeW +
      '" height="' + nodeH + '" rx="6"/>' +
      '<text x="' + (p.x + nodeW / 2) + '" y="' + (p.y + nodeH / 2 + 5) +
      '" text-anchor="middle">' + esc(node.keys.join(" | ") || "∅") +
      "</text></g>";
  });
  $("btree-viz").innerHTML = svg + "</svg>";
  $("btree-status").textContent =
    tree.size + " " + t("keys") + " · " + t("height") + " " + tree.height;
}

/* ---------- scheduler Gantt ---------- */
const PALETTE = ["#4f8cff", "#2dd4bf", "#fbbf24", "#f472b6", "#a78bfa",
                 "#34d399", "#fb923c", "#38bdf8"];
function renderScheduler() {
  const procs = parseProcesses($("sched-input").value);
  const algo = $("sched-algo").value;
  const quantum = Number($("sched-quantum").value) || 2;
  const { blocks, metrics, avgWaiting, avgTurnaround, makespan } =
    schedule(procs, algo, quantum);
  const colorOf = {};
  procs.forEach((p, i) => { colorOf[p.name] = PALETTE[i % PALETTE.length]; });
  const pct = (n) => (100 * n / Math.max(1, makespan)).toFixed(3) + "%";
  $("gantt").innerHTML =
    '<div class="gantt-track">' + blocks.map((b) =>
      '<div class="gantt-block' + (b.name === "idle" ? " idle" : "") +
      '" style="width:' + pct(b.end - b.start) +
      (b.name === "idle" ? "" : ";background:" + colorOf[b.name]) +
      '" title="' + esc(b.name) + " " + b.start + "–" + b.end + '">' +
      esc(b.name === "idle" ? t("idle") : b.name) + "</div>").join("") + "</div>" +
    '<div class="gantt-axis">' + blocks.map((b) =>
      '<span style="width:' + pct(b.end - b.start) + '">' + b.start + "</span>"
    ).join("") + "<span>" + makespan + "</span></div>";
  renderTable($("sched-result"),
    [t("process"), t("arrival"), t("burst"), t("completion"),
     t("turnaround"), t("waiting")],
    metrics.map((m) => [m.name, m.arrival, m.burst, m.completion,
                        m.turnaround, m.waiting]));
  $("sched-status").textContent =
    t("avgWaiting") + " = " + avgWaiting.toFixed(2) + " · " +
    t("avgTurnaround") + " = " + avgTurnaround.toFixed(2);
}

/* ---------- paging chart ---------- */
const PAGING_COLORS = { fifo: "#f87171", lru: "#4f8cff", opt: "#2dd4bf" };
function renderPaging() {
  const refs = $("paging-refs").value.split(/[\s,]+/).filter(Boolean).map(Number)
    .filter((n) => Number.isFinite(n));
  const frames = Math.max(1, Number($("paging-frames").value) || 3);
  const results = pagingAll(refs, frames);
  $("paging-legend").innerHTML = results.map((r) =>
    '<span><span class="swatch" style="background:' + PAGING_COLORS[r.algo] +
    '"></span>' + r.algo.toUpperCase() + ": " + r.faults + "</span>").join("");
  renderTable($("paging-result"),
    [t("algorithm"), t("faults"), t("hits"), t("faultRatio")],
    results.map((r) => [r.algo.toUpperCase(), r.faults, r.hits,
                         refs.length ? (r.faults / refs.length).toFixed(3) : "0"]));
  const canvas = $("paging-chart");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, pad = 44;
  ctx.clearRect(0, 0, W, H);
  const maxY = Math.max(1, ...results.map((r) => r.faults));
  ctx.strokeStyle = "#2b3654"; ctx.fillStyle = "#9aa7c4";
  ctx.font = "12px monospace"; ctx.lineWidth = 1;
  for (let y = 0; y <= maxY; y += Math.max(1, Math.ceil(maxY / 5))) {
    const py = H - pad - (H - 2 * pad) * y / maxY;
    ctx.beginPath(); ctx.moveTo(pad, py); ctx.lineTo(W - 12, py); ctx.stroke();
    ctx.fillText(String(y), 14, py + 4);
  }
  ctx.fillText(t("faults"), pad, 18);
  results.forEach((r) => {
    ctx.strokeStyle = PAGING_COLORS[r.algo]; ctx.lineWidth = 2.5;
    ctx.beginPath();
    r.cumulative.forEach((faults, i) => {
      const x = pad + (W - pad - 16) * (refs.length <= 1 ? 0 : i / (refs.length - 1));
      const y = H - pad - (H - 2 * pad) * faults / maxY;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  $("paging-status").textContent =
    refs.length + " refs · " + frames + " " + t("framesLabel");
}

/* ============================ wiring ============================ */
function applyLang(next) {
  lang = next;
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  $("lang-toggle").textContent = lang === "ar" ? "English" : "العربية";
  updateApiBadge(); refreshTables(); renderTree();
  renderScheduler(); renderPaging();
}
function init() {
  document.querySelectorAll(".tab").forEach((tab) =>
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => {
        x.classList.toggle("is-active", x === tab);
        x.setAttribute("aria-selected", x === tab ? "true" : "false");
      });
      document.querySelectorAll(".panel").forEach((panel) => {
        const active = panel.id === "panel-" + tab.dataset.tab;
        panel.classList.toggle("is-active", active);
        panel.hidden = !active;
      });
    }));
  $("lang-toggle").addEventListener("click",
    () => applyLang(lang === "ar" ? "en" : "ar"));
  $("refresh-tables").addEventListener("click", refreshTables);
  $("run-query").addEventListener("click", onRunQuery);
  document.querySelectorAll(".example").forEach((btn) =>
    btn.addEventListener("click", () => {
      $("sql-input").value = btn.dataset.sql; onRunQuery();
    }));
  $("btree-insert").addEventListener("click", () => {
    const key = Number($("btree-key").value);
    if (!Number.isFinite(key)) return;
    const ok = tree.insert(key);
    renderTree();
    $("btree-status").textContent =
      (ok ? t("inserted") + " " + key : t("duplicate") + ": " + key) +
      " · " + $("btree-status").textContent;
  });
  $("btree-random").addEventListener("click", () => {
    for (let i = 0; i < 5; i++) tree.insert(Math.floor(Math.random() * 100));
    renderTree();
  });
  $("btree-reset").addEventListener("click", () => {
    tree.root = newNode(true); tree.size = 0;
    renderTree();
    $("btree-status").textContent = t("treeReset");
  });
  $("sched-run").addEventListener("click", renderScheduler);
  $("sched-algo").addEventListener("change", renderScheduler);
  $("paging-run").addEventListener("click", renderPaging);
  applyLang("ar");
}
if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", init);
}

/* Exported for tests / console tinkering. */
const MegaDB = { I18N, MOCK_DB, mockExecute, BPlusTree, parseProcesses,
                 schedule, simulatePaging, pagingAll, runQuery, API };
if (typeof window !== "undefined") window.MegaDB = MegaDB;
if (typeof module !== "undefined" && module.exports) module.exports = MegaDB;
