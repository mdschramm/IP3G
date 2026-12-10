"use strict";
/* IP3G explorer UI. Talks to the local control app (/local/*, same origin) and to
   the explorer API on the VM through the SSH tunnel (S.api, CORS-enabled). */

// Must match API_VERSION in explorer/server.py; see the comment there.
const API_VERSION = 3;
const S = {
  api: "http://localhost:8765/api",
  vocab: null,
  layoutGenes: {},
  status: null,
  health: null,
  tsne: null,
  timers: [],
  streams: [],
  genForm: null,
};

/* ---------- small helpers ---------- */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const view = () => $("#view");
// Sequential blue (dataviz ramp steps 100 -> 700), shared with explorer/render.py. In dark
// mode it runs the other way so low values recede into the dark surface, as they do
// into the light one.
const RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];
const theme = () => (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

function fmtBytes(b) {
  if (b == null) return "–";
  const u = ["B", "KB", "MB", "GB"];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return `${b.toFixed(b >= 10 || i === 0 ? 0 : 1)} ${u[i]}`;
}
function fmtSecs(s) {
  if (s == null) return "–";
  if (s < 90) return `${Math.round(s)}s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}
function stamp() {
  const d = new Date(), p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

async function request(url, opts = {}) {
  const init = { ...opts };
  if (opts.json !== undefined) {
    init.method = init.method || "POST";
    init.headers = { "content-type": "application/json" };
    init.body = JSON.stringify(opts.json);
  }
  let res;
  try {
    res = await fetch(url, init);
  } catch (e) {
    throw new Error(url.startsWith("/local") ? "control app not reachable"
      : "explorer API not reachable — start the server and the tunnel on the Control page");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch (_) { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.headers.get("content-type")?.includes("json") ? res.json() : res;
}
const local = (path, opts) => request(path, opts);
const api = (path, opts) => request(S.api + path, opts);

function every(ms, fn) {
  fn();
  S.timers.push(setInterval(fn, ms));
}
function stream(url, onLine) {
  const es = new EventSource(url);
  es.onmessage = (ev) => onLine(JSON.parse(ev.data));
  S.streams.push(es);
  return es;
}

function confirmDialog(title, body, okLabel = "Confirm") {
  const dlg = $("#confirm");
  $("#confirm-title").textContent = title;
  $("#confirm-body").textContent = body;
  $("#confirm-ok").textContent = okLabel;
  dlg.showModal();
  return new Promise((resolve) => {
    dlg.addEventListener("close", () => resolve(dlg.returnValue === "ok"), { once: true });
  });
}
function banner(kind, html) { return `<div class="banner ${kind}">${html}</div>`; }
function errorInto(el, e) { el.innerHTML = banner("bad", esc(e.message || e)); }

async function vocab() {
  if (!S.vocab) S.vocab = await api("/vocab");
  return S.vocab;
}
async function facets() {
  if (!S.facets) S.facets = await api("/facets");
  return S.facets;
}
// Cascading counts over the real corpus, in attribute order (tissue, condition,
// subtype, source, sex, age, stage, grade): each attribute's levels are counted over
// the real samples that match the selections BEFORE it, never after. Tissue always
// lists every tissue, subtype narrows to the chosen tissue, and changing an upstream
// choice clears whatever downstream no longer fits, instead of locking the upstream
// list the way symmetric faceting would (pick kirc, and lung vanishes from tissue).
// A row whose first mismatch is attribute m counts for attributes 0..m.
function facetCounts(F, attrs, sel) {
  const cols = attrs.map((a) => F.codes[F.attributes.indexOf(a.name)]);
  const want = attrs.map((a) => (sel[a.name] ? a.levels.indexOf(sel[a.name]) : -1));
  const counts = attrs.map((a) => new Array(a.levels.length).fill(0));
  let total = 0;
  for (let r = 0; r < F.n; r++) {
    let m = 0;
    while (m < cols.length && (want[m] < 0 || cols[m][r] === want[m])) m++;
    if (m === cols.length) total++;
    for (let j = 0; j <= Math.min(m, cols.length - 1); j++) counts[j][cols[j][r]]++;
  }
  return { counts, total };
}
// Clear, earliest first, any selection that has no rows under the selections before
// it, until the selection is consistent. Returns facetCounts for the settled selection
// plus what was cleared. keepZero (extrapolation) leaves every selection standing.
function settleCascade(F, attrs, sel, keepZero = false) {
  const cleared = [];
  for (;;) {
    const fc = facetCounts(F, attrs, sel);
    const bad = keepZero ? null : attrs.find((a, j) => sel[a.name] && !fc.counts[j][a.levels.indexOf(sel[a.name])]);
    if (!bad) return { ...fc, cleared };
    cleared.push(`${bad.name} = ${sel[bad.name]}`);
    sel[bad.name] = "";
  }
}
// counts == null (a server without the facets endpoint): every level, uncounted.
function fillSelect(s, a, counts, value, anyLabel, showZero = false) {
  const opts = a.levels.map((l, i) => [l, counts ? counts[i] : null])
    .filter(([l, c]) => c == null || c > 0 || showZero || l === value);
  s.innerHTML = `<option value="">${anyLabel}</option>` + opts.map(([l, c]) =>
    `<option value="${esc(l)}">${esc(l)}${c == null ? "" : ` · ${c ? c.toLocaleString() : "0, extrapolation"}`}</option>`).join("");
  s.value = value || "";
}
// A dataset's own label facets (levels it holds, incl. <null> and split), keyed by
// size too so a deleted-and-regenerated set of the same name is refetched.
async function datasetFacets(id, n) {
  S.dsFacets = S.dsFacets || {};
  const key = `${id}:${n}`;
  if (!S.dsFacets[key]) S.dsFacets[key] = await api(`/datasets/${encodeURIComponent(id)}/facets`);
  return S.dsFacets[key];
}
const facetAttrs = (F) => F.attributes.map((name, j) => ({ name, levels: F.levels[j] }));
async function layoutGenes(which) {
  if (!S.layoutGenes[which]) S.layoutGenes[which] = await api(`/layout/${which}/genes`);
  return S.layoutGenes[which];
}

/* ---------- status pills ---------- */
function setPill(id, cls, text) {
  const el = $(id);
  el.className = `pill ${cls}`;
  el.lastElementChild.textContent = text;
}
async function pollStatus() {
  try {
    const st = await local("/local/status");
    S.status = st;
    const vm = st.vm.status || "UNKNOWN";
    let up = "";
    if (vm === "RUNNING" && st.vm.lastStartTimestamp) {
      up = ` · ${fmtSecs((Date.now() - Date.parse(st.vm.lastStartTimestamp)) / 1000)}`;
    }
    setPill("#pill-vm", vm === "RUNNING" ? "good" : ["STOPPING", "STAGING", "PROVISIONING"].includes(vm) ? "warn" : "", `VM ${vm.toLowerCase()}${up}`);
    setPill("#pill-tunnel", st.tunnel.running ? "good" : "", st.tunnel.running ? "tunnel open" : "tunnel closed");
    const a = st.api;
    setPill("#pill-api", a.reachable ? (a.error ? "bad" : a.ready ? "good" : "warn") : "",
      a.reachable ? (a.error ? "API error" : a.ready ? "API ready" : "API loading") : "API offline");
    if (a.reachable) S.health = await api("/health").catch(() => S.health);
    staleBanner(a.reachable && S.health ? S.health.api_version ?? 1 : null);
  } catch (e) {
    setPill("#pill-vm", "bad", "control app offline");
  }
}
// The page comes from this checkout; the server runs whatever image the VM last
// pulled. When they disagree, say so on every page instead of letting a feature
// quietly not appear.
function staleBanner(serverVersion) {
  let el = $("#stale-banner");
  if (serverVersion == null || serverVersion === API_VERSION) { if (el) el.remove(); return; }
  if (!el) {
    el = document.createElement("div");
    el.id = "stale-banner";
    $("main").before(el);
  }
  const older = serverVersion < API_VERSION;
  el.innerHTML = banner("warn", older
    ? `The explorer server on the VM runs older code than this page (server API v${serverVersion}, page v${API_VERSION}), so newer features are missing: the Generate and Datasets dropdowns do not cascade or show counts. Redeploy: run <code>/deploy</code> (or <code>push_gcloud_image_fast</code>), then <b>Prepare VM</b> and restart the server on the Control page.`
    : `This page is older than the explorer server (page API v${API_VERSION}, server v${serverVersion}). Pull the latest code and restart the control app.`);
}

/* ---------- router ---------- */
const routes = [
  [/^#\/control$/, renderControl],
  [/^#\/datasets$/, renderDatasets],
  [/^#\/datasets\/([^/]+)$/, renderDataset],
  [/^#\/generate$/, renderGenerate],
  [/^#\/tsne$/, renderTsne],
  [/^#\/tsne\/compare$/, renderCompare],
  [/^#\/sample\/([^/]+)\/(\d+)(?:\/(genes))?$/, renderSample],
];
function route() {
  S.timers.forEach(clearInterval);
  S.timers = [];
  S.streams.forEach((es) => es.close());
  S.streams = [];
  const hash = location.hash || "#/control";
  $$("nav a").forEach((a) => a.classList.toggle("active", hash.startsWith(`#/${a.dataset.nav}`)));
  for (const [re, fn] of routes) {
    const m = hash.match(re);
    if (m) {
      Promise.resolve(fn(...m.slice(1).map((x) => x && decodeURIComponent(x))))
        .catch((e) => errorInto(view(), e));
      return;
    }
  }
  location.hash = "#/control";
}

/* =====================================================================
   Control
   ===================================================================== */
function renderControl() {
  view().innerHTML = `
  <div class="grid2">
    <div class="card">
      <h2>VM</h2>
      <div id="vm-info" class="small muted">…</div>
      <div class="row">
        <button id="vm-start">Start VM</button>
        <button id="vm-stop" class="danger">Stop VM</button>
        <button id="vm-prepare" title="set_up_docker_image: docker login, pull the image, mount the GCS bucket">Prepare VM</button>
      </div>
      <p class="small muted">After a fresh boot, run <b>Prepare VM</b> once before starting the server.
      Starting and stopping the VM changes billing; each click asks for confirmation.</p>
    </div>
    <div class="card">
      <h2>Explorer server</h2>
      <div class="row">
        <label>Preload replica <input id="srv-replica" value="synthetic_A8_w1" size="22"></label>
      </div>
      <div class="row">
        <button id="srv-start">Start server</button>
        <button id="srv-stop" class="danger">Stop server</button>
        <button id="tun-start">Open tunnel</button>
        <button id="tun-stop">Close tunnel</button>
      </div>
      <div id="health" class="small"></div>
    </div>
    <div class="card" id="replica-card"></div>
    <div class="card">
      <h2>Containers on the VM <button id="ct-refresh" class="small" style="margin-left:8px">Refresh</button></h2>
      <div id="containers" class="small muted">Refresh to list (takes a few seconds over SSH).</div>
    </div>
  </div>
  <div class="card">
    <h2>Logs</h2>
    <div class="row">
      <select id="log-src">
        <option value="actions">This app's gcloud commands</option>
        <option value="explorer">Container: ip3g-explorer</option>
        <option value="replica">Container: ip3g-replica</option>
        <option value="training">Container: ip3g (training)</option>
      </select>
      <button id="log-connect">Connect</button>
      <button id="log-disconnect">Disconnect</button>
      <button id="log-clear">Clear</button>
      <label class="inline"><input type="checkbox" id="log-follow" checked> follow</label>
    </div>
    <pre class="log" id="log"></pre>
  </div>`;

  const act = (label, fn) => async () => {
    try { await fn(); } catch (e) { alert(`${label}: ${e.message}`); }
    pollStatus();
  };
  $("#vm-start").onclick = act("Start VM", async () => {
    if (await confirmDialog("Start the VM?", "The n1-highmem-4 + T4 instance bills while running.", "Start VM")) {
      await local("/local/vm/start", { json: {} });
      connectLog("actions");
    }
  });
  $("#vm-stop").onclick = act("Stop VM", async () => {
    if (!(await confirmDialog("Stop the VM?", "The explorer server and anything else running on it will stop. Generated sets on the VM disk are kept.", "Stop VM"))) return;
    try {
      await local("/local/vm/stop", { json: {} });
    } catch (e) {
      if (!e.message.startsWith("still running")) throw e;
      if (await confirmDialog("A job is still running", `${e.message}. Stop the VM anyway? A replica job resumes from progress.json when relaunched.`, "Stop anyway")) {
        await local("/local/vm/stop", { json: { force: true } });
      }
    }
    connectLog("actions");
  });
  $("#vm-prepare").onclick = act("Prepare VM", async () => {
    await local("/local/vm/prepare", { json: {} });
    connectLog("actions");
  });
  $("#srv-start").onclick = act("Start server", async () => {
    await local("/local/server/start", { json: { replica: $("#srv-replica").value.trim() } });
    connectLog("actions");
  });
  $("#srv-stop").onclick = act("Stop server", async () => {
    if (await confirmDialog("Stop the explorer server?", "Running generation jobs are lost; finished sets stay on disk.", "Stop server")) {
      await local("/local/server/stop", { json: {} });
      connectLog("actions");
    }
  });
  $("#tun-start").onclick = act("Open tunnel", () => local("/local/tunnel/start", { method: "POST" }));
  $("#tun-stop").onclick = act("Close tunnel", () => local("/local/tunnel/stop", { method: "POST" }));
  $("#ct-refresh").onclick = refreshContainers;
  $("#log-connect").onclick = () => connectLog($("#log-src").value);
  $("#log-disconnect").onclick = () => { S.streams.forEach((es) => es.close()); S.streams = []; };
  $("#log-clear").onclick = () => { $("#log").textContent = ""; };

  replicaCard($("#replica-card"));
  every(4000, async () => {
    await pollStatus();
    const st = S.status;
    if (st) {
      const vm = st.vm;
      $("#vm-info").innerHTML = `${esc(vm.status)}${vm.machineType ? ` · ${esc(vm.machineType)}` : ""}` +
        (vm.lastStartTimestamp && vm.status === "RUNNING" ? ` · up ${fmtSecs((Date.now() - Date.parse(vm.lastStartTimestamp)) / 1000)}` : "") +
        (st.action ? ` · <b>${esc(st.action)}…</b>` : "") + (vm.error ? `<br>${esc(vm.error)}` : "");
    }
    renderHealth($("#health"));
  });
  connectLog("actions");
}

function renderHealth(el) {
  const st = S.status;
  if (!st?.api?.reachable) {
    el.innerHTML = `<p class="muted">API not reachable on the tunnel port. Start the server, then open the tunnel.</p>`;
    return;
  }
  const h = S.health;
  if (!h) return;
  const rows = h.stages.map((s) => `<tr><td>${esc(s.name)}</td><td>${esc(s.status)}</td>
    <td>${s.status === "running" && s.progress != null ? `<div class="progress"><div style="width:${s.progress * 100}%"></div></div>` : esc(s.detail)}</td>
    <td class="num">${s.seconds != null ? s.seconds + "s" : ""}</td></tr>`).join("");
  el.innerHTML = `<table class="wrap"><tbody>${rows}</tbody></table>
    ${h.error ? banner("bad", esc(h.error)) : ""}
    ${h.warnings.map((w) => banner("warn", esc(w))).join("")}
    <p class="muted">checkpoint: <code>${esc(h.checkpoint)}</code>
    ${h.rate ? `<br>last measured: ${h.rate.seconds_per_sample}s per sample (batch ${h.rate.batch_size}, ${h.rate.steps} steps)` : ""}</p>`;
}

async function refreshContainers() {
  const el = $("#containers");
  el.textContent = "listing…";
  try {
    const rows = await local("/local/containers");
    el.innerHTML = rows.length ? `<table><thead><tr><th>name</th><th>status</th><th>created</th></tr></thead><tbody>${
      rows.map((r) => `<tr><td>${esc(r.name)}</td><td>${esc(r.status)}</td><td>${esc(r.age)}</td></tr>`).join("")}</tbody></table>`
      : "No containers (or the VM is not running).";
  } catch (e) { errorInto(el, e); }
}

function connectLog(src) {
  S.streams.forEach((es) => es.close());
  S.streams = [];
  $("#log-src").value = src;
  const pre = $("#log");
  pre.textContent = "";
  const url = src === "actions" ? "/local/actions/stream" : `/local/logs/stream?container=${src}`;
  stream(url, (d) => {
    pre.textContent += (d.t ? `${d.t}  ` : "") + d.line + "\n";
    if (pre.textContent.length > 400000) pre.textContent = pre.textContent.slice(-300000);
    if ($("#log-follow").checked) pre.scrollTop = pre.scrollHeight;
  });
}

function replicaCard(el) {
  el.innerHTML = `
    <h2>Full replica job</h2>
    <p class="small muted">Runs <code>generate_synthetic_replica</code> in its own container (<code>ip3g-replica</code>) over the
    6,860-sample vinas train split. It resumes from <code>progress.json</code> if relaunched with the same settings.
    It lands in <code>explorer/replica_&lt;name&gt;</code> and appears under Datasets when complete.</p>
    <div class="row">
      <label>name replica_<input id="rep-name" value="w1_${stamp()}" size="18"></label>
      <label>w <input id="rep-w" type="number" step="0.5" value="1"></label>
      <label title="optional bounded probe: evenly spaced train rows">max samples <input id="rep-max" type="number" placeholder="all"></label>
    </div>
    <div class="row">
      <button id="rep-start" class="primary">Launch replica job</button>
      <button id="rep-stop" class="danger">Stop replica job</button>
      <a href="#/control" id="rep-logs">view its logs</a>
    </div>
    <div id="rep-progress" class="small"></div>`;
  $("#rep-start", el).onclick = async () => {
    const body = { name: $("#rep-name", el).value.trim(), guidance: parseFloat($("#rep-w", el).value),
      max_samples: $("#rep-max", el).value ? parseInt($("#rep-max", el).value, 10) : null };
    const est = S.health?.rate ? ` At the last measured rate that is about ${fmtSecs((body.max_samples || 6860) * S.health.rate.seconds_per_sample)} of GPU time.` : "";
    if (!(await confirmDialog("Launch a replica job?", `replica_${body.name}, w=${body.guidance}, ${body.max_samples || 6860} samples.${est}`, "Launch"))) return;
    try {
      await local("/local/replica/start", { json: body });
      if ($("#log")) connectLog("actions");
    } catch (e) { alert(e.message); }
  };
  $("#rep-stop", el).onclick = async () => {
    if (await confirmDialog("Stop the replica job?", "It can be resumed later by launching with the same name and settings.", "Stop")) {
      try { await local("/local/replica/stop", { json: {} }); } catch (e) { alert(e.message); }
    }
  };
  $("#rep-logs", el).onclick = (ev) => {
    if ($("#log")) { ev.preventDefault(); connectLog("replica"); }
  };
  every(10000, async () => {
    const box = $("#rep-progress", el);
    if (!box) return;
    try {
      const rows = (await api("/datasets")).filter((d) => d.kind === "replica" && d.id.startsWith("replica_"));
      box.innerHTML = rows.length ? rows.map((d) => {
        const st = d.status || { state: "complete" };
        const frac = st.n ? st.done / st.n : st.state === "complete" ? 1 : 0;
        return `<div class="row"><span style="min-width:200px">${esc(d.id)}</span>
          <div class="progress"><div style="width:${frac * 100}%"></div></div>
          <span class="muted">${esc(st.state)}${st.n ? ` ${st.done}/${st.n}` : ""}</span></div>`;
      }).join("") : `<span class="muted">No explorer replica jobs yet.</span>`;
    } catch (_) { box.innerHTML = `<span class="muted">(API offline)</span>`; }
  });
}

/* =====================================================================
   Datasets
   ===================================================================== */
function metaCells(d) {
  const m = d.meta || {};
  return `<td class="num">${m.guidance_scale ?? "–"}</td><td class="num">${m.num_steps ?? "–"}</td><td class="num">${m.seed ?? "–"}</td>`;
}
async function renderDatasets() {
  view().innerHTML = `<div class="card"><h2>Datasets</h2><div id="ds-list">loading…</div></div>`;
  const rows = await api("/datasets");
  $("#ds-list").innerHTML = `<table><thead><tr><th>id</th><th>kind</th><th class="num">samples</th><th>state</th>
    <th class="num">w</th><th class="num">steps</th><th class="num">seed</th><th>path</th></tr></thead><tbody>${
    rows.map((d) => {
      const st = d.status || { state: "complete" };
      const ok = st.state === "complete";
      return `<tr class="${ok ? "click" : ""}" data-id="${esc(d.id)}"><td>${ok ? `<a href="#/datasets/${encodeURIComponent(d.id)}">${esc(d.id)}</a>` : esc(d.id)}</td>
        <td>${esc(d.kind)}</td><td class="num">${d.n?.toLocaleString() ?? "–"}</td>
        <td>${esc(st.state)}${st.state === "running" && st.n ? ` ${st.done}/${st.n}` : ""}${d.loaded ? "" : ok ? ' <span class="muted">(loads on open)</span>' : ""}</td>
        ${metaCells(d)}<td class="muted small"><code>${esc(d.path)}</code></td></tr>`;
    }).join("")}</tbody></table>`;
}

async function renderDataset(id) {
  const all = await api("/datasets");
  const d = all.find((x) => x.id === id);
  if (!d) throw new Error(`no dataset ${id}`);
  const F = await datasetFacets(id, d.n).catch(() => null);  // null: old server
  const voc = F ? null : await vocab();
  const fattrs = F ? facetAttrs(F) : [
    ...voc.attributes.map((a) => ({ name: a.name, levels: d.kind === "real" ? a.levels : [...a.levels, voc.null] })),
    ...(d.kind === "real" ? [{ name: "split", levels: ["train", "test"] }] : [])];
  view().innerHTML = `
  <div class="card">
    <h2>${esc(id)} <span class="muted small">${esc(d.kind)} · ${d.n?.toLocaleString() ?? "?"} samples</span></h2>
    <div class="chips">${Object.entries(d.meta || {}).filter(([k, v]) => ["guidance_scale", "num_steps", "seed", "split", "checkpoint", "layout"].includes(k) && v != null)
      .map(([k, v]) => `<span class="chip">${esc(k)} <b>${esc(v)}</b></span>`).join("")}</div>
    <div class="row" id="dl-row"><span class="muted small">downloads…</span></div>
  </div>
  <div class="card">
    <div class="row" id="filters">${fattrs.map((a) => `<label>${esc(a.name)} <select data-col="${esc(a.name)}"></select></label>`).join("")}
      <label class="inline"><input type="checkbox" id="show-thumbs"> images</label>
    </div>
    <p class="small muted" id="filter-note"></p>
    <div class="row"><button id="pg-prev">‹ prev</button><span id="pg-info" class="small muted"></span><button id="pg-next">next ›</button></div>
    <div id="thumbs" class="thumbs"></div>
    <div id="rows" class="scroll"></div>
  </div>`;

  api(`/datasets/${encodeURIComponent(id)}/downloads`).then((sz) => {
    const base = `${S.api}/datasets/${encodeURIComponent(id)}/download?what=`;
    const items = [["labels", "labels.csv"], ["images", "encoded images (.npy)"], ["genes_npy", "decoded genes (.npy)"], ["genes_csv", "decoded genes (.csv, est.)"]];
    $("#dl-row").innerHTML = items.filter(([k]) => sz[k] != null)
      .map(([k, label]) => `<a class="chip" href="${base}${k}" data-size="${sz[k]}">${label} · ${fmtBytes(sz[k])}</a>`).join("") +
      (d.kind === "generated" ? `<button id="ds-delete" class="danger small">Delete set</button>` : "");
    $$("#dl-row a").forEach((a) => a.onclick = (ev) => {
      if (+a.dataset.size > 2e9 && !confirm(`This download is ${fmtBytes(+a.dataset.size)} over the SSH tunnel. Continue?`)) ev.preventDefault();
    });
    const del = $("#ds-delete");
    if (del) del.onclick = async () => {
      if (await confirmDialog(`Delete ${id}?`, "Removes the directory from the VM disk. This cannot be undone.", "Delete")) {
        await api(`/datasets/${encodeURIComponent(id)}`, { method: "DELETE" }).catch((e) => alert(e.message));
        location.hash = "#/datasets";
      }
    };
  }).catch((e) => errorInto($("#dl-row"), e));

  let offset = 0;
  const limit = 100;
  const load = async () => {
    const filter = $$("#filters select").filter((s) => s.value).map((s) => `${s.dataset.col}=${s.value}`).join(",");
    const r = await api(`/datasets/${encodeURIComponent(id)}/rows?filter=${encodeURIComponent(filter)}&offset=${offset}&limit=${limit}`);
    $("#pg-info").textContent = r.total ? `${offset + 1}–${Math.min(offset + limit, r.total)} of ${r.total.toLocaleString()}` : "no rows match";
    $("#pg-prev").disabled = offset === 0;
    $("#pg-next").disabled = offset + limit >= r.total;
    $("#rows").innerHTML = `<table><thead><tr><th class="num">#</th>${r.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${
      r.rows.map((row, k) => `<tr class="click" data-i="${r.index[k]}"><td class="num">${r.index[k]}</td>${row.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    $$("#rows tr.click").forEach((tr) => tr.onclick = () => { location.hash = `#/sample/${encodeURIComponent(id)}/${tr.dataset.i}`; });
    $("#thumbs").innerHTML = $("#show-thumbs").checked ? r.index.slice(0, 48).map((i, k) => `
      <div class="thumb" data-i="${i}"><img loading="lazy" src="${S.api}/datasets/${encodeURIComponent(id)}/samples/${i}/image.png?channel=max&theme=${theme()}">
      <div>#${i} ${esc(r.rows[k][r.columns.indexOf("tissue")])} · ${esc(r.rows[k][r.columns.indexOf("condition")])}</div></div>`).join("") : "";
    $$("#thumbs .thumb").forEach((t) => t.onclick = () => { location.hash = `#/sample/${encodeURIComponent(id)}/${t.dataset.i}`; });
  };
  // Same cascade as the Generate form, over this dataset's own labels: each filter
  // lists only levels present among rows matching the filters before it.
  const refilter = () => {
    const sel = Object.fromEntries($$("#filters select").map((s) => [s.dataset.col, s.value]));
    if (!F) { $$("#filters select").forEach((s, j) => fillSelect(s, fattrs[j], null, sel[fattrs[j].name], "any")); return; }
    const fc = settleCascade(F, fattrs, sel);
    $$("#filters select").forEach((s, j) => fillSelect(s, fattrs[j], fc.counts[j], sel[fattrs[j].name], "any"));
    $("#filter-note").textContent = fc.cleared.length
      ? `Cleared ${fc.cleared.join(", ")}: no rows with the earlier filters.` : "";
  };
  refilter();
  $$("#filters select").forEach((s) => s.onchange = () => { refilter(); offset = 0; load().catch((e) => errorInto($("#rows"), e)); });
  $("#show-thumbs").onchange = () => load();
  $("#show-thumbs").checked = d.kind === "generated";
  $("#pg-prev").onclick = () => { offset = Math.max(0, offset - limit); load(); };
  $("#pg-next").onclick = () => { offset += limit; load(); };
  await load();
}

/* =====================================================================
   Generate
   ===================================================================== */
async function renderGenerate() {
  const [voc, F] = await Promise.all([vocab(), facets().catch(() => null)]);  // null: old server
  const attrs = voc.attributes;
  view().innerHTML = `
  <div class="grid2">
    <div class="card">
      <h2>Generate a synthetic set</h2>
      <div class="row">
        <label class="inline"><input type="radio" name="mode" value="grid" checked> covariate grid</label>
        <label class="inline"><input type="radio" name="mode" value="match_real"> match real samples</label>
      </div>
      <p class="small muted" id="mode-help"></p>
      <div class="attr-grid" id="attr-grid"></div>
      <p class="small" id="facet-status"></p>
      <div class="row" id="grid-n"><label>samples per combination <input id="g-nper" type="number" min="1" value="8"></label>
        <label class="inline"><input type="checkbox" id="g-sent"> sweep unknown / not_applicable too</label>
        <label class="inline" title="offer and generate combinations no real sample has, e.g. kidney + luad: the model accepts them, but the result is a blend of directions it never saw together"><input type="checkbox" id="g-extrap"> allow combinations with no real samples (extrapolation)</label></div>
      <div class="row" id="match-n" hidden><label>samples <input id="g-n" type="number" min="1" value="64"></label>
        <label>rows <select id="g-sampling"><option value="even">evenly spaced</option><option value="random">random (seeded)</option></select></label></div>
      <h3>Sampler</h3>
      <div class="row">
        <label>name <input id="g-name" value="gen_${stamp()}" size="24"></label>
      </div>
      <div class="row">
        <label title="classifier-free guidance; the canonical replica used w=1">w <input id="g-w" type="number" step="0.5" value="1"></label>
        <label>steps <input id="g-steps" type="number" value="40"></label>
        <label>seed <input id="g-seed" type="number" value="0"></label>
        <label>batch <input id="g-batch" type="number" value="32"></label>
      </div>
      <div class="row">
        <button id="g-preview">Preview</button>
        <button id="g-go" class="primary">Generate</button>
      </div>
      <div id="g-out" class="small"></div>
    </div>
    <div>
      <div class="card"><h2>Jobs</h2><div id="jobs" class="small"></div></div>
      <div class="card" id="replica-card"></div>
    </div>
  </div>`;

  const grid = $("#attr-grid");
  const renderAttrs = () => {
    const mode = $("input[name=mode]:checked").value;
    $("#grid-n").hidden = mode !== "grid";
    $("#match-n").hidden = mode !== "match_real";
    $("#mode-help").textContent = mode === "grid"
      ? "Set an attribute to condition on it, tick sweep to cross all its levels, leave it at <null> to say nothing about it (its null token — not the same as 'unknown')."
      : "Copies all eight attributes from real samples that match the filter, so the set has the real cell's covariate mix (the replica's contract, on a subset).";
    grid.innerHTML = attrs.map((a) => `
      <label>${esc(a.name)}</label>
      <select data-attr="${esc(a.name)}"></select>
      ${mode === "grid" ? `<label class="inline small"><input type="checkbox" data-sweep="${esc(a.name)}"> sweep</label>` : "<span></span>"}`).join("");
    $$("[data-sweep]", grid).forEach((cb) => cb.onchange = () => {
      const sel = $(`select[data-attr="${cb.dataset.sweep}"]`, grid);
      sel.disabled = cb.checked;
      updateFacets();
    });
    $$("select[data-attr]", grid).forEach((s) => s.onchange = updateFacets);
    const saved = S.genForm?.[mode];
    const start = saved ? saved.sel : mode === "grid" ? { tissue: "kidney", condition: "tumor" } : {};
    updateFacets(start);
    if (saved) $$("[data-sweep]", grid).forEach((c) => { c.checked = !!saved.sweep[c.dataset.sweep]; c.onchange(); });
  };

  // Rebuild every attribute's options from the cascading counts (facetCounts). Levels
  // with no real samples under the earlier selections are hidden (or, in grid mode with
  // extrapolation allowed, shown and marked); a selection that stops occurring is
  // cleared and said so.
  const updateFacets = (initial) => {
    const mode = $("input[name=mode]:checked").value;
    const extrap = mode === "grid" && $("#g-extrap").checked;
    const sels = $$("select[data-attr]", grid);
    const sel = {};
    sels.forEach((s) => {
      const swept = $(`[data-sweep="${s.dataset.attr}"]`, grid)?.checked;
      const v = initial && !initial.target ? initial[s.dataset.attr] || "" : s.value;
      sel[s.dataset.attr] = swept ? "" : v;
    });
    if (!F) {
      sels.forEach((s) => fillSelect(s, attrs.find((a) => a.name === s.dataset.attr), null,
        sel[s.dataset.attr], mode === "grid" ? "&lt;null&gt;" : "any"));
      $("#facet-status").innerHTML = `<span class="muted">No counts or cascading: the server predates this page (see the banner above).</span>`;
      return;
    }
    const fc = settleCascade(F, attrs, sel, extrap);
    sels.forEach((s) => {
      const j = attrs.findIndex((a) => a.name === s.dataset.attr);
      const swept = $(`[data-sweep="${attrs[j].name}"]`, grid)?.checked;
      fillSelect(s, attrs[j], fc.counts[j], swept ? s.value : sel[attrs[j].name],
                 mode === "grid" ? "&lt;null&gt;" : "any", extrap);
    });
    let note = "";
    if (mode === "grid") {
      note = `<b>${fc.total.toLocaleString()}</b> real samples share the fixed attributes.`;
    } else {
      const n = parseInt($("#g-n").value, 10) || 0;
      note = `<b>${fc.total.toLocaleString()}</b> real samples match, to draw rows from.`;
      if (n > fc.total && fc.total > 0) {
        note += ` <span class="warn-text">Asking for ${n.toLocaleString()}: rows repeat, each used about ${(n / fc.total).toFixed(1)}×.</span>`;
      }
    }
    if (fc.cleared.length) note += ` Cleared ${fc.cleared.map(esc).join(", ")}: no real samples with the earlier choices.`;
    $("#facet-status").innerHTML = `<span class="muted">${note}</span>`;
  };
  $("#g-extrap").onchange = () => updateFacets();
  $("#g-n").oninput = () => updateFacets();
  $$("input[name=mode]").forEach((r) => r.onchange = renderAttrs);
  renderAttrs();

  const body = () => {
    const mode = $("input[name=mode]:checked").value;
    const sel = Object.fromEntries($$("select[data-attr]", grid).map((s) => [s.dataset.attr, s.value]));
    const sweep = Object.fromEntries($$("[data-sweep]", grid).map((c) => [c.dataset.sweep, c.checked]));
    S.genForm = { ...(S.genForm || {}), [mode]: { sel, sweep } };
    const common = { name: $("#g-name").value.trim(), mode, guidance: parseFloat($("#g-w").value),
      steps: parseInt($("#g-steps").value, 10), seed: parseInt($("#g-seed").value, 10),
      batch_size: parseInt($("#g-batch").value, 10) };
    if (mode === "grid") {
      const sw = Object.keys(sweep).filter((k) => sweep[k]);
      return { ...common, sweep: sw, n_per_combo: parseInt($("#g-nper").value, 10), include_sentinels: $("#g-sent").checked,
        allow_extrapolation: $("#g-extrap").checked,
        fixed: Object.fromEntries(Object.entries(sel).filter(([k, v]) => v && !sw.includes(k))) };
    }
    return { ...common, n: parseInt($("#g-n").value, 10), sampling: $("#g-sampling").value,
      filter: Object.fromEntries(Object.entries(sel).filter(([, v]) => v)) };
  };
  $("#g-preview").onclick = async () => {
    const out = $("#g-out");
    try {
      const p = await api("/generate/preview", { json: body() });
      out.innerHTML = `<p><b>${p.n.toLocaleString()}</b> samples${p.eta_seconds != null ? ` · about ${fmtSecs(p.eta_seconds)} at the last measured rate` : ""}${
        p.dropped_combos ? ` · ${p.dropped_combos} swept combination${p.dropped_combos > 1 ? "s" : ""} with no real samples left out` : ""}</p>
        <div class="scroll" style="max-height:260px"><table><thead><tr>${p.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
        <tbody>${p.combos.map((r) => `<tr>${r.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    } catch (e) { errorInto(out, e); }
  };
  $("#g-go").onclick = async () => {
    try {
      await api("/generate", { json: body() });
      $("#g-name").value = `gen_${stamp()}`;
      refreshJobs();
    } catch (e) { errorInto($("#g-out"), e); }
  };
  replicaCard($("#replica-card"));
  every(1500, refreshJobs);
}

async function refreshJobs() {
  const el = $("#jobs");
  if (!el) return;
  let jobs;
  try { jobs = (await api("/jobs")).filter((j) => j.kind === "generate"); } catch (e) { errorInto(el, e); return; }
  if (!jobs.length) { el.innerHTML = `<span class="muted">No generation jobs since the server started.</span>`; return; }
  el.innerHTML = jobs.slice(0, 12).map((j) => {
    const live = j.status === "running" || j.status === "queued";
    let eta = "";
    if (j.status === "running" && j.progress > 0 && j.started) {
      eta = ` · ~${fmtSecs((Date.now() / 1000 - j.started) * (1 - j.progress) / j.progress)} left`;
    }
    return `<div style="margin-bottom:10px">
      <div class="row"><b>${j.status === "done" ? `<a href="#/datasets/${encodeURIComponent(j.params.name)}">${esc(j.params.name)}</a>` : esc(j.params.name)}</b>
        <span class="muted">${esc(j.params.mode)} · ${j.params.n_total} samples · w=${j.params.guidance ?? 1}</span>
        ${live ? `<button class="small danger" data-cancel="${j.id}">cancel</button>` : ""}</div>
      <div class="row"><div class="progress"><div style="width:${(j.progress || 0) * 100}%"></div></div>
        <span class="muted">${esc(j.status)} ${esc(j.message)}${eta}</span></div>
      ${j.error ? banner("bad", esc(j.error)) : ""}</div>`;
  }).join("");
  $$("[data-cancel]", el).forEach((b) => b.onclick = () => api(`/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }).then(refreshJobs));
}

/* =====================================================================
   t-SNE
   ===================================================================== */
async function renderTsne() {
  const [voc, all] = await Promise.all([vocab(), api("/datasets")]);
  const tissues = voc.attributes.find((a) => a.name === "tissue").levels;
  const synth = all.filter((d) => d.kind !== "real" && (d.status?.state ?? "complete") === "complete");
  const sources = [["real", "real · all"], ["real:train", "real · train split"], ["real:test", "real · test split"],
    ...synth.map((d) => [d.id, `${d.id} (${d.n?.toLocaleString() ?? "?"})`])];
  const prev = S.tsne?.request;
  const defaults = prev || { sources: ["real", ...(synth[0] ? [synth[0].id] : [])], tissues: ["kidney", "lung", "breast"],
    condition: "both", max_per_source: 1500, perplexity: 30, exclude_chry: false, seed: 0 };
  view().innerHTML = `${tsneTabs("overview")}
  <div class="card">
    <h2>Real vs synthetic t-SNE</h2>
    <h3>Tissues</h3>
    <p class="small muted" id="t-count-key"></p>
    <div class="check-list">${tissues.map((t) => `<label class="inline" data-tissue-label="${esc(t)}"><input type="checkbox" data-tissue="${esc(t)}" ${defaults.tissues.includes(t) ? "checked" : ""}> ${esc(t)} <span class="small muted" data-tissue-count="${esc(t)}"></span></label>`).join("")}</div>
    <h3>Sources <span class="muted small">(up to 3 — one colour each)</span></h3>
    <div class="check-list">${sources.map(([v, l]) => `<label class="inline"><input type="checkbox" data-source="${esc(v)}" ${defaults.sources.includes(v) ? "checked" : ""}> ${esc(l)}</label>`).join("")}</div>
    <div class="row" style="margin-top:10px">
      <label>condition <select id="t-cond"><option value="both">tumor + normal</option><option value="tumor">tumor</option><option value="normal">normal</option></select></label>
      <label>max per source <input id="t-max" type="number" value="${defaults.max_per_source}"></label>
      <label>perplexity <input id="t-perp" type="number" value="${defaults.perplexity}"></label>
      <label>seed <input id="t-seed" type="number" value="${defaults.seed}"></label>
      <label class="inline" title="drop the 4 chrY genes and every gene with |r|>0.3 to them"><input type="checkbox" id="t-chry" ${defaults.exclude_chry ? "checked" : ""}> exclude chrY</label>
      <button id="t-run" class="primary">Run t-SNE</button>
    </div>
    <div id="t-status" class="small"></div>
  </div>
  <div class="card" id="t-plot-card" hidden>
    <div class="row">
      <label>colour by <select id="t-color"><option value="_src">real vs synthetic set</option>${
        voc.attributes.map((a) => `<option value="${esc(a.name)}">${esc(a.name)}</option>`).join("")}</select></label>
      <label class="inline"><input type="checkbox" id="t-facet" checked> one panel per tissue</label>
      <span class="small muted" id="t-summary"></span>
    </div>
    <div class="legend" id="t-legend"></div>
    <div id="t-plot"></div>
    <p class="small muted">Click a point to open that sample. One embedding is fitted over all sources together, on exact genes only (decoded synthetic and real data.npy compared on equal terms).</p>
  </div>`;
  $("#t-cond").value = defaults.condition;
  // At most 3 sources, one colour each: once three are ticked the rest are disabled
  // rather than rejected after the click.
  const limitSources = () => {
    const on = $$("[data-source]").filter((c) => c.checked).length;
    $$("[data-source]").forEach((c) => {
      c.disabled = !c.checked && on >= 3;
      c.parentElement.title = c.disabled ? "At most 3 sources: a scatter cannot keep more colours apart" : "";
    });
  };
  // Samples per tissue in each ticked source, under the chosen condition, from each
  // dataset's own label facets. A tissue a source has none of is muted, so a
  // kidney-only generated set does not silently produce empty synthetic panels.
  const sizeOf = Object.fromEntries(all.map((d) => [d.id, d.n]));
  const tissueCounts = async (src, cond) => {
    const [id, split] = src.split(":");
    const F = await datasetFacets(id, sizeOf[id]);
    const col = (name) => F.codes[F.attributes.indexOf(name)];
    const lev = (name) => F.levels[F.attributes.indexOf(name)];
    const t = col("tissue"), tl = lev("tissue"), c = col("condition"), cl = lev("condition");
    const sp = split ? col("split") : null, spl = split ? lev("split") : null;
    const out = {};
    for (let r = 0; r < F.n; r++) {
      if (cond !== "both" && cl[c[r]] !== cond) continue;
      if (sp && spl[sp[r]] !== split) continue;
      out[tl[t[r]]] = (out[tl[t[r]]] || 0) + 1;
    }
    return out;
  };
  const updateCounts = async () => {
    const srcs = $$("[data-source]").filter((c) => c.checked).map((c) => c.dataset.source);
    const cond = $("#t-cond").value;
    let per;
    try { per = await Promise.all(srcs.map((s) => tissueCounts(s, cond))); } catch (e) { return; }
    $("#t-count-key").textContent = srcs.length
      ? `Samples per tissue${cond === "both" ? "" : ` (${cond})`}: ${srcs.map((s) => sources.find(([v]) => v === s)?.[1] ?? s).join(" / ")}` : "";
    tissues.forEach((t) => {
      const n = per.map((m) => m[t] || 0);
      const empty = srcs.filter((_, k) => !n[k]);
      $(`[data-tissue-count="${t}"]`).textContent = srcs.length ? n.map((x) => x.toLocaleString()).join(" / ") : "";
      const label = $(`[data-tissue-label="${t}"]`);
      label.classList.toggle("muted", empty.length > 0);
      const name = (src) => sources.find(([v]) => v === src)?.[1] ?? src;
      label.title = empty.length ? `no ${cond === "both" ? "" : cond + " "}${t} samples in ${empty.map(name).join(", ")}` : "";
    });
  };
  $$("[data-source]").forEach((cb) => cb.onchange = () => { limitSources(); updateCounts(); });
  $("#t-cond").addEventListener("change", updateCounts);
  limitSources();
  updateCounts();
  $("#t-run").onclick = runTsne;
  $("#t-color").onchange = drawTsne;
  $("#t-facet").onchange = drawTsne;
  if (S.tsne?.result) {
    if (S.tsne.colorBy) $("#t-color").value = S.tsne.colorBy;
    drawTsne();
  }
}

async function runTsne() {
  const req = {
    sources: $$("[data-source]").filter((c) => c.checked).map((c) => c.dataset.source),
    tissues: $$("[data-tissue]").filter((c) => c.checked).map((c) => c.dataset.tissue),
    condition: $("#t-cond").value, max_per_source: parseInt($("#t-max").value, 10),
    perplexity: parseFloat($("#t-perp").value), exclude_chry: $("#t-chry").checked,
    seed: parseInt($("#t-seed").value, 10),
  };
  const box = $("#t-status");
  if (!req.sources.length) { box.innerHTML = banner("warn", "Pick at least one source."); return; }
  try {
    const job = await api("/tsne", { json: req });
    const poll = async () => {
      const j = await api(`/jobs/${job.id}`);
      box.innerHTML = `<div class="row"><div class="progress"><div style="width:${j.progress * 100}%"></div></div><span class="muted">${esc(j.status)} · ${esc(j.message)}</span></div>`;
      if (j.status === "done") {
        S.tsne = { request: req, result: j.result };
        box.innerHTML = "";
        drawTsne();
      } else if (j.status === "error" || j.status === "cancelled") {
        box.innerHTML = banner("bad", esc(j.error || j.status));
      } else setTimeout(poll, 1200);
    };
    poll();
  } catch (e) { errorInto(box, e); }
}

const SYMBOL = { normal: "circle", tumor: "diamond" };
function drawTsne() {
  const r = S.tsne.result, p = r.points, n = p.x.length;
  const colorBy = $("#t-color").value;
  S.tsne.colorBy = colorBy;
  $("#t-plot-card").hidden = false;
  const palette = [css("--series-1"), css("--series-2"), css("--series-3")];
  const other = css("--other"), surface = css("--surface"), grid = css("--grid"), ink2 = css("--ink-2");

  // Colour levels: the sources in request order, or the three most frequent values
  // of the attribute with everything else folded into "Other".
  const key = colorBy === "_src" ? p.src : p[colorBy];
  let levels;
  if (colorBy === "_src") levels = r.sources;
  else {
    const counts = {};
    key.forEach((k) => { counts[k] = (counts[k] || 0) + 1; });
    levels = Object.keys(counts).sort((a, b) => counts[b] - counts[a]).slice(0, 3);
  }
  const colorOf = (k) => { const i = levels.indexOf(k); return i >= 0 ? palette[i] : other; };
  const levelOf = (k) => (levels.includes(k) ? k : "Other");

  const facetOn = $("#t-facet").checked;
  const facets = facetOn ? Array.from(new Set(p.tissue)).sort() : [null];
  const cols = Math.min(facets.length, 3), rows = Math.ceil(facets.length / cols);
  const traces = [], annotations = [];
  const hover = "%{customdata[2]}<br>%{customdata[3]}<br>%{customdata[4]} · %{customdata[5]} · %{customdata[6]}<br>sex %{customdata[7]} · age %{customdata[8]} · %{customdata[9]}<extra></extra>";

  facets.forEach((f, fi) => {
    const ax = fi === 0 ? "" : String(fi + 1);
    const xa = `x${ax}`, ya = `y${ax}`;
    const inFacet = (i) => f === null || p.tissue[i] === f;
    if (f !== null) {
      const ctx = [...Array(n).keys()].filter((i) => !inFacet(i));
      traces.push({ type: "scattergl", mode: "markers", x: ctx.map((i) => p.x[i]), y: ctx.map((i) => p.y[i]),
        xaxis: xa, yaxis: ya, hoverinfo: "skip", showlegend: false, marker: { size: 4, color: grid } });
    }
    const groups = new Map();
    for (let i = 0; i < n; i++) {
      if (!inFacet(i)) continue;
      const g = `${levelOf(key[i])}|${p.synthetic[i]}|${p.condition[i]}`;
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(i);
    }
    // Paint order: "Other" first, then largest group to smallest, so whichever side is
    // smaller (a 64-sample set, or a 200-sample test split under a full replica) stays
    // visible on top instead of vanishing under the bigger cloud.
    const ordered = [...groups.entries()].sort(([a, ia], [b, ib]) =>
      (b.startsWith("Other|") - a.startsWith("Other|")) || ib.length - ia.length);
    for (const [g, idx] of ordered) {
      const [lvl, synthetic, cond] = g.split("|");
      const color = lvl === "Other" ? other : colorOf(lvl);
      const sym = (SYMBOL[cond] || "square") + (synthetic === "true" ? "-open" : "");
      traces.push({
        type: "scattergl", mode: "markers", xaxis: xa, yaxis: ya, showlegend: false,
        x: idx.map((i) => p.x[i]), y: idx.map((i) => p.y[i]),
        customdata: idx.map((i) => [p.dataset[i], p.index[i], p.sample_id[i], p.src[i], p.tissue[i], p.condition[i], p.subtype[i], p.sex[i], p.age[i], p.source[i]]),
        hovertemplate: hover,
        marker: synthetic === "true"
          ? { symbol: sym, size: 8, color, opacity: lvl === "Other" ? 0.5 : 0.9, line: { width: 1.5, color } }
          : { symbol: sym, size: 8, color, opacity: lvl === "Other" ? 0.45 : 0.8, line: { width: 1, color: surface } },
      });
    }
    if (f !== null) {
      annotations.push({ text: esc(f), showarrow: false, xref: `${xa} domain`, yref: `${ya} domain`, x: 0, y: 1.0,
        xanchor: "left", yanchor: "bottom", font: { size: 12, color: ink2 } });
    }
  });

  const axis = { showticklabels: false, showgrid: false, zeroline: false, showline: true, linecolor: grid, mirror: true };
  const layout = {
    height: Math.max(420, rows * (facetOn ? 320 : 620)), margin: { l: 10, r: 10, t: 30, b: 10 },
    paper_bgcolor: surface, plot_bgcolor: surface, hovermode: "closest", dragmode: "zoom",
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", color: ink2, size: 12 },
    hoverlabel: { bgcolor: surface, font: { color: css("--ink") }, bordercolor: grid },
    annotations,
  };
  if (facets.length > 1) layout.grid = { rows, columns: cols, pattern: "independent", xgap: 0.06, ygap: 0.16 };
  facets.forEach((_, fi) => {
    const ax = fi === 0 ? "" : String(fi + 1);
    layout[`xaxis${ax}`] = { ...axis, ...(fi ? { matches: "x" } : {}) };
    layout[`yaxis${ax}`] = { ...axis, ...(fi ? { matches: "y" } : {}) };
  });

  const swatch = (c) => `<span class="sw" style="background:${c}"></span>`;
  const shape = (d, open) => `<svg width="12" height="12" viewBox="0 0 12 12"><path d="${d}" fill="${open ? "none" : css("--ink-2")}" stroke="${css("--ink-2")}" stroke-width="1.5"/></svg>`;
  const circle = "M6 1.5a4.5 4.5 0 1 0 0.001 0z", diamond = "M6 1L11 6L6 11L1 6z";
  const hasOther = key.some((k) => !levels.includes(k));
  $("#t-legend").innerHTML = levels.map((l) => `<span>${swatch(colorOf(l))}${esc(l)}</span>`).join("") +
    (hasOther ? `<span>${swatch(other)}Other</span>` : "") +
    `<span>${shape(circle, false)}normal</span><span>${shape(diamond, false)}tumor</span>` +
    `<span>${shape(circle, false)}filled = real</span><span>${shape(circle, true)}open = synthetic</span>`;
  $("#t-summary").textContent = `${r.n.toLocaleString()} points · ${r.n_genes.toLocaleString()} genes · perplexity ${r.perplexity} · ` +
    Object.entries(r.counts).map(([k, v]) => `${k}: ${v}`).join(", ");

  const el = $("#t-plot");
  Plotly.react(el, traces, layout, { displaylogo: false, responsive: true });
  el.removeAllListeners?.("plotly_click");
  el.on("plotly_click", (ev) => {
    const cd = ev.points?.[0]?.customdata;
    if (cd) location.hash = `#/sample/${encodeURIComponent(cd[0])}/${cd[1]}`;
  });
}

/* =====================================================================
   t-SNE · covariate comparison (real vs the replica, within one cell)
   ===================================================================== */
const tsneTabs = (active) => `<div class="tabs">
  <a href="#/tsne" class="${active === "overview" ? "active" : ""}">Tissue overview</a>
  <a href="#/tsne/compare" class="${active === "compare" ? "active" : ""}">Covariate comparison</a></div>`;
const SENTINEL_LEVELS = ["unknown", "not_applicable"];
const LEVEL_ORDER = { grade: ["low", "high"] };   // vocab order is alphabetical; grade reads low -> high
const SMALL_GROUP = 20;

// Rows of one dataset's facet table matching every condition {attr: value}, tallied
// by one attribute's level. A condition value the dataset never holds matches nothing.
function tally(F, conds, by) {
  const col = (n) => F.codes[F.attributes.indexOf(n)];
  const lev = (n) => F.levels[F.attributes.indexOf(n)];
  const checks = Object.entries(conds).filter(([, v]) => v).map(([n, v]) => [col(n), lev(n).indexOf(v)]);
  const b = col(by), bl = lev(by), out = {};
  for (let r = 0; r < F.n; r++) {
    if (checks.some(([c, want]) => c[r] !== want)) continue;
    out[bl[b[r]]] = (out[bl[b[r]]] || 0) + 1;
  }
  return out;
}

async function renderCompare() {
  // Fetched once per visit: every real and replica row's labels as facet codes, so
  // every count below is computed in the page, instantly, before anything runs.
  const M = await api("/compare/meta");
  const realAttrs = facetAttrs(M.real);
  const order = realAttrs.map((a) => a.name).filter((n) => n !== "split");
  const levelsOf = (name) => realAttrs.find((a) => a.name === name).levels;
  const f = S.compare?.form || { cell: { tissue: "kidney", condition: "tumor", subtype: "kirc" }, covariate: "sex",
    groups: null, filters: {}, real_split: "all", exclude_chry: true, perplexity: 30, max_per_group: 500, seed: 0 };
  view().innerHTML = `${tsneTabs("compare")}
  <div class="grid2">
    <div class="card">
      <h2>Compare one covariate within a cell</h2>
      <p class="small muted">Real samples against the <code>${esc(M.replica)}</code> replica, inside one tissue · condition · subtype
        cell, split into two groups of one covariate. The embedding is fitted on this cell alone. Options show real / replica counts.</p>
      <h3>Cell</h3>
      <div class="attr-grid" id="c-cell">${M.cell.map((n) => `<label>${esc(n)}</label><select data-cell="${esc(n)}"></select><span></span>`).join("")}</div>
      <h3>Covariate and groups</h3>
      <div class="row"><label>covariate <select id="c-cov"></select></label></div>
      <div id="c-groups"></div>
      <details id="c-more"><summary>More filters <span class="small muted" id="c-more-note">(off: hold other attributes fixed)</span></summary>
        <div class="attr-grid" id="c-filters" style="margin-top:8px"></div></details>
      <h3>Real samples</h3>
      <div class="row">${["all", "train", "test"].map((v) => `<label class="inline"><input type="radio" name="c-split" value="${v}" ${f.real_split === v ? "checked" : ""}> ${v === "all" ? "all" : `${v} split`}</label>`).join("")}
        <span class="small muted">the replica copies the train split's labels, so train is the like-for-like comparison</span></div>
      <h3>Options</h3>
      <div class="row">
        <label class="inline" title="drop the 4 chrY genes and every gene with |r|>0.3 to them: otherwise sex separates on one pixel"><input type="checkbox" id="c-chry" ${f.exclude_chry ? "checked" : ""}> exclude chrY</label>
        <label>perplexity <input id="c-perp" type="number" value="${f.perplexity}"></label>
        <label>max per group <input id="c-cap" type="number" value="${f.max_per_group}"></label>
        <label>seed <input id="c-seed" type="number" value="${f.seed}"></label>
      </div>
      <div class="row"><button id="c-run" class="primary">Run comparison</button><span class="small muted" id="c-run-note"></span></div>
      <div id="c-status" class="small"></div>
    </div>
    <div class="card"><h2>Samples in this comparison</h2><div id="c-counts" class="small"></div></div>
  </div>
  <div class="card" id="c-plot-card" hidden>
    <div class="legend" id="c-legend"></div>
    <div id="c-plot"></div>
    <div id="c-metrics" class="small"></div>
    <p class="small muted">Click a point to open that sample. Grey points in each panel are the other side, for reference.</p>
  </div>`;

  let groups = f.groups;           // {A: [levels], B: [levels]}
  let chryTouched = false;
  $("#c-chry").onchange = () => { chryTouched = true; };

  const readForm = () => {
    const cell = Object.fromEntries($$("[data-cell]").map((s) => [s.dataset.cell, s.value]));
    const filters = Object.fromEntries($$("[data-filter]").map((s) => [s.dataset.filter, s.value]).filter(([, v]) => v));
    return { cell, covariate: $("#c-cov").value, groups, filters,
      real_split: $("input[name=c-split]:checked").value, exclude_chry: $("#c-chry").checked,
      perplexity: parseFloat($("#c-perp").value), max_per_group: parseInt($("#c-cap").value, 10),
      seed: parseInt($("#c-seed").value, 10) };
  };

  const update = (init) => {
    const cur = init || readForm();
    const cov = cur.covariate;
    // Cascade over the cell, then any "more filters", in attribute order, never
    // constrained by the compared covariate. Counts are real samples.
    const casc = order.filter((n) => n !== cov);
    const attrs = casc.map((n) => ({ name: n, levels: levelsOf(n) }));
    const sel = Object.fromEntries(casc.map((n) => [n, (M.cell.includes(n) ? cur.cell[n] : cur.filters[n]) || ""]));
    const fc = settleCascade(M.real, attrs, sel);
    // Replica counts for the same options, from the replica's own facets.
    const synCounts = (name) => {
      const conds = Object.fromEntries(casc.slice(0, casc.indexOf(name)).map((n) => [n, sel[n]]));
      return tally(M.synthetic, conds, name);
    };
    const fill = (s, name, anyLabel) => {
      const j = casc.indexOf(name), a = attrs[j], syn = synCounts(name);
      const opts = a.levels.map((l, i) => [l, fc.counts[j][i]]).filter(([l, c]) => c > 0 || l === sel[name]);
      s.innerHTML = `<option value="">${anyLabel}</option>` + opts.map(([l, c]) =>
        `<option value="${esc(l)}">${esc(l)} · ${c.toLocaleString()} / ${(syn[l] || 0).toLocaleString()}</option>`).join("");
      s.value = sel[name] || "";
    };
    $$("[data-cell]").forEach((s) => fill(s, s.dataset.cell, s.dataset.cell === "subtype" ? "any" : "choose…"));
    const filterNames = casc.filter((n) => !M.cell.includes(n));
    $("#c-filters").innerHTML = filterNames.map((n) => `<label>${esc(n)}</label><select data-filter="${esc(n)}"></select><span></span>`).join("");
    $$("[data-filter]").forEach((s) => { fill(s, s.dataset.filter, "any"); s.onchange = () => update(); });
    $$("[data-cell]").forEach((s) => { s.onchange = () => update(); });
    const active = filterNames.filter((n) => sel[n]);
    $("#c-more-note").textContent = active.length ? `(${active.map((n) => `${n} = ${sel[n]}`).join(", ")})` : "(off: hold other attributes fixed)";
    if (active.length) $("#c-more").open = true;

    // Conditions every count below shares: the cell plus any filters, and the split for real.
    const conds = Object.fromEntries(casc.map((n) => [n, sel[n]]));
    const split = $("input[name=c-split]:checked").value;
    const realConds = split === "all" ? conds : { ...conds, split };

    // Covariates: usable when at least two non-sentinel levels occur in the cell.
    const usable = {};
    M.covariates.forEach((c) => {
      const t = tally(M.real, conds, c);
      usable[c] = Object.keys(t).filter((l) => !SENTINEL_LEVELS.includes(l) && t[l] > 0);
    });
    $("#c-cov").innerHTML = M.covariates.map((c) => `<option value="${c}" ${usable[c].length < 2 ? "disabled" : ""}>${c}${
      usable[c].length < 2 ? " — not recorded in this cell" : ` · ${usable[c].length} levels`}</option>`).join("");
    const covNow = usable[cov]?.length >= 2 ? cov : M.covariates.find((c) => usable[c].length >= 2) || cov;
    $("#c-cov").value = covNow;
    if (covNow !== cov) { groups = null; return update({ ...cur, covariate: covNow }); }
    $("#c-cov").onchange = () => { groups = null; update(); };
    if (!chryTouched) $("#c-chry").checked = cov === "sex";

    // Levels of the covariate present in the cell, in reading order, sentinels last.
    const rT = tally(M.real, realConds, cov), sT = tally(M.synthetic, conds, cov);
    const custom = LEVEL_ORDER[cov] || [];
    const pref = [...custom, ...levelsOf(cov).filter((l) => !custom.includes(l))];
    const present = [...pref.filter((l) => !SENTINEL_LEVELS.includes(l)), ...pref.filter((l) => SENTINEL_LEVELS.includes(l))]
      .filter((l) => (rT[l] || 0) + (sT[l] || 0) > 0);
    const normal = present.filter((l) => !SENTINEL_LEVELS.includes(l));
    const keep = (g) => (g || []).filter((l) => present.includes(l));
    groups = groups && keep(groups.A).length && keep(groups.B).length
      ? { A: keep(groups.A), B: keep(groups.B) }
      : { A: normal.slice(0, 1), B: normal.slice(-1) };
    $("#c-groups").innerHTML = `<table><thead><tr><th>${esc(cov)}</th><th class="num">real</th><th class="num">replica</th><th>group A</th><th>group B</th></tr></thead><tbody>${
      present.map((l) => `<tr class="${SENTINEL_LEVELS.includes(l) ? "muted" : ""}"><td>${esc(l)}</td><td class="num">${(rT[l] || 0).toLocaleString()}</td><td class="num">${(sT[l] || 0).toLocaleString()}</td>
        <td><input type="checkbox" data-g="A" data-level="${esc(l)}" ${groups.A.includes(l) ? "checked" : ""}></td>
        <td><input type="checkbox" data-g="B" data-level="${esc(l)}" ${groups.B.includes(l) ? "checked" : ""}></td></tr>`).join("")}</tbody></table>`;
    $$("[data-g]").forEach((cb) => cb.onchange = () => {
      const other = cb.dataset.g === "A" ? "B" : "A";
      if (cb.checked) $(`[data-g="${other}"][data-level="${cb.dataset.level}"]`).checked = false;   // a level sits in one group
      groups = { A: $$('[data-g="A"]').filter((c) => c.checked).map((c) => c.dataset.level),
                 B: $$('[data-g="B"]').filter((c) => c.checked).map((c) => c.dataset.level) };
      update();
    });

    // The counts panel: matched samples per group and side, and what the plot will hold.
    const cap = parseInt($("#c-cap").value, 10) || 500;
    const sum = (t, ls) => ls.reduce((a, l) => a + (t[l] || 0), 0);
    const n = { real: { A: sum(rT, groups.A), B: sum(rT, groups.B) }, synthetic: { A: sum(sT, groups.A), B: sum(sT, groups.B) } };
    const plotted = (k) => Math.min(k, cap);
    const name = (g) => groups[g].length ? groups[g].join(" + ") : "—";
    const row = (label, v, fn = (x) => x) => `<tr><td>${label}</td><td class="num">${fn(v.A).toLocaleString()}</td><td class="num">${fn(v.B).toLocaleString()}</td><td class="num">${(fn(v.A) + fn(v.B)).toLocaleString()}</td></tr>`;
    const totalPts = plotted(n.real.A) + plotted(n.real.B) + plotted(n.synthetic.A) + plotted(n.synthetic.B);
    const warns = [];
    for (const side of ["real", "synthetic"]) for (const g of ["A", "B"]) {
      if (n[side][g] === 0) warns.push(`no ${side === "real" ? "real" : "replica"} samples in group ${g}`);
      else if (n[side][g] < SMALL_GROUP) warns.push(`group ${g} has only ${n[side][g]} ${side === "real" ? "real" : "replica"} samples`);
    }
    if (n.real.A > 0 && n.real.B > 0 && Math.min(n.real.A, n.real.B) < 5) warns.push("the linear probe needs at least 5 real samples per group");
    const cellName = M.cell.map((c) => sel[c]).filter(Boolean).join(" · ") || "no cell chosen";
    $("#c-counts").innerHTML = `
      <p><b>${esc(cellName)}</b>${active.length ? ` · ${active.map((k) => `${esc(k)} = ${esc(sel[k])}`).join(" · ")}` : ""}<br>
        <span class="muted">${esc(cov)}: A = ${esc(name("A"))} vs B = ${esc(name("B"))}</span></p>
      <table><thead><tr><th></th><th class="num">group A</th><th class="num">group B</th><th class="num">total</th></tr></thead><tbody>
        ${row(`real${split === "all" ? "" : ` (${split} split)`}`, n.real)}
        ${row(`replica <span class="muted">${esc(M.replica)}</span>`, n.synthetic)}
        ${row(`<b>on the plot</b> <span class="muted">(max ${cap} per group)</span>`, { A: plotted(n.real.A) + plotted(n.synthetic.A), B: plotted(n.real.B) + plotted(n.synthetic.B) })}
      </tbody></table>
      <p><b>${totalPts.toLocaleString()}</b> points: ${plotted(n.real.A) + plotted(n.real.B)} real, ${plotted(n.synthetic.A) + plotted(n.synthetic.B)} synthetic.</p>
      ${warns.map((w) => `<p class="warn-text">${esc(w)}</p>`).join("")}`;
    const blocked = !groups.A.length || !groups.B.length ? "tick at least one level for each group"
      : !M.cell.slice(0, 2).every((c) => sel[c]) ? "pick a tissue and a condition"
      : [n.real.A, n.real.B, n.synthetic.A, n.synthetic.B].some((k) => k === 0) ? "every group needs real and replica samples" : "";
    $("#c-run").disabled = !!blocked;
    $("#c-run-note").textContent = blocked;
  };

  $$("input[name=c-split]").forEach((r) => r.onchange = () => update());
  $("#c-cap").oninput = () => update();
  update(f);
  $("#c-run").onclick = runCompare;
  if (S.compare?.result) drawCompare();

  async function runCompare() {
    const req = readForm();
    const box = $("#c-status");
    try {
      const job = await api("/compare", { json: req });
      const poll = async () => {
        const j = await api(`/jobs/${job.id}`);
        box.innerHTML = `<div class="row"><div class="progress"><div style="width:${j.progress * 100}%"></div></div><span class="muted">${esc(j.status)} · ${esc(j.message)}</span></div>`;
        if (j.status === "done") {
          S.compare = { form: req, result: j.result };
          box.innerHTML = "";
          drawCompare();
        } else if (j.status === "error" || j.status === "cancelled") {
          box.innerHTML = banner("bad", esc(j.error || j.status));
        } else setTimeout(poll, 1000);
      };
      poll();
    } catch (e) { errorInto(box, e); }
  }
}

function drawCompare() {
  const { form, result: r } = S.compare, p = r.points, n = p.x.length;
  $("#c-plot-card").hidden = false;
  const col = { A: css("--series-1"), B: css("--series-2") };
  const surface = css("--surface"), grid = css("--grid"), ink2 = css("--ink-2"), context = css("--axis");
  const gname = (g) => form.groups[g].join(" + ");
  const hover = "%{customdata[2]}<br>group %{customdata[3]}<br>sex %{customdata[4]} · age %{customdata[5]}<br>stage %{customdata[6]} · grade %{customdata[7]}<extra></extra>";
  const traces = [];
  ["real", "synthetic"].forEach((side, k) => {
    const xa = k ? "x2" : "x", ya = k ? "y2" : "y";
    const other = [...Array(n).keys()].filter((i) => p.src[i] !== side);
    traces.push({ type: "scattergl", mode: "markers", xaxis: xa, yaxis: ya, hoverinfo: "skip", showlegend: false,
      x: other.map((i) => p.x[i]), y: other.map((i) => p.y[i]), marker: { size: 5, color: context } });
    // Larger group first, so the smaller one stays visible on top.
    const byGroup = ["A", "B"].map((g) => [g, [...Array(n).keys()].filter((i) => p.src[i] === side && p.group[i] === g)])
      .sort((a, b) => b[1].length - a[1].length);
    for (const [g, idx] of byGroup) {
      traces.push({ type: "scattergl", mode: "markers", xaxis: xa, yaxis: ya, showlegend: false,
        x: idx.map((i) => p.x[i]), y: idx.map((i) => p.y[i]),
        customdata: idx.map((i) => [p.dataset[i], p.index[i], p.sample_id[i], `${g}: ${p[form.covariate][i]}`, p.sex[i], p.age[i], p.stage[i], p.grade[i]]),
        hovertemplate: hover,
        marker: side === "synthetic"
          ? { symbol: "circle-open", size: 8, color: col[g], opacity: 0.9, line: { width: 1.5, color: col[g] } }
          : { symbol: "circle", size: 8, color: col[g], opacity: 0.8, line: { width: 1, color: surface } } });
    }
  });
  const axis = { showticklabels: false, showgrid: false, zeroline: false, showline: true, linecolor: grid, mirror: true };
  const count = (side) => r.plotted[side].A + r.plotted[side].B;
  const layout = {
    height: 520, margin: { l: 10, r: 10, t: 30, b: 10 }, paper_bgcolor: surface, plot_bgcolor: surface,
    hovermode: "closest", font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", color: ink2, size: 12 },
    hoverlabel: { bgcolor: surface, font: { color: css("--ink") }, bordercolor: grid },
    grid: { rows: 1, columns: 2, pattern: "independent", xgap: 0.04 },
    xaxis: axis, yaxis: axis, xaxis2: { ...axis, matches: "x" }, yaxis2: { ...axis, matches: "y" },
    annotations: [["real", "x", `Real · ${count("real")}`], ["synthetic", "x2", `Replica ${r.replica} · ${count("synthetic")}`]].map(([, xa, t]) => ({
      text: esc(t), showarrow: false, xref: `${xa} domain`, yref: `${xa === "x" ? "y" : "y2"} domain`, x: 0, y: 1.0,
      xanchor: "left", yanchor: "bottom", font: { size: 12, color: ink2 } })),
  };
  const swatch = (c) => `<span class="sw" style="background:${c}"></span>`;
  const shape = (open) => `<svg width="12" height="12" viewBox="0 0 12 12"><path d="M6 1.5a4.5 4.5 0 1 0 0.001 0z" fill="${open ? "none" : ink2}" stroke="${ink2}" stroke-width="1.5"/></svg>`;
  const cell = Object.values(form.cell).filter(Boolean).join(" · ");
  $("#c-legend").innerHTML = `<span><b>${esc(cell)}</b> · ${esc(form.covariate)}</span>` +
    `<span>${swatch(col.A)}A: ${esc(gname("A"))}</span><span>${swatch(col.B)}B: ${esc(gname("B"))}</span>` +
    `<span>${shape(false)}filled = real</span><span>${shape(true)}open = replica</span><span>${swatch(context)}other side</span>` +
    `<span class="muted">${r.n_genes.toLocaleString()} genes${form.exclude_chry ? " (chrY excluded)" : ""} · perplexity ${r.perplexity}</span>`;
  const el = $("#c-plot");
  Plotly.react(el, traces, layout, { displaylogo: false, responsive: true });
  el.removeAllListeners?.("plotly_click");
  el.on("plotly_click", (ev) => {
    const cd = ev.points?.[0]?.customdata;
    if (cd) location.hash = `#/sample/${encodeURIComponent(cd[0])}/${cd[1]}`;
  });

  // Metrics: real CV AUC is the ceiling (how separable A and B are in real data at
  // all); train-real/test-synthetic AUC asks whether replica samples carry that signal.
  const m = r.metrics, pr = m.probe, kn = m.knn, f3 = (x) => (x == null ? "–" : x.toFixed(3));
  let reading = "";
  if (pr && pr.real_cv_auc > 0.55) {
    const share = (pr.train_real_test_synthetic_auc - 0.5) / (pr.real_cv_auc - 0.5);
    // An AUC from a couple of hundred samples per group is good to about ±0.03, so a
    // replica within 0.05 of the real ceiling matches it. Clearly above the ceiling is
    // not "better": the replica separates the groups more cleanly than real samples
    // do, i.e. it may exaggerate the difference.
    const gap = pr.train_real_test_synthetic_auc - pr.real_cv_auc;
    reading = gap > 0.05
      ? "The replica separates the groups clearly more cleanly than real data does (AUC above the real ceiling), which suggests it exaggerates the difference rather than reproducing it."
      : gap >= -0.05
        ? "The replica separates the groups about as well as real data does (within ±0.05 AUC, about the noise at these group sizes)."
        : `The replica carries about <b>${Math.round(Math.max(0, share) * 100)}%</b> of the real separation above chance.`;
  } else if (pr) {
    reading = "The groups barely separate in real data here (CV AUC ≤ 0.55), so there is little signal for the replica to reproduce.";
  }
  $("#c-metrics").innerHTML = `<table class="wrap"><tbody>
    <tr><td>Real CV AUC <span class="muted">(ceiling: how separable A and B are in real data)</span></td><td class="num">${pr ? f3(pr.real_cv_auc) : "–"}</td></tr>
    <tr><td>Train on real → test on replica AUC <span class="muted">(does the replica carry that signal?)</span></td><td class="num">${pr ? f3(pr.train_real_test_synthetic_auc) : "–"}</td></tr>
    <tr><td>kNN group agreement, real · replica · chance <span class="muted">(k = ${kn?.k ?? 15})</span></td><td class="num">${kn ? `${f3(kn.real_balanced)} · ${f3(kn.synthetic_balanced)} · ${f3(kn.chance_balanced)}` : "–"}</td></tr>
    </tbody></table>
    <p>${reading}${!pr ? " The linear probe needs at least 5 real samples per group." : ""}</p>`;
}

/* =====================================================================
   Sample
   ===================================================================== */
async function renderSample(id, idx, tab) {
  const i = parseInt(idx, 10);
  const s = await api(`/datasets/${encodeURIComponent(id)}/samples/${i}`);
  const base = `#/sample/${encodeURIComponent(id)}/`;
  const L = s.labels;
  const shown = ["tissue", "condition", "subtype", "source", "sex", "age", "stage", "grade", "split", "real_support", "extrapolated"];
  view().innerHTML = `
  <div class="card">
    <div class="row">
      <a href="#/datasets/${encodeURIComponent(id)}">${esc(id)}</a> <span class="muted">›</span>
      <h2 style="margin:0">${esc(L.sample_id)}</h2>
      <span class="muted small">row ${i} of ${s.n.toLocaleString()} · ${esc(s.kind)}${s.meta?.guidance_scale != null ? ` · w=${s.meta.guidance_scale}` : ""}</span>
      <span style="margin-left:auto"></span>
      ${i > 0 ? `<a href="${base}${i - 1}${tab ? "/genes" : ""}">‹ prev</a>` : ""}
      ${i < s.n - 1 ? `<a href="${base}${i + 1}${tab ? "/genes" : ""}">next ›</a>` : ""}
    </div>
    <div class="chips">${shown.filter((k) => L[k] != null).map((k) => `<span class="chip">${esc(k)} <b>${esc(L[k])}</b></span>`).join("")}
      ${s.paired_real_index != null ? `<a class="chip" href="#/sample/real/${s.paired_real_index}${tab ? "/genes" : ""}">paired real sample ›</a>` : ""}</div>
  </div>
  <div class="tabs">
    <a href="${base}${i}" class="${tab ? "" : "active"}">Image</a>
    <a href="${base}${i}/genes" class="${tab ? "active" : ""}">Gene vector</a>
  </div>
  <div id="sample-body"></div>`;
  if (tab === "genes") await sampleGenes(id, i, s);
  else sampleImage(id, i, s);
}

function sampleImage(id, i, s) {
  const el = $("#sample-body");
  if (!s.has_image) { el.innerHTML = banner("info", "No images stored for this dataset."); return; }
  const src = (c) => `${S.api}/datasets/${encodeURIComponent(id)}/samples/${i}/image.png?channel=${c}&theme=${theme()}`;
  el.innerHTML = `
  <div class="grid2">
    <div class="card">
      <h2>Channels <span class="small muted">(${s.layout} layout · 0 → 1, ${theme() === "dark" ? "dark → light" : "light → dark"} · click to inspect)</span></h2>
      <div class="row"><button class="chan-btn" data-c="max">max over channels</button></div>
      <div class="channels">${Array.from({ length: 16 }, (_, k) => `
        <div class="chan" data-c="${k}"><img src="${src(k)}" alt="channel ${k}"><div>channel ${k}${k === 15 ? " · overflow" : ""}</div></div>`).join("")}</div>
    </div>
    <div class="card">
      <h2 id="hm-title">Inspect</h2>
      <p class="small muted">Hover a pixel for its value and the genes stored there. Channels 0–14 hold one gene per pixel; channel 15 holds the average of every overflow gene at that pixel.</p>
      <div id="heatmap"></div>
    </div>
  </div>`;
  const pick = async (c) => {
    $$(".chan, .chan-btn").forEach((d) => d.classList.toggle("sel", d.dataset.c === String(c)));
    $("#hm-title").textContent = c === "max" ? "Max over channels" : `Channel ${c}`;
    try {
      const d = await api(`/datasets/${encodeURIComponent(id)}/samples/${i}/channel/${c}`);
      const [r0, , c0] = d.box;
      const ramp = theme() === "dark" ? [...RAMP].reverse() : RAMP;
      const surface = css("--surface");
      Plotly.react("heatmap", [{
        type: "heatmap", z: d.z, customdata: d.genes,
        x: d.z[0].map((_, k) => c0 + k), y: d.z.map((_, k) => r0 + k),
        colorscale: ramp.map((col, k) => [k / (ramp.length - 1), col]), zmin: 0, zmax: 1,
        hoverongaps: false, colorbar: { thickness: 10, outlinewidth: 0, tickfont: { color: css("--ink-2") } },
        hovertemplate: "row %{y}, col %{x}<br>value %{z:.3f}<br>%{customdata}<extra></extra>",
      }], {
        height: 560, margin: { l: 40, r: 10, t: 10, b: 30 }, paper_bgcolor: surface, plot_bgcolor: surface,
        font: { color: css("--ink-2"), size: 11 },
        xaxis: { showgrid: false, zeroline: false, constrain: "domain" },
        yaxis: { showgrid: false, zeroline: false, autorange: "reversed", scaleanchor: "x" },
        hoverlabel: { bgcolor: surface, font: { color: css("--ink") } },
      }, { displaylogo: false, responsive: true });
    } catch (e) { errorInto($("#heatmap"), e); }
  };
  $$(".chan, .chan-btn").forEach((d) => d.onclick = () => pick(d.dataset.c));
  pick("max");
}

const SD_FLOOR = 0.1;
async function sampleGenes(id, i, s) {
  const el = $("#sample-body");
  el.innerHTML = `<div class="card">loading 18,154 genes…</div>`;
  const [g, lay] = await Promise.all([api(`/datasets/${encodeURIComponent(id)}/samples/${i}/genes`), layoutGenes(s.layout)]);
  const N = g.values.length;
  const z = g.values.map((v, k) => (v - g.cell_mean[k]) / Math.max(g.cell_sd[k], SD_FLOOR));
  const all = [...Array(N).keys()];
  el.innerHTML = `
  <div class="card">
    <div class="row">
      <span class="small">Values: <b>${esc(g.source)}</b>. Reference: real <b>${esc(g.cell.tissue)} · ${esc(g.cell.condition)}</b> samples (n=${g.cell.n.toLocaleString()}).
      z = (value − mean) / max(sd, ${SD_FLOOR}).</span>
      <a class="chip" style="margin-left:auto" href="${S.api}/datasets/${encodeURIComponent(id)}/samples/${i}/genes.csv">download CSV</a>
    </div>
    <h3>Largest deviations from the real cell</h3>
    <div id="zbars"></div>
  </div>
  <div class="card">
    <div class="row">
      <input id="gq" placeholder="search gene symbol" size="24">
      <label>sort <select id="gsort">
        <option value="absz">|z| high → low</option><option value="val">value high → low</option>
        <option value="valasc">value low → high</option><option value="sym">symbol A → Z</option>
        <option value="pos">pixel position</option></select></label>
      <label class="inline"><input type="checkbox" id="gexact"> exact genes only</label>
      <span style="margin-left:auto"></span>
      <button id="gprev">‹</button><span id="ginfo" class="small muted"></span><button id="gnext">›</button>
    </div>
    <div id="gtable" class="scroll"></div>
  </div>`;

  // Top |z| as a diverging bar chart: above the real cell in red, below in blue.
  const top = all.filter((k) => g.cell_sd[k] > 0).sort((a, b) => Math.abs(z[b]) - Math.abs(z[a])).slice(0, 25).reverse();
  const surface = css("--surface");
  Plotly.react("zbars", [{
    type: "bar", orientation: "h", y: top.map((k) => lay.symbols[k]), x: top.map((k) => z[k]),
    marker: { color: top.map((k) => (z[k] >= 0 ? css("--div-pos") : css("--div-neg"))) },
    customdata: top.map((k) => [g.values[k], g.cell_mean[k], g.cell_sd[k]]),
    hovertemplate: "%{y}<br>z %{x:.2f}<br>value %{customdata[0]:.3f}<br>cell mean %{customdata[1]:.3f} ± %{customdata[2]:.3f}<extra></extra>",
  }], {
    height: 25 * 20 + 50, bargap: 0.3, barcornerradius: 4, margin: { l: 90, r: 20, t: 6, b: 30 },
    paper_bgcolor: surface, plot_bgcolor: surface, font: { color: css("--ink-2"), size: 11 },
    xaxis: { title: { text: "z vs real cell" }, gridcolor: css("--grid"), zerolinecolor: css("--axis") },
    yaxis: { automargin: true }, hoverlabel: { bgcolor: surface, font: { color: css("--ink") } },
  }, { displaylogo: false, responsive: true });

  let page = 0;
  const per = 150;
  const draw = () => {
    const q = $("#gq").value.trim().toUpperCase();
    let rows = all.filter((k) => (!q || lay.symbols[k].toUpperCase().includes(q)) && (!$("#gexact").checked || lay.exact[k]));
    const sort = $("#gsort").value;
    const cmp = {
      absz: (a, b) => Math.abs(z[b]) - Math.abs(z[a]), val: (a, b) => g.values[b] - g.values[a],
      valasc: (a, b) => g.values[a] - g.values[b], sym: (a, b) => lay.symbols[a].localeCompare(lay.symbols[b]),
      pos: (a, b) => lay.row[a] - lay.row[b] || lay.col[a] - lay.col[b] || lay.channel[a] - lay.channel[b],
    }[sort];
    rows.sort(cmp);
    const pages = Math.max(1, Math.ceil(rows.length / per));
    page = Math.min(page, pages - 1);
    $("#ginfo").textContent = `${rows.length.toLocaleString()} genes · page ${page + 1}/${pages}`;
    const slice = rows.slice(page * per, (page + 1) * per);
    $("#gtable").innerHTML = `<table><thead><tr><th>gene</th><th class="num">value</th><th class="num">cell mean</th><th class="num">cell sd</th>
      <th class="num">z</th><th class="num">pixel (row, col)</th><th class="num">channel</th><th>reconstruction</th></tr></thead><tbody>${
      slice.map((k) => `<tr><td>${esc(lay.symbols[k])}</td><td class="num">${g.values[k].toFixed(3)}</td>
        <td class="num">${g.cell_mean[k].toFixed(3)}</td><td class="num">${g.cell_sd[k].toFixed(3)}</td>
        <td class="num">${z[k].toFixed(2)}</td><td class="num">${lay.row[k]}, ${lay.col[k]}</td><td class="num">${lay.channel[k]}</td>
        <td class="muted">${s.kind === "real" ? "data.npy" : lay.exact[k] ? "exact" : "pixel average (collision)"}</td></tr>`).join("")}</tbody></table>`;
  };
  $("#gq").oninput = () => { page = 0; draw(); };
  $("#gsort").onchange = () => { page = 0; draw(); };
  $("#gexact").onchange = () => { page = 0; draw(); };
  $("#gprev").onclick = () => { page = Math.max(0, page - 1); draw(); };
  $("#gnext").onclick = () => { page += 1; draw(); };
  draw();
}

/* ---------- boot ---------- */
(async function boot() {
  try {
    const cfg = await local("/local/config");
    S.api = cfg.api_base;
  } catch (_) { /* opened without the control app; keep the default */ }
  window.addEventListener("hashchange", route);
  route();
  setInterval(pollStatus, 8000);
  pollStatus();
})();
