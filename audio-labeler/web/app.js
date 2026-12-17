// Audio labeler: a grid of candidate segments, each a spectrogram with a play button.
// The interaction is the species search's (search/web/app.js): the same selection,
// cutoff line, shortcuts and undo. What is confirmed is recorded in Label Studio;
// rejections and the effort log stay in the labeler.
// Served at /hub/audio/ on the Label Studio origin: every URL here is relative.

const $ = (s) => document.querySelector(s);
const PAD = 0.5;           // s of context around a segment (server.py PAD)
const F_MAX = 12000;       // Hz at the top of every spectrogram (sound.py F_MAX)
const BEAT = 15;           // s between effort beats (effort.py BEAT)
const ACTIVE = 60;         // s after the last key, click or sound that still count as work

const state = {
  user: null, project: null, species: [], query: null, taxon: null, results: [],
  selection: new Set(), cursor: -1, cutoff: -1, panel: null, armed: false, generation: 0,
  playing: null,
};
const session = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));

const number = (n) => (n ?? 0).toLocaleString("en");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const source = () => document.querySelector("input[name=source]:checked").value;
const displayName = (t) => (t && (t.english || t.label || t.scientific_name)) || "";
const commonName = (sci) => displayName(state.species.find((e) => e.scientific_name === sci)) || sci;
const seconds = (s) => (s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`);
const khz = (hz) => `${(hz / 1000).toFixed(1)}`;
const plural = (n) => `${n} ${n === 1 ? "segment" : "segments"}`;

// ---------------------------------------------------------------- network --
async function api(path, options = {}) {
  const r = await fetch(path, { credentials: "same-origin", ...options });
  if (r.status === 401) { showLogin(); throw new Error("not signed in to Label Studio"); }
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
  return r.json();
}
const post = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ project: state.project, session, source: source(),
                         species: state.query, ...body }),
});

function toast(text, bad = false, undo = null) {
  const node = document.createElement("div");
  node.className = "toast" + (bad ? " bad" : "");
  node.textContent = text;
  if (undo) {
    const b = document.createElement("button");
    b.className = "plain";
    b.textContent = "Undo";
    b.addEventListener("click", () => { node.remove(); undo(); });
    node.append(b);
  }
  $("#toasts").append(node);
  setTimeout(() => node.remove(), undo ? 10000 : 6000);
}

function showLogin() {
  $("#login").hidden = false;
  $("#app").hidden = true;
  $("#loginLink").href = "/user/login/?next=" + encodeURIComponent(location.pathname);
}

// ----------------------------------------------------------------- effort --
// Work is what the page sees: a key, a click or sound playing in the last ACTIVE s,
// with the tab visible. Each beat reports the seconds since the previous one.
let lastActivity = Date.now(), lastBeat = Date.now();
const touch = () => { lastActivity = Date.now(); };
["keydown", "pointerdown", "wheel"].forEach((e) => document.addEventListener(e, touch, { passive: true }));

async function beat() {
  const now = Date.now();
  const since = (now - lastBeat) / 1000;
  lastBeat = now;
  const working = document.visibilityState === "visible" && state.project &&
    (now - lastActivity < ACTIVE * 1000 || !$("#player").paused);
  if (!working) return;
  try {
    await post("api/beat", { seconds: Math.min(since, 2 * BEAT) });
    showEffort(await api(`api/effort?project=${state.project}`));
  } catch { /* the next beat tries again */ }
}
setInterval(beat, BEAT * 1000);
document.addEventListener("visibilitychange", () => { lastBeat = Date.now(); });

function showEffort(e) {
  if (!e) return;
  $("#effort").innerHTML = `<b>${e.minutes.toFixed(1)}</b> min · <b>${number(e.reviewed)}</b> reviewed · `
    + `<b>${number(e.confirmed)}</b> confirmed · ${seconds(e.audio_s || 0)} of audio`;
}

// ------------------------------------------------------------------ start --
async function renderSpaces() {
  const me = await api("/hub/team/api/me").catch(() => ({ spaces: [] }));
  const pick = $("#space");
  pick.textContent = "";
  for (const sp of me.spaces || []) pick.append(new Option(sp.title, sp.id, sp.current, sp.current));
  pick.closest("label").hidden = (me.spaces || []).length < 2;
}
$("#space").addEventListener("change", (ev) => {
  const f = document.createElement("form");
  f.method = "post";
  f.action = `/hub/team/space/${ev.target.value}`;
  document.body.append(f);
  f.submit();
});
$("#project").addEventListener("change", (ev) => start(ev.target.value));

function showUser(email) {
  $("#user").textContent = (email || "?").split("@")[0].slice(0, 2);
  $("#user").title = email || "";
}

async function start(project = "") {
  const s = await api("api/state" + (project ? `?project=${project}` : ""));
  renderSpaces();
  $("#login").hidden = true;
  $("#app").hidden = false;
  showUser(s.user);
  state.project = s.project;
  if (!s.project) {
    $("#taxonCommon").textContent = "No audio project in this space";
    $("#queryStatus").textContent = "Its recordings have not been indexed. Pick another space above.";
    $("#searchForm").hidden = $("#empty").hidden = true;
    return;
  }
  Object.assign(state, { user: s.user, species: s.species, query: null, taxon: null, results: [] });
  $("#projectPick").hidden = s.projects.length < 2;
  $("#project").textContent = "";
  for (const p of s.projects) $("#project").append(new Option(p.title, p.id, p.id === s.project, p.id === s.project));
  const title = (s.projects.find((p) => p.id === s.project) || {}).title || `project ${s.project}`;
  const ix = s.index;
  $("#indexInfo").textContent = title;
  $("#queryStatus").textContent =
    `${ix.hours.toFixed(1)} h of recording in ${number(ix.files)} files · the event detector keeps `
    + `${ix.event_hours.toFixed(1)} h (${Math.round(100 * ix.event_fraction)} %) in ${number(ix.events)} events · `
    + `${number(ix.windows)} BirdNET windows`;
  $("#indexInfo").title = `${ix.model} · indexed ${ix.date}`;
  showEffort(s.effort);
  renderGrid();
  renderSpecies($("#speciesFilter").value);
}

function renderSpecies(filter) {
  const norm = (s) => (s || "").normalize("NFD").replace(/\p{Diacritic}/gu, "").toLowerCase();
  const q = norm(filter);
  const list = $("#speciesList");
  list.textContent = "";
  for (const sp of state.species) {
    if (q && !norm([sp.label, sp.english, sp.scientific_name].join(" ")).includes(q)) continue;
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-current", String(state.query === sp.scientific_name));
    b.title = `${number(sp.labeled)} segments identified by people · ${number(sp.predicted)} model predictions`
      + (sp.birdnet ? "" : " · not among BirdNET's classes");
    b.innerHTML = `<span class="name">${esc(displayName(sp))}</span>
      <span class="count"><span class="done">${number(sp.labeled)}</span> <span class="pred">/ ${number(sp.predicted)}</span></span>
      <span class="scientific${sp.birdnet ? "" : " nobirdnet"}">${esc(sp.scientific_name)}${sp.birdnet ? "" : " · not in BirdNET"}</span>`;
    b.addEventListener("click", () => search(sp.scientific_name));
    li.append(b);
    list.append(li);
  }
}
$("#speciesFilter").addEventListener("input", (ev) => renderSpecies(ev.target.value));
$("#refresh").addEventListener("click", async () => {
  const r = await post("api/refresh", {});
  toast(`${number(r.labeled)} labeled regions in Label Studio`);
  if (state.query) search(state.query);
});
for (const r of document.querySelectorAll("input[name=source]")) {
  r.addEventListener("change", () => { if (state.query) search(state.query); });
}
$("#identified").addEventListener("change", () => { if (state.query) search(state.query); });

// ----------------------------------------------------------------- search --
async function search(species) {
  if (!species) return;
  state.query = species;
  stop();
  $("#empty").hidden = true;
  $("#queryStatus").textContent = "Searching…";
  const p = new URLSearchParams({ project: state.project, species, source: source(),
                                  identified: $("#identified").value, n: "300" });
  let r;
  try {
    r = await api("api/search?" + p);
  } catch (e) {
    $("#queryStatus").textContent = `The search failed: ${e.message}. Try again.`;
    return;
  }
  Object.assign(state, {
    taxon: r.taxon, results: r.results, generation: state.generation + 1,
    selection: new Set(), cursor: r.results.length ? 0 : -1, cutoff: -1, armed: false,
  });
  const which = { no: "unidentified", yes: "already identified", all: "in total" }[$("#identified").value];
  $("#taxonCommon").textContent = displayName(r.taxon) || species;
  $("#taxonSci").textContent = r.taxon && displayName(r.taxon) !== species ? species : "";
  $("#queryStatus").textContent = `${number(r.total)} ${which} segments · ranked by ${r.ranked_by}`
    + (r.note ? ` · ${r.note}` : "") + ` · ${r.ms} ms`;
  renderSpecies($("#speciesFilter").value);
  renderGrid();
  $("#grid").focus({ preventScroll: true });
  if ($("#autoplay").checked && state.results.length) play(0);
}

// ------------------------------------------------------------------- grid --
/** The card shows [start − PAD, end + PAD] × [0, top]: where its marks go, in %. */
function geometry(r) {
  const a = Math.max(0, r.start - PAD), b = Math.min(r.duration || r.end + PAD, r.end + PAD);
  const top = Math.min(F_MAX, (r.sr || 48000) / 2);
  const x = (t) => (100 * (t - a)) / Math.max(1e-6, b - a);
  const y = (f) => 100 * (1 - Math.min(f, top) / top);
  return { a, b, x, y };
}

function renderGrid() {
  const g = $("#grid");
  g.textContent = "";
  state.results.forEach((r, i) => {
    if (i === state.cutoff + 1 && state.cutoff >= 0) g.append(cutoffLine());
    const b = document.createElement("div");
    b.className = "cell" + (i === state.cursor ? " cursor" : "") + (r.identification ? " identified" : "")
      + (state.playing === r.id ? " playing" : "");
    b.setAttribute("role", "button");
    b.setAttribute("aria-pressed", String(state.selection.has(r.id)));
    b.dataset.i = i;
    const { x, y } = geometry(r);
    const box = r.fmin != null
      ? `<span class="eventBox" style="left:${x(r.start)}%;width:${x(r.end) - x(r.start)}%;top:${y(r.fmax)}%;height:${y(r.fmin) - y(r.fmax)}%"></span>`
      : `<span class="segSpan" style="left:${x(r.start)}%;width:${x(r.end) - x(r.start)}%"></span>`;
    const tag = r.identification
      ? `<span class="identifiedName">${esc(commonName(r.identification.scientific_name))}</span>` : "";
    const where = r.fmin != null ? ` · ${khz(r.fmin)}–${khz(r.fmax)} kHz` : "";
    b.title = [r.identification ? commonName(r.identification.scientific_name) : "unidentified",
               `${r.kind} ${seconds(r.start)}–${seconds(r.end)}${where}`, (r.file || "").split("/").slice(-1)[0],
               `score ${r.score.toFixed(3)}`].join(" · ");
    b.innerHTML = `<img loading="lazy" src="spec/${r.id}.png" alt="">${box}
      <span class="rank">${r.rank}</span>
      <span class="when">${seconds(r.start)}–${seconds(r.end)}</span>
      <span class="sim">${r.score.toFixed(3)}</span>${tag}
      <button type="button" class="play" aria-label="Play">${state.playing === r.id ? "❚❚" : "▶"}</button>`;
    b.querySelector(".play").addEventListener("click", (ev) => {
      ev.stopPropagation();
      state.cursor = i;
      state.playing === r.id ? stop() : play(i);
    });
    b.addEventListener("click", (ev) => {
      state.armed = false;
      if (ev.shiftKey && state.cursor >= 0) selectRange(state.cursor, i);
      else { toggle(i); state.cursor = i; }
      renderGrid();
    });
    b.addEventListener("dblclick", () => openPanel(i));
    b.addEventListener("contextmenu", (ev) => { ev.preventDefault(); openPanel(i); });
    g.append(b);
  });
  if (!state.results.length && state.query) {
    $("#empty").hidden = false;
    $("#empty").textContent = "No segments for this species from this source.";
  }
  updateActions();
}

function cutoffLine() {
  const n = state.cutoff + 1;
  const d = document.createElement("div");
  d.className = "cutoff";
  d.innerHTML = state.armed
    ? `<span>Press Enter again to confirm ${n} as ${esc(displayName(state.taxon))} · any other key cancels</span>`
    : `<span class="mono">Cutoff line · ${plural(n)} above</span>`;
  const b = document.createElement("button");
  b.className = "confirm";
  b.textContent = n === 1 ? "Confirm the segment above" : `Confirm the ${n} above`;
  b.addEventListener("click", () => confirmRows(state.results.slice(0, n)));
  d.append(b);
  return d;
}

const toggle = (i) => {
  const d = state.results[i].id;
  state.selection.has(d) ? state.selection.delete(d) : state.selection.add(d);
};
function selectRange(from, to) {
  const [a, b] = from <= to ? [from, to] : [to, from];
  for (let i = a; i <= b; i++) state.selection.add(state.results[i].id);
  state.cursor = to;
}
function updateActions() {
  const n = state.selection.size;
  $("#actions").hidden = n === 0;
  $("#selectionCount").textContent = `${n} selected`;
  $("#acceptName").textContent = displayName(state.taxon);
}

// ------------------------------------------------------------------- sound --
const player = $("#player");
let playheadFrame = null;

function play(i) {
  const r = state.results[i];
  if (!r) return;
  stop(false);
  state.playing = r.id;
  player.src = `clip/${r.id}.wav`;
  player.play().catch((e) => { if (e.name !== "AbortError") toast("Could not play: " + e.message, true); });
  post("api/played", { segment: r.id }).catch(() => {});
  touch();
  renderGrid();
  const { a, b } = geometry(r);
  const tick = () => {
    const cell = document.querySelector(`.cell[data-i="${state.results.findIndex((x) => x.id === r.id)}"]`);
    if (cell && state.playing === r.id) {
      let ph = cell.querySelector(".playhead");
      if (!ph) { ph = document.createElement("span"); ph.className = "playhead"; cell.append(ph); }
      ph.style.left = `${(100 * player.currentTime) / Math.max(1e-6, b - a)}%`;
      playheadFrame = requestAnimationFrame(tick);
    }
  };
  playheadFrame = requestAnimationFrame(tick);
}
function stop(render = true) {
  if (playheadFrame) cancelAnimationFrame(playheadFrame);
  player.pause();
  const was = state.playing;
  state.playing = null;
  if (was && render) renderGrid();
}
player.addEventListener("ended", () => stop());
$("#panelPlay").addEventListener("click", () => {
  const i = state.results.findIndex((x) => x.id === state.panel);
  if (i >= 0) (state.playing === state.panel ? stop() : play(i));
});

// ----------------------------------------------------------------- actions --
const selected = () => state.results.filter((r) => state.selection.has(r.id));
function bump(sci, delta) {
  const sp = state.species.find((e) => e.scientific_name === sci);
  if (sp) { sp.labeled += delta; renderSpecies($("#speciesFilter").value); }
}
const inFlight = new Set();      // a double click or a held key must not send a segment twice

async function confirmRows(rows) {
  rows = rows.filter((r) => !inFlight.has(r.id));
  if (!state.taxon || !rows.length) return;
  const species = state.query, name = displayName(state.taxon), gen = state.generation, src = source();
  const ids = rows.map((r) => r.id);
  stop(false);
  markLeaving(ids);
  ids.forEach((d) => inFlight.add(d));
  try {
    const r = await post("api/accept", { segments: ids });
    const written = r.accepted.filter((a) => a.result !== "already_labeled");
    const regions = Object.fromEntries(written.map((a) => [a.segment, a.region]));
    const undo = () => undoConfirm(species, src, regions, rows.filter((x) => x.id in regions), gen);
    toast(`${plural(written.length)} confirmed as ${name}`
      + (r.failures.length ? ` · ${r.failures.length} failed` : ""), r.failures.length > 0,
      written.length ? undo : null);
    if (r.failures.length) toast(r.failures[0].error, true);
    apply(new Set(r.accepted.map((a) => a.segment)),
          { scientific_name: species, by: state.user, at: new Date().toISOString() },
          new Set(Object.keys(regions)));
    bump(species, written.length);
    advance();
    api(`api/effort?project=${state.project}`).then(showEffort).catch(() => {});
  } catch (e) {
    toast("Could not write to Label Studio: " + e.message, true);
    renderGrid();
  } finally {
    ids.forEach((d) => inFlight.delete(d));
  }
}

async function undoConfirm(species, src, regions, rows, gen) {
  try {
    const r = await api("api/accept/undo", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project: state.project, session, source: src, species,
                             segments: Object.keys(regions), regions }),
    });
    const undone = new Set(r.undone);
    if (r.failures.length) toast(`Could not undo ${plural(r.failures.length)}: ${r.failures[0].error}`, true);
    bump(species, -undone.size);
    restore(rows.filter((x) => undone.has(x.id)), gen, true);
    if (undone.size) toast(`Undone: ${plural(undone.size)} back to unidentified`);
  } catch (e) {
    toast("Could not undo: " + e.message, true);
  }
}

async function rejectRows(rows) {
  rows = rows.filter((r) => !inFlight.has(r.id));
  if (!state.taxon || !rows.length) return;
  const species = state.query, name = displayName(state.taxon), gen = state.generation, src = source();
  const ids = rows.map((r) => r.id);
  stop(false);
  markLeaving(ids);
  ids.forEach((d) => inFlight.add(d));
  try {
    const r = await post("api/reject", { segments: ids });
    const undo = () => undoReject(species, src, r.new, rows.filter((x) => r.new.includes(x.id)), gen);
    toast(`${plural(ids.length)} rejected for ${name}`, false, r.new.length ? undo : null);
    apply(new Set(ids), null);
    advance();
    api(`api/effort?project=${state.project}`).then(showEffort).catch(() => {});
  } catch (e) {
    toast("Could not reject: " + e.message, true);
    renderGrid();
  } finally {
    ids.forEach((d) => inFlight.delete(d));
  }
}

async function undoReject(species, src, ids, rows, gen) {
  try {
    await api("api/reject/undo", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project: state.project, session, source: src, species, segments: ids }),
    });
    restore(rows, gen, false);
    toast(`Undone: ${plural(ids.length)} no longer rejected`);
  } catch (e) {
    toast("Could not undo: " + e.message, true);
  }
}

/** After a decision the cursor stays where it was, on the next segment: play it. */
function advance() {
  if ($("#autoplay").checked && state.cursor >= 0 && state.results[state.cursor]) play(state.cursor);
}

function restore(rows, gen, clearIdentification) {
  if (gen !== state.generation) return;
  if ($("#identified").value === "no") {
    const back = rows.filter((r) => !state.results.includes(r));
    state.results = [...state.results, ...back].sort((a, b) => b.score - a.score);
    state.results.forEach((r, i) => { r.rank = i + 1; });
  } else if (clearIdentification) {
    for (const r of rows) r.identification = null;
  }
  renderGrid();
}

function markLeaving(ids) {
  const set = new Set(ids);
  for (const b of document.querySelectorAll(".cell")) {
    if (set.has(state.results[+b.dataset.i].id)) b.classList.add("leaving");
  }
}

function apply(ids, identification, written = ids) {
  if ($("#identified").value === "no") {
    state.results = state.results.filter((r) => !ids.has(r.id));
    state.results.forEach((r, i) => { r.rank = i + 1; });
    state.cutoff = -1;
  } else if (identification) {
    for (const r of state.results) if (written.has(r.id)) r.identification = identification;
  }
  state.selection = new Set();
  state.cursor = Math.min(state.cursor, state.results.length - 1);
  renderGrid();
  if (state.panel && ids.has(state.panel)) closePanel();
}

$("#accept").addEventListener("click", () => confirmRows(selected()));
$("#reject").addEventListener("click", () => rejectRows(selected()));
$("#clear").addEventListener("click", () => { state.selection = new Set(); renderGrid(); });

// ------------------------------------------------------------------- panel --
// The recording around the segment: the detector's events over the spectrogram, its
// frame score under it, people's regions and the models' predictions as bars.
async function openPanel(i) {
  const r = state.results[i];
  if (!r) return;
  state.cursor = i;
  renderGrid();
  const d = await api(`api/segment/${r.id}`);
  state.panel = r.id;
  $("#body").classList.add("withPanel");
  $("#panel").hidden = false;
  $("#panelTitle").innerHTML = d.identification
    ? `${esc(commonName(d.identification.scientific_name))} <span class="scientific">${esc(d.identification.scientific_name)}</span>`
    : "Unidentified";

  const v = d.view, span = v.end - v.start;
  const top = Math.min(F_MAX, (d.sample_rate || 48000) / 2);
  const W = 900, H = 260, STRIP = 46, total = H + STRIP;
  $("#viewImage").src = `view/${d.segment.task}.png?project=${state.project}&start=${v.start}&end=${v.end}&w=${W}`;
  const X = (t) => (100 * (t - v.start)) / span;
  const Y = (f) => (100 * H * (1 - Math.min(f, top) / top)) / total;
  const marks = [];
  for (const g of d.regions) {
    marks.push(`<span class="bar human" title="${esc(commonName(g.species))} · ${esc(g.by || "")}" style="left:${X(g.start)}%;width:${X(g.end) - X(g.start)}%"></span>`);
  }
  for (const p of d.predictions) {
    marks.push(`<span class="bar model" title="${esc(p.model || "model")}: ${esc(commonName(p.species))} ${p.score != null ? p.score.toFixed(2) : ""}" style="left:${X(p.start)}%;width:${X(p.end) - X(p.start)}%"></span>`);
  }
  for (const e of d.events) {
    const cur = e.id === d.segment.id ? " current" : "";
    marks.push(`<button type="button" class="ev${cur}" data-id="${e.id}" title="event ${seconds(e.start)}–${seconds(e.end)} · ${khz(e.fmin)}–${khz(e.fmax)} kHz · ${e.strength.toFixed(1)} dB over background"
      style="left:${X(e.start)}%;width:${X(e.end) - X(e.start)}%;top:${Y(e.fmax)}%;height:${Y(e.fmin) - Y(e.fmax)}%"></button>`);
  }
  if (d.segment.kind !== "event") {
    marks.push(`<span class="seg" style="left:${X(d.segment.start)}%;width:${X(d.segment.end) - X(d.segment.start)}%;height:${(100 * H) / total}%"></span>`);
  }
  $("#viewMarks").innerHTML = marks.join("");
  for (const b of document.querySelectorAll("#viewMarks .ev")) {
    b.addEventListener("click", () => goToSegment(b.dataset.id));
  }
  const det = d.detector || {};
  $("#viewCaption").innerHTML = `<div class="legend">
      <span><i style="background:var(--event)"></i>detected event</span>
      <span><i style="background:var(--leaf)"></i>identified by a person</span>
      <span><i style="background:#f0a24b"></i>model prediction</span>
      <span><i style="background:#5fd3f3;height:2px"></i>detector score (lines: ${det.low_db ?? "?"} and ${det.high_db ?? "?"} dB)</span></div>
    ${seconds(v.start)}–${seconds(v.end)} of ${seconds(d.duration)} · 0–${khz(top)} kHz`;

  const seg = d.segment;
  const date = (d.file || "").match(/(\d{8})T(\d{6})/);
  const facts = [
    ["Segment", `${seg.kind} · ${seconds(seg.start)}–${seconds(seg.end)}`
      + (seg.fmin != null ? ` · ${khz(seg.fmin)}–${khz(seg.fmax)} kHz` : "")],
    ["Detector", seg.strength != null ? `${seg.strength.toFixed(1)} dB over the background` : "—"],
    ["Recorder", (d.file || "").split("/").slice(-3, -2)[0] || "—"],
    ["Recorded", date ? `${date[1].slice(0, 4)}-${date[1].slice(4, 6)}-${date[1].slice(6)} ${date[2].slice(0, 2)}:${date[2].slice(2, 4)}` : "—"],
    ["File", (d.file || "").split("/").slice(-2).join("/")],
  ];
  if (d.identification) {
    facts.unshift(["Identified by", d.identification.by || "—"], ["When", (d.identification.at || "").slice(0, 16).replace("T", " ")]);
  }
  $("#panelData").innerHTML = facts.map(([k, val]) => `<dt>${k}</dt><dd>${esc(val)}</dd>`).join("");
  $("#panelTop").innerHTML = d.birdnet_top.length
    ? `<h3>BirdNET on this segment</h3><ol class="topList">${d.birdnet_top.map((t) => {
        const [sci, common] = t.label.split("_");
        return `<li><span><i class="scientific">${esc(sci)}</i> ${esc(common || "")}</span><span class="s">${t.score.toFixed(3)}</span></li>`;
      }).join("")}</ol>` : "";
  $("#panelLink").innerHTML = `<a href="${d.label_studio}" target="_blank" rel="noopener">Open the clip in Label Studio</a>`;
  $("#panelConfirm").textContent = state.taxon ? `Confirm as ${displayName(state.taxon)}` : "Confirm";
  $("#panelConfirm").disabled = $("#panelReject").disabled = !state.taxon;
}

/** An event of the panel may not be in the grid: it is added at the end. */
async function goToSegment(id) {
  let i = state.results.findIndex((r) => r.id === id);
  if (i < 0) {
    const d = await api(`api/segment/${id}`);
    const cur = state.results.find((r) => r.id === state.panel) || {};
    state.results.push({ rank: state.results.length + 1, id, kind: d.segment.kind, task: d.segment.task,
      start: d.segment.start, end: d.segment.end, fmin: d.segment.fmin, fmax: d.segment.fmax, score: 0,
      file: d.file, duration: d.duration, sr: d.sample_rate || cur.sr, identification: d.identification });
    i = state.results.length - 1;
  }
  await openPanel(i);
  play(i);
}

function closePanel() {
  state.panel = null;
  $("#panel").hidden = true;
  $("#body").classList.remove("withPanel");
}
$("#panelClose").addEventListener("click", closePanel);
$("#panelConfirm").addEventListener("click", () => {
  const r = state.results.find((x) => x.id === state.panel);
  if (r) confirmRows([r]);
});
$("#panelReject").addEventListener("click", () => {
  const r = state.results.find((x) => x.id === state.panel);
  if (r) rejectRows([r]);
});

// ---------------------------------------------------------------- keyboard --
function columns() {
  return Math.max(1, getComputedStyle($("#grid")).gridTemplateColumns.split(" ").length);
}

document.addEventListener("keydown", (ev) => {
  if ($("#app").hidden) return;
  const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName) && ev.target.type !== "radio";
  if (typing || ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const n = state.results.length;
  if (!n) return;
  const wasArmed = state.armed;
  state.armed = false;
  if (wasArmed && ev.key !== "Enter") renderGrid();
  const fromGrid = ev.target === document.body || $("#grid").contains(ev.target)
    || ev.target.type === "radio";
  const move = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns(), ArrowUp: -columns() }[ev.key];

  if (move !== undefined) {
    ev.preventDefault();
    const before = state.cursor;
    state.cursor = Math.max(0, Math.min(n - 1, state.cursor + move));
    if (ev.shiftKey) selectRange(before, state.cursor);
    renderGrid();
    document.querySelector(`.cell[data-i="${state.cursor}"]`)?.scrollIntoView({ block: "nearest" });
    if (state.panel) openPanel(state.cursor);
    if ($("#autoplay").checked && state.cursor !== before) play(state.cursor);
    return;
  }
  switch (ev.key.toLowerCase()) {
    case " ":
      if (!fromGrid) break;
      ev.preventDefault(); toggle(state.cursor); renderGrid(); break;
    case "p":
      if (state.playing === state.results[state.cursor]?.id) stop(); else play(state.cursor);
      break;
    case "a": if (fromGrid) confirmRows(selected()); break;
    case "r": if (fromGrid) rejectRows(selected()); break;
    case "z": openPanel(state.cursor); break;
    case "l": state.cutoff = state.cursor; renderGrid(); break;
    case "enter":
      if (!fromGrid || state.cutoff < 0) break;
      ev.preventDefault();
      if (wasArmed) confirmRows(state.results.slice(0, state.cutoff + 1));
      else { state.armed = true; renderGrid(); }
      break;
    case "escape":
      if (state.panel) closePanel();
      else { stop(); state.selection = new Set(); state.cutoff = -1; renderGrid(); }
      break;
  }
});

start().catch(() => showLogin());
