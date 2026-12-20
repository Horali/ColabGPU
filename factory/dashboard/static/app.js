"use strict";
const $ = (selector) => document.querySelector(selector);
const esc = (value) =>
  String(value ?? "—")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const fmt = (n, digits = 1) =>
  n == null
    ? "—"
    : n.toLocaleString("en-US", { maximumFractionDigits: digits });
const hours = (n) =>
  n == null ? "—" : n < 1 ? Math.round(n * 60) + "m" : fmt(n) + "h";
const date = (t) =>
  t
    ? new Date(t).toLocaleString("en-GB", {
        day: "numeric",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "—";
const paths = {
  gpu: "M2 5h20v13H2z M5 18v2h9v-2 M7 8a3.5 3.5 0 1 0 .01 0 M16 8a3.5 3.5 0 1 0 .01 0",
  cpu: "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  log: "M4 5l7 7-7 7m9 0h7",
  check: "M4 12l5 5L20 6",
  clock: "M12 3a9 9 0 1 0 .01 0 M12 7v5l3 2",
};
const icon = (name) =>
  `<svg aria-hidden="true" viewBox="0 0 24 24"><path d="${paths[name]}"/></svg>`;
let data,
  range = "6h",
  filter = "All",
  sortKey = "",
  direction = 1,
  selected;
const view = () =>
  ["jobs", "logs"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "overview";
function navigate() {
  document
    .querySelectorAll("section")
    .forEach((s) => (s.hidden = s.id !== view()));
  document
    .querySelectorAll("nav a")
    .forEach((a) => a.classList.toggle("on", a.hash === "#" + view()));
  $("#tip").hidden = true;
  if (data) render();
}
window.onhashchange = navigate;
navigate();

function meter(label, value, pct) {
  return `<div class="meter">${label} <b>${value}</b><i><em style="width:${Math.max(0, Math.min(100, pct || 0))}%"></em></i></div>`;
}
function card(s, j, cpu = false) {
  const p = j?.progress || {},
    hw = cpu
      ? `${s.cpus} vCPU · ${fmt(s.ram_gb)} GiB`
      : `${esc(s.hardware)} · ${fmt(s.default_vram_gb)} GB`;
  const uploading = p.source === "upload";
  const capped = p.source === "time" || p.eta_note?.startsWith("to ");
  const stage = (
    j && p.source === "time"
      ? p.phase + " · Time used"
      : p.phase || "Waiting for a job"
  )
    .replace(/Remote CPU Training · pid \d+/, "Model training")
    .replace("Remote CPU Training", "Training")
    .replace("Uploading Bundle to Colab", "Uploading bundle");
  const label = uploading
    ? p.unit === "chunks"
      ? `${p.current} / ${p.total} chunks`
      : "Waiting for upload data"
    : p.source === "time"
      ? `${fmt(p.total)}h time limit`
      : (p.label || "").replace(/\s*\([\d.]+%\)$/, "");
  const stats = cpu
    ? meter("Load · 1m", fmt(s.load1, 2) + " / " + s.cpus, s.cpu_pct) +
      meter(
        "RAM",
        fmt(s.ram_used_gb) + " / " + fmt(s.ram_gb) + " GiB",
        s.ram_pct,
      )
    : meter("GPU", fmt(s.gpu_pct) + "% · " + fmt(s.power_w) + " W", s.gpu_pct) +
      meter(
        "VRAM",
        fmt(s.vram_used_mib == null ? null : s.vram_used_mib / 1024) +
          " / " +
          fmt(s.vram_total_mib == null ? null : s.vram_total_mib / 1024) +
          " GiB",
        (100 * s.vram_used_mib) / s.vram_total_mib,
      );
  return `<article class="panel">
    <div class="row"><strong class="hardware">${icon(cpu ? "cpu" : "gpu")}${hw}</strong>
    <span>${esc(s.session_name || s.name)}</span><button class="link" ${cpu && !j ? "disabled" : ""} data-log="${esc(j?.log_source || "active")}">${icon("log")} Logs</button></div>
    <h3>${esc(j?.name || "Idle")}</h3><div class="row phase">${esc(stage)}<b>${p.percent == null || (uploading && p.unit !== "chunks") ? "—" : fmt(p.percent) + "%"}</b></div>
    <i><em style="width:${uploading && p.unit !== "chunks" ? 0 : Math.min(100, p.percent || 0)}%"></em></i>
    <div class="row timing"><span>${esc(label)}</span>${icon("clock")} ${hours(p.total_elapsed_h)} elapsed <span>·</span> ${hours(p.eta_h)} ${capped ? "to cap" : uploading ? "to upload" : "left"}</div>
    <div class="note">${p.detached ? "Remote kernel active · Log stream detached, auto-resuming" : p.recent_error ? "Check the latest log" : ""}</div>
    <footer>${stats}<div>${fmt(s.cu_rate, 2)} CU/hr</div></footer>
  </article>`;
}
function overview() {
  const jobs = data.active_jobs.filter((j) => j.kind !== "cpu_sidecar");
  const cards = data.sessions.map((s) => {
    const worker = Number(s.name.match(/_w(\d+)$/)?.[1]);
    const index = jobs.findIndex((j) => j.worker_id === worker);
    return card(s, jobs.splice(index < 0 ? 0 : index, 1)[0]);
  });
  for (const cpu of data.cpu_sidecars) {
    const job = data.active_jobs.find(
      (j) => j.kind === "cpu_sidecar" && j.id === cpu.session_name,
    );
    cards.push(card(cpu, job, true));
  }
  $("#cards").innerHTML = cards.join("") || "No active sessions";
  $("#finished").innerHTML =
    data.exports
      .slice(0, 4)
      .map(
        (e) => `<button data-job="${esc(e.name)}">
    <span>${icon("check")}${esc(e.project)}</span><b>${esc(e.name)}</b>${hours(e.runtime_h)} · ${fmt(e.cu_spent, 2)} CU</button>`,
      )
      .join("") || "No completed jobs";
  charts();
}

let chartKey;
function charts() {
  const key = range + JSON.stringify(data.telemetry);
  if (key === chartKey) return;
  chartKey = key;
  $("#tip").hidden = true;
  document
    .querySelectorAll("#ranges button")
    .forEach((b) => b.classList.toggle("on", b.textContent === range));
  const t = data.telemetry;
  const end = Math.max(
    ...[t.cu_balance, t.gpu_pct].map((a) =>
      Date.parse(a.points.at(-1)?.ts || 0),
    ),
  );
  const start = range === "All" ? 0 : end - parseInt(range) * 3600000;
  function chart(title, series, percent) {
    const rows = series.map(([key, label, unit]) => {
      const pts = t[key].points
        .map((p) => [Date.parse(p.ts), p.v])
        .filter(([ts]) => ts >= start);
      const values = pts.map((p) => p[1]);
      const min = percent ? 0 : Math.floor(Math.min(...values)),
        max = percent ? 100 : Math.max(min + 1, Math.ceil(Math.max(...values)));
      return { label, unit, pts, min, max };
    });
    const first = Math.min(...rows.map((r) => r.pts[0]?.[0] ?? Infinity));
    if (!isFinite(first))
      return `<div class="panel plot">${title} · No samples</div>`;
    const span = Math.max(end - first, 1);
    const x = (ts) => 48 + (490 * (ts - first)) / span;
    const y = (r, v) => 116 - (100 * (v - r.min)) / (r.max - r.min);
    const tick = (ts) => new Date(ts).toTimeString().slice(0, 5);
    const grid = [0, 0.5, 1]
      .map(
        (f) =>
          `<path class="grid" d="M48 ${16 + 100 * f}h490"/>` +
          rows
            .map((r, i) =>
              !r.pts.length || (percent && i)
                ? ""
                : `<text x="${i ? 546 : 39}" y="${20 + 100 * f}" text-anchor="${i ? "start" : "end"}">${fmt(r.max - f * (r.max - r.min))}${percent ? "%" : ""}</text>`,
            )
            .join(""),
      )
      .join("");
    const times = [0, 0.25, 0.5, 0.75, 1]
      .map(
        (f) =>
          `<text x="${48 + 490 * f}" y="139" text-anchor="middle">${tick(first + f * span)}</text>`,
      )
      .join("");
    const lines = rows
      .map(
        (r, i) =>
          `<polyline class="s${i}" points="${r.pts.map(([ts, v]) => x(ts) + "," + y(r, v)).join(" ")}"/>`,
      )
      .join("");
    const legend = rows
      .map(
        (r, i) =>
          `<span class="key s${i}">${r.label} <b>${fmt(r.pts.at(-1)?.[1], 2)}${r.unit}</b></span>`,
      )
      .join("");
    return `<div class="panel plot"><div class="row"><strong>${title}</strong>${legend}</div><svg viewBox="0 0 590 146" role="img" aria-label="${title}">${grid + times + lines}</svg></div>`;
  }
  $("#charts").innerHTML =
    chart(
      "Utilization",
      [
        ["gpu_pct", "GPU", "%"],
        ["vram_pct", "VRAM", "%"],
      ],
      true,
    ) +
    chart(
      "Compute units",
      [
        ["cu_balance", "Balance", ""],
        ["cu_rate", "Burn", "/hr"],
      ],
      false,
    );
  document.querySelectorAll(".plot svg").forEach((svg, i) => {
    const keys = i ? ["cu_balance", "cu_rate"] : ["gpu_pct", "vram_pct"];
    const pts = keys.map((k) =>
      t[k].points.filter((p) => Date.parse(p.ts) >= start),
    );
    const first = Math.min(...pts.map((a) => Date.parse(a[0]?.ts) || Infinity));
    svg.onpointermove = (e) => {
      const rect = svg.getBoundingClientRect(),
        ts =
          first +
          ((((e.clientX - rect.left) * 590) / rect.width - 48) / 490) *
            (end - first);
      const [a, b] = pts.map((arr) =>
        arr.reduce(
          (best, p) =>
            !best ||
            Math.abs(Date.parse(p.ts) - ts) < Math.abs(Date.parse(best.ts) - ts)
              ? p
              : best,
          null,
        ),
      );
      const tip = $("#tip");
      tip.textContent =
        (a || b).ts +
        "  ·  " +
        (i
          ? `${fmt(a?.v, 2)} CU · ${fmt(b?.v, 2)} CU/hr`
          : `GPU ${fmt(a?.v)}% · VRAM ${fmt(b?.v)}%`);
      tip.hidden = false;
      tip.style.left =
        Math.max(
          4,
          Math.min(innerWidth - tip.offsetWidth - 6, e.clientX + 10),
        ) + "px";
      tip.style.top = e.clientY - 45 + "px";
    };
    svg.onpointerleave = () => ($("#tip").hidden = true);
  });
}
$("#ranges").onclick = (e) => {
  if (e.target.matches("button")) {
    range = e.target.textContent;
    charts();
  }
};

const columns = {
  name: "Job",
  project: "Project",
  gpu: "Compute",
  status: "Status",
  elapsed_h: "Duration",
  cu_estimate: "CU cost",
  finished_at: "Finished",
};
function table() {
  const rows = data.queue.jobs.filter(
    (j) =>
      (filter === "All" || j.status === filter.toLowerCase()) &&
      (j.name + " " + j.project)
        .toLowerCase()
        .includes($("#query").value.toLowerCase()),
  );
  if (sortKey)
    rows.sort(
      (a, b) =>
        direction *
        (typeof a[sortKey] === "number"
          ? a[sortKey] - b[sortKey]
          : String(a[sortKey] ?? "").localeCompare(
              String(b[sortKey] ?? ""),
              "en",
              { numeric: true },
            )),
    );
  $("#filters").innerHTML = ["All", "Running", "Pending", "Done", "Failed"]
    .map((f) => `<button class="${filter === f ? "on" : ""}">${f}</button>`)
    .join("");
  $("thead").innerHTML =
    "<tr>" +
    Object.entries(columns)
      .map(
        ([k, v]) =>
          `<th><button data-sort="${k}">${v}${k === sortKey ? (direction === 1 ? " ↑" : " ↓") : ""}</button></th>`,
      )
      .join("") +
    "</tr>";
  $("tbody").innerHTML =
    rows
      .map(
        (
          j,
        ) => `<tr data-job="${esc(j.name)}"><td><button>${esc(j.name)}</button></td><td>${esc(j.project)}</td>
    <td>${esc(j.gpu)}</td><td><span class="state ${esc(j.status)}">${esc(j.status)}</span></td>
    <td>${hours(j.elapsed_h)}</td><td>${fmt(j.cu_estimate, 2)}</td><td>${date(j.finished_at)}</td></tr>`,
      )
      .join("") || '<tr><td colspan="7">No matching jobs</td></tr>';
}
$("#query").oninput = table;
$("#filters").onclick = (e) => {
  if (e.target.matches("button")) {
    filter = e.target.textContent;
    table();
  }
};
function inspect(name) {
  const j = data.queue.jobs.find((j) => j.name === name);
  if (!j) return;
  const ex = data.exports.find((e) => e.name === name);
  const line = (k, v) =>
    `<div class="row field">${esc(k)}<b>${esc(v)}</b></div>`;
  $("#detail").innerHTML =
    `${esc(j.project)}<h2>${esc(name)}</h2>${line("Status", j.status)}${line("Duration", hours(j.elapsed_h))}
    ${line(ex ? "CU spent" : "Estimated CU", fmt(ex?.cu_spent ?? j.cu_estimate, 2))}
    <h3>Exports</h3>${ex?.zips.map((z) => line(z.name, (z.valid ? "Verified" : "Invalid") + " · " + z.size_human)).join("") || "No ZIP files"}
    ${ex?.metrics.length ? "<h3>Metrics</h3>" + ex.metrics.map((m) => line(m.label, m.value)).join("") : ""}
    <button data-log="${esc(j.log_source)}">View log →</button>`;
  $("dialog").showModal();
}
document.onclick = (e) => {
  const b = e.target.closest("[data-job],[data-sort],[data-log]");
  if (!b) return;
  const { job, sort, log } = b.dataset;
  if (job) inspect(job);
  if (sort) {
    direction = sort === sortKey ? -direction : 1;
    sortKey = sort;
    table();
  }
  if (log) {
    $("dialog").close();
    $("#source").value = log;
    switchSource();
    location.hash = "logs";
  }
};

let paused = false,
  gpuLines = [],
  gpuFile = "",
  lines = [],
  filename = "",
  request = 0;
function showLines() {
  const output = $("#console"),
    query = $("#search").value.toLowerCase();
  const matches = lines.filter((l) => l.toLowerCase().includes(query));
  $("#filename").textContent = filename + "   ·   " + matches.length + " lines";
  const html =
    matches
      .map((l) => {
        const milestone =
          /Tier-2 Extract|Executing cell|\[fit\]|\[status\]|split \d|trial \d|export|\[done\]/i.test(
            l,
          );
        return `<div class="${milestone ? "highlight" : ""}">${esc(l)}</div>`;
      })
      .join("") || "No matching lines";
  if (output.innerHTML !== html) output.innerHTML = html;
  if ($("#follow").checked) output.scrollTop = output.scrollHeight;
}
async function logs() {
  if (paused || view() !== "logs") return;
  const source = $("#source").value,
    seq = ++request;
  if (source === "active") {
    lines = gpuLines;
    filename = gpuFile;
  } else {
    try {
      const response = await fetch(
        "/api/logs?source=" + encodeURIComponent(source),
      );
      if (!response.ok) throw Error();
      const result = await response.json();
      if (seq !== request || paused) return;
      lines = result.lines;
      filename = result.path_name || result.label;
    } catch {
      if (seq !== request) return;
      lines = [];
      filename = "Log unavailable";
    }
  }
  showLines();
}
function switchSource() {
  paused = false;
  $("#pause").textContent = "Pause";
  $("#follow").checked = true;
  $("#search").value = "";
  lines = [];
  filename = "";
  showLines();
  logs();
}
$("#source").onchange = switchSource;
$("#pause").onclick = () => {
  paused = !paused;
  $("#pause").textContent = paused ? "Resume" : "Pause";
  if (!paused) logs();
};
$("#follow").onchange = $("#search").oninput = showLines;
function render() {
  const c = data.cu,
    workers = data.workers;
  $("#summary").innerHTML =
    `<strong>${data.sessions.length} GPU + ${data.cpu_sidecars.length} CPU</strong>
    <span>Balance <b>${fmt(c.balance, 2)} CU</b></span><span>Burn <b>${fmt(c.rate, 2)} CU/hr</b></span>
    <span>Ledger <b>${fmt(c.ledger_used)} / ${fmt(c.ledger_cap)} CU</b></span>
    ${workers.map((w) => `<span class="state ${w.alive ? "running" : "failed"}">${esc(w.label)} ${w.alive ? "online" : "offline"}</span>`).join("")}`;
  const sources = {
    active: "Active GPU Job",
    ...Object.fromEntries(
      data.cpu_sidecars
        .filter((cpu) => cpu.job_name)
        .map((cpu) => [cpu.log_source, "CPU / " + cpu.job_name]),
    ),
    watchdog: "Watchdog",
    worker_1: "Worker 1",
  };
  const options =
    Object.entries(sources)
      .map(([id, label]) => `<option value="${esc(id)}">${esc(label)}</option>`)
      .join("") +
    '<optgroup label="Job history">' +
    data.log_sources
      .filter((s) => s.group === "jobs" && !Object.hasOwn(sources, s.id))
      .map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`)
      .join("") +
    "</optgroup>";
  if (options !== selected) {
    const old = $("#source").value;
    $("#source").innerHTML = options;
    if (old && data.log_sources.some((s) => s.id === old))
      $("#source").value = old;
    selected = options;
  }
  if (view() === "overview") overview();
  if (view() === "jobs") table();
  if (view() === "logs") logs();
}
const stream = new EventSource("/api/stream?window=all");
stream.addEventListener("snapshot", (e) => {
  data = JSON.parse(e.data);
  $("#live").textContent = "Live";
  $("#live").className = "online";
  render();
  document.body.dataset.hydrated = "true";
});
for (const type of ["log_init", "log_append"])
  stream.addEventListener(type, (e) => {
    const payload = JSON.parse(e.data);
    gpuFile = payload.path_name || payload.label;
    gpuLines = (
      type === "log_init" ? payload.lines : gpuLines.concat(payload.lines)
    ).slice(-500);
    if ($("#source").value === "active") logs();
  });
stream.onerror = () => {
  $("#live").className = "";
  $("#live").textContent = "Reconnecting";
};
