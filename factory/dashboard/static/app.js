(() => {
  "use strict";

  const state = {
    window: "24h",
    queueFilter: "all",
    exportFilter: "all",
    logSource: "active",
    logLines: [],
    logLabel: "Active Job",
    logSearch: "",
    autoScroll: true,
    paused: false,
    snapshot: null,
    es: null,
    fallbackTimer: null,
  };

  const MAX_LOG_LINES = 500;
  const CHART_CONFIG = {
    gpu_pct: { color: "#10b981", fill: "rgba(16,185,129,0.22)", unit: "%", maxFixed: 100, fmt: (v) => `${v.toFixed(0)}%` },
    vram_used_mib: { color: "#38bdf8", fill: "rgba(56,189,248,0.22)", unit: "MiB", fmt: (v) => `${Math.round(v).toLocaleString()} MiB` },
    power_w: { color: "#f59e0b", fill: "rgba(245,158,11,0.20)", unit: "W", fmt: (v) => `${Math.round(v)} W` },
    cu_balance: { color: "#a78bfa", fill: "rgba(167,139,250,0.20)", unit: "CU", fmt: (v) => `${v.toFixed(2)} CU` },
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function fmtHours(h) {
    if (h === null || h === undefined || Number.isNaN(Number(h))) return "—";
    const num = Number(h);
    if (num === 0) return "0.0h";
    if (num < 1) return `${Math.round(num * 60)}m`;
    return `${num.toFixed(1)}h`;
  }

  function fmtTimeShort(iso) {
    if (!iso) return "—";
    const s = String(iso);
    const m = s.match(/(\d{4}-\d{2}-\d{2})[T\s](\d{2}:\d{2})/);
    if (!m) return s.slice(0, 16);
    if (s.endsWith("Z")) {
      const d = new Date(s);
      if (!Number.isNaN(d.getTime())) {
        const hh = String(d.getHours()).padStart(2, "0");
        const mm = String(d.getMinutes()).padStart(2, "0");
        const mo = String(d.getMonth() + 1).padStart(2, "0");
        const dy = String(d.getDate()).padStart(2, "0");
        return `${mo}-${dy} ${hh}:${mm}`;
      }
    }
    return `${m[1].slice(5)} ${m[2]}`;
  }

  function projectChipClass(proj) {
    const p = String(proj || "").toLowerCase();
    if (p.includes("clip")) return "chip-violet";
    if (p.includes("crunch")) return "chip-amber";
    if (p.includes("quant")) return "chip-sky";
    if (p.includes("meta")) return "chip-emerald";
    return "chip-muted";
  }

  function statusChipClass(status) {
    const s = String(status || "").toLowerCase();
    if (s === "running") return "chip-sky";
    if (s === "done") return "chip-emerald";
    if (s === "pending") return "chip-amber";
    if (s === "failed") return "chip-rose";
    return "chip-standby";
  }

  function tierBadgeClass(hw) {
    const s = String(hw || "").toUpperCase();
    if (s.includes("H100")) return "tier-h100";
    if (s.includes("A100")) return "tier-a100";
    if (s.includes("CPU")) return "tier-cpu";
    return "tier-g4";
  }

  function setSseState(mode, label) {
    const pill = $("sse-pill");
    pill.classList.remove("live", "err");
    if (mode === "live") pill.classList.add("live");
    if (mode === "err") pill.classList.add("err");
    $("sse-label").textContent = label;
  }

  function renderHeader(snap) {
    $("factory-root-label").textContent = snap.meta.factory_root;
    const w1 = (snap.workers || []).find((w) => w.name === "worker_1") || (snap.workers || [])[0];
    const wPill = $("worker-pill");
    if (w1) {
      wPill.textContent = `Worker 1: ${w1.alive ? "UP" : "DOWN"} (PID ${w1.pid ?? "?"})`;
      wPill.className = `pill ${w1.alive ? "pill-ok" : "pill-bad"}`;
    } else {
      wPill.textContent = "Worker 1: none";
      wPill.className = "pill";
    }

    const wd = snap.watchdog || {};
    const wdPill = $("watchdog-pill");
    if (wd.status === "NO_LOG") {
      wdPill.textContent = "Watchdog: no log";
      wdPill.className = "pill";
    } else {
      const age = wd.age_min !== null && wd.age_min !== undefined ? `${Math.round(wd.age_min)}m ago` : "";
      wdPill.textContent = `Watchdog: ${wd.status}${age ? " · " + age : ""}`;
      if (wd.stale) wdPill.className = "pill pill-warn";
      else if (wd.ok) wdPill.className = "pill pill-ok";
      else wdPill.className = "pill pill-warn";
    }

    $("last-updated").textContent = `Updated ${fmtTimeShort(snap.meta.generated_at)}`;
  }

  function renderCompute(snap) {
    const slot = $("gpu-sessions-slot");
    const sessions = snap.sessions || [];
    if (!sessions.length) {
      slot.innerHTML = `
        <article class="card">
          <div class="card-head">
            <div class="head-left">
              <span class="tier-badge tier-g4">GPU</span>
              <div>
                <h2 class="card-title">No Active GPU Session</h2>
                <div class="card-sub">0.00 CU/hr idle</div>
              </div>
            </div>
            <span class="status-chip chip-standby">IDLE</span>
          </div>
          <p class="muted" style="margin:auto 0 0">Worker will auto-provision G4 / A100 / H100 when pending jobs exist.</p>
        </article>`;
    } else {
      slot.innerHTML = sessions.map((s) => {
        const gpuPct = s.gpu_pct !== null && s.gpu_pct !== undefined ? Number(s.gpu_pct) : 0;
        const vUsed = s.vram_used_mib !== null && s.vram_used_mib !== undefined ? Number(s.vram_used_mib) : 0;
        const vTot = s.vram_total_mib !== null && s.vram_total_mib !== undefined ? Number(s.vram_total_mib) : (s.default_vram_gb || 96) * 1024;
        const vPct = vTot > 0 ? Math.min(100, (vUsed / vTot) * 100) : 0;
        const power = s.power_w !== null && s.power_w !== undefined ? `${Math.round(s.power_w)} W` : "—";
        const hostCpu = s.cpu_pct !== null && s.cpu_pct !== undefined ? `${Math.round(s.cpu_pct)}%` : "—";
        const ram = s.default_ram_gb ? `${s.default_ram_gb.toFixed(0)} GiB` : "—";
        const rate = s.cu_rate ? `${Number(s.cu_rate).toFixed(2)} CU/h` : "—";
        return `
          <article class="card">
            <div class="card-head">
              <div class="head-left">
                <span class="tier-badge ${tierBadgeClass(s.hardware)}">${esc(s.hardware)}</span>
                <div>
                  <h2 class="card-title">${esc(s.name)}</h2>
                  <div class="card-sub mono" title="${esc(s.endpoint)}">${esc(s.endpoint)}</div>
                </div>
              </div>
              <span class="status-chip chip-emerald">ACTIVE · ${esc(rate)}</span>
            </div>
            <div class="meter-block">
              <div class="meter-head"><span>GPU Utilization</span><span class="mono"><strong>${gpuPct.toFixed(0)}%</strong></span></div>
              <div class="bar-track"><div class="bar-fill bar-emerald" style="width:${gpuPct}%"></div></div>
            </div>
            <div class="meter-block">
              <div class="meter-head"><span>VRAM</span><span class="mono"><strong>${Math.round(vUsed).toLocaleString()}</strong> / ${Math.round(vTot).toLocaleString()} MiB (${vPct.toFixed(1)}%)</span></div>
              <div class="bar-track"><div class="bar-fill bar-sky" style="width:${vPct}%"></div></div>
            </div>
            <div class="mini-stats-row">
              <div class="mini-stat"><span class="stat-label">Power</span><span class="stat-val mono accent-amber">${esc(power)}</span></div>
              <div class="mini-stat"><span class="stat-label">Host CPU</span><span class="stat-val mono">${esc(hostCpu)}</span></div>
              <div class="mini-stat"><span class="stat-label">VM RAM</span><span class="stat-val mono">${esc(ram)}</span></div>
            </div>
          </article>`;
      }).join("");
    }

    // CPU Sidecar card
    const cpu = snap.cpu_sidecar || {};
    $("cpu-session-name").textContent = cpu.session_name || "cpu_highram_sidecar";
    const chip = $("cpu-status-chip");
    if (cpu.active) {
      chip.textContent = "ACTIVE";
      chip.className = "status-chip chip-violet";
    } else {
      chip.textContent = "STANDBY";
      chip.className = "status-chip chip-standby";
    }
    $("cpu-cores").textContent = `${cpu.cpus ?? 8}`;
    $("cpu-ram").textContent = `${Number(cpu.ram_gb ?? 51).toFixed(1)} GiB`;
    $("cpu-rate").textContent = `+${Number(cpu.cu_rate ?? 0.26).toFixed(2)} CU/hr`;
    $("cpu-last-job").textContent = cpu.active
      ? `Running on ${cpu.endpoint || "High-RAM CPU"}`
      : cpu.last_job
        ? `Last sidecar: ${cpu.last_job}`
        : "Concurrent slot ready alongside G4";
    $("cpu-log-btn").disabled = !cpu.log_available;

    // CU Gauge card
    const cu = snap.cu || {};
    const arcLen = 276.46; // approximate pi * 88
    const bal = cu.balance !== null && cu.balance !== undefined ? Number(cu.balance) : null;
    const refMax = Math.max(2500, bal || 0, cu.ledger_cap || 1700);
    const ratio = bal !== null ? Math.max(0.03, Math.min(1, bal / refMax)) : 0;
    const fill = $("cu-gauge-fill");
    fill.setAttribute("stroke-dasharray", arcLen.toFixed(2));
    fill.setAttribute("stroke-dashoffset", (arcLen * (1 - ratio)).toFixed(2));
    fill.style.stroke = bal !== null && bal < 300 ? "#f43f5e" : bal !== null && bal < 700 ? "#f59e0b" : "#10b981";

    $("cu-balance-text").textContent = bal !== null ? bal.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : "—";
    $("cu-rate-text").textContent = cu.rate !== null && cu.rate !== undefined ? `${Number(cu.rate).toFixed(2)} CU/hr burn` : "0.00 CU/hr";
    $("cu-assignments-chip").textContent = `${cu.active_assignments ?? 0} active`;
    $("cu-source-label").textContent = cu.source === "wsl_live" ? "Live WSL colab usage" : "From watchdog.log cache";
    $("cu-ledger-text").textContent = `${Number(cu.ledger_used || 0).toFixed(1)} / ${Number(cu.ledger_cap || 1700).toFixed(0)} CU`;
    $("cu-ledger-bar").style.width = `${Math.min(100, Number(cu.ledger_pct || 0))}%`;
    $("cu-sessions-text").textContent = `${cu.session_records || 0} sessions logged`;
    $("cu-runway-text").textContent = cu.runway_h ? `Runway: ~${cu.runway_h.toFixed(0)}h` : "Runway: ∞";
  }

  function renderActiveJobs(snap) {
    const sec = $("active-jobs-section");
    const active = snap.active_jobs || [];
    if (!active.length) {
      const c = (snap.queue && snap.queue.counts) || {};
      sec.innerHTML = `
        <article class="card idle-hero">
          <div>
            <h2 class="card-title" style="font-size:16px">Factory Idle — No Active Training Job</h2>
            <p class="muted" style="margin:4px 0 0">Pending: ${c.pending || 0} · Completed: ${c.done || 0} · Failed: ${c.failed || 0}</p>
          </div>
          <span class="status-chip chip-standby">IDLE</span>
        </article>`;
      return;
    }

    sec.innerHTML = active.map((job) => {
      const p = job.progress || {};
      const pct = Math.max(0, Math.min(100, Number(p.percent || 0)));
      const subBadges = (p.sub_details || []).map((d) => `<span class="metric-chip"><strong>${esc(d)}</strong></span>`).join("");
      const paceVal = p.rate_per_hr
        ? `${p.rate_per_hr >= 10 ? Math.round(p.rate_per_hr).toLocaleString() : p.rate_per_hr.toFixed(1)} ${esc(p.unit || "")}/hr`
        : p.cell_current && p.cell_total
          ? `Cell ${p.cell_current}/${p.cell_total}`
          : "—";
      const capStr = p.phase_cap_h
        ? `${p.phase_cap_h}h phase / ${p.job_cap_h || job.max_hours}h max`
        : `${p.job_cap_h || job.max_hours}h max`;
      const alertHtml = p.recent_error
        ? `<div class="hero-alert">
             <span>⚠ Recent log error: ${esc(p.recent_error)}</span>
             <button type="button" class="link-btn" data-jump-log="${esc(job.log_source)}">Inspect Log</button>
           </div>`
        : "";
      return `
        <article class="card hero-card">
          <div class="hero-top">
            <div>
              <div class="hero-title-row">
                <span class="status-chip ${projectChipClass(job.project)}">${esc(job.project)}</span>
                <h2 class="hero-job-name">${esc(job.name)}</h2>
                <span class="status-chip chip-emerald">${esc(job.gpu)} · w${esc(job.worker_id ?? 1)}</span>
                <span class="status-chip chip-muted">prio ${esc(job.priority)} · retry ${esc(job.retries)}/${esc(job.max_retries)}</span>
              </div>
              <div class="hero-phase">${esc(p.phase || "Running")}</div>
            </div>
            <div style="text-align:right">
              <div class="hero-pct">${pct.toFixed(1)}%</div>
              <button type="button" class="link-btn" data-jump-log="${esc(job.log_source)}">Tail Job Log →</button>
            </div>
          </div>

          <div class="hero-progress-wrap">
            <div class="hero-progress-meta">
              <span class="mono"><strong>${esc(p.label || `${pct.toFixed(1)}%`)}</strong></span>
              <span class="hero-subdetails">${subBadges}</span>
            </div>
            <div class="bar-track bar-lg">
              <div class="bar-fill bar-animated" style="width:${pct}%"></div>
            </div>
          </div>

          <div class="hero-kpis">
            <div class="kpi-tile">
              <span class="stat-label">Elapsed Worked</span>
              <div class="kpi-val accent-sky">${fmtHours(p.total_elapsed_h)}</div>
              <div class="kpi-sub">Current attempt: ${fmtHours(p.attempt_elapsed_h)} · ~${Number(job.est_cu || 0).toFixed(1)} CU</div>
            </div>
            <div class="kpi-tile">
              <span class="stat-label">Estimated Left (ETA)</span>
              <div class="kpi-val accent-emerald">${p.eta_h !== null && p.eta_h !== undefined ? fmtHours(p.eta_h) : "—"}</div>
              <div class="kpi-sub">${esc(p.eta_note || "Computing rate…")}</div>
            </div>
            <div class="kpi-tile">
              <span class="stat-label">Live Pace</span>
              <div class="kpi-val">${paceVal}</div>
              <div class="kpi-sub">${p.rate_eta_h ? `Full target ETA: ~${fmtHours(p.rate_eta_h)}` : esc(p.cell_name || "Active execution")}</div>
            </div>
            <div class="kpi-tile">
              <span class="stat-label">Configured Cap</span>
              <div class="kpi-val accent-amber">${esc(capStr)}</div>
              <div class="kpi-sub">${p.cap_remaining_h !== null && p.cap_remaining_h !== undefined ? `${fmtHours(p.cap_remaining_h)} cap headroom` : "No cap set"}</div>
            </div>
          </div>
          ${alertHtml}
        </article>`;
    }).join("");
  }

  function renderChart(key, series) {
    const cfg = CHART_CONFIG[key];
    const mount = $(`chart-${key}`);
    const valEl = $(`val-${key}`);
    const statsEl = $(`stats-${key}`);
    if (!mount || !series) return;

    const pts = series.points || [];
    if (series.current !== null && series.current !== undefined) {
      valEl.textContent = cfg.fmt(Number(series.current));
      statsEl.textContent = `min ${cfg.fmt(Number(series.min))} · avg ${cfg.fmt(Number(series.avg))} · max ${cfg.fmt(Number(series.max))}`;
    } else {
      valEl.textContent = "—";
      statsEl.textContent = "No samples in window";
    }

    if (pts.length < 2) {
      mount.innerHTML = `<div class="muted" style="display:grid;place-items:center;height:100%;font-size:12px">Waiting for ≥2 samples…</div>`;
      return;
    }

    const W = 600, H = 152;
    const padL = 48, padR = 12, padT = 10, padB = 24;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const vals = pts.map((p) => Number(p.v));
    let minV = Math.min(...vals);
    let maxV = Math.max(...vals);
    if (cfg.maxFixed !== undefined) {
      minV = 0;
      maxV = Math.max(cfg.maxFixed, maxV);
    } else if (Math.abs(maxV - minV) < 1e-6) {
      minV = Math.max(0, minV * 0.9 - 1);
      maxV = maxV * 1.1 + 1;
    } else {
      const span = maxV - minV;
      minV = Math.max(0, minV - span * 0.08);
      maxV = maxV + span * 0.08;
    }

    const xOf = (i) => padL + (i / (pts.length - 1)) * pw;
    const yOf = (v) => padT + ph - ((v - minV) / (maxV - minV || 1)) * ph;

    const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(Number(p.v)).toFixed(1)}`).join(" ");
    const areaD = `${pathD} L${xOf(pts.length - 1).toFixed(1)},${(padT + ph).toFixed(1)} L${xOf(0).toFixed(1)},${(padT + ph).toFixed(1)} Z`;

    const gridYs = [0, 0.5, 1].map((t) => {
      const gy = padT + ph - t * ph;
      const gv = minV + t * (maxV - minV);
      const glabel = key === "cu_balance" ? gv.toFixed(0) : key === "vram_used_mib" ? `${(gv / 1024).toFixed(0)}G` : gv.toFixed(0);
      return `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="rgba(108,126,153,0.18)" stroke-dasharray="3 4"/>
              <text x="${padL - 6}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" fill="#6c7e99" font-size="10" font-family="var(--mono)">${glabel}</text>`;
    }).join("");

    const firstTs = String(pts[0].ts || "").slice(5, 16);
    const lastTs = String(pts[pts.length - 1].ts || "").slice(5, 16);
    const gradId = `grad-${key}`;
    const lastX = xOf(pts.length - 1).toFixed(1);
    const lastY = yOf(vals[vals.length - 1]).toFixed(1);

    mount.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" class="chart-svg" preserveAspectRatio="none">
        <defs>
          <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${cfg.color}" stop-opacity="0.28"/>
            <stop offset="100%" stop-color="${cfg.color}" stop-opacity="0.01"/>
          </linearGradient>
        </defs>
        ${gridYs}
        <path d="${areaD}" fill="url(#${gradId})"/>
        <path d="${pathD}" fill="none" stroke="${cfg.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
        <circle cx="${lastX}" cy="${lastY}" r="3.4" fill="${cfg.color}" stroke="#090d16" stroke-width="1.5"/>
        <text x="${padL}" y="${H - 6}" fill="#6c7e99" font-size="10" font-family="var(--mono)">${esc(firstTs)}</text>
        <text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="#6c7e99" font-size="10" font-family="var(--mono)">${esc(lastTs)}</text>
        <line class="crosshair" x1="0" y1="${padT}" x2="0" y2="${padT + ph}" stroke="rgba(232,238,248,0.35)" stroke-dasharray="2 3" visibility="hidden"/>
        <circle class="hover-dot" cx="0" cy="0" r="4.5" fill="${cfg.color}" stroke="#fff" stroke-width="1.5" visibility="hidden"/>
        <rect class="hover-zone" x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair"/>
      </svg>`;

    const svg = mount.querySelector("svg");
    const zone = mount.querySelector(".hover-zone");
    const cross = mount.querySelector(".crosshair");
    const dot = mount.querySelector(".hover-dot");
    const tip = $("chart-tooltip");

    zone.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (relX - padL) / pw));
      const idx = Math.round(frac * (pts.length - 1));
      const pt = pts[idx];
      const cx = xOf(idx);
      const cy = yOf(Number(pt.v));
      cross.setAttribute("x1", cx.toFixed(1));
      cross.setAttribute("x2", cx.toFixed(1));
      cross.setAttribute("visibility", "visible");
      dot.setAttribute("cx", cx.toFixed(1));
      dot.setAttribute("cy", cy.toFixed(1));
      dot.setAttribute("visibility", "visible");
      tip.hidden = false;
      tip.textContent = `${pt.ts} · ${cfg.fmt(Number(pt.v))}`;
      tip.style.left = `${Math.min(window.innerWidth - 200, ev.clientX + 12)}px`;
      tip.style.top = `${Math.max(10, ev.clientY - 34)}px`;
    });

    zone.addEventListener("mouseleave", () => {
      cross.setAttribute("visibility", "hidden");
      dot.setAttribute("visibility", "hidden");
      tip.hidden = true;
    });
  }

  function renderTelemetry(snap) {
    const t = snap.telemetry || {};
    $("telemetry-meta").textContent = `(watchdog.log · ${t.sample_count || 0} samples · ${t.window || state.window})`;
    ["gpu_pct", "vram_used_mib", "power_w", "cu_balance"].forEach((k) => renderChart(k, t[k]));
  }

  function renderQueue(snap) {
    const q = snap.queue || { counts: {}, jobs: [] };
    const counts = q.counts || {};
    const filters = [
      { id: "all", label: `All (${q.total || 0})` },
      { id: "running", label: `Running (${counts.running || 0})` },
      { id: "pending", label: `Pending (${counts.pending || 0})` },
      { id: "done", label: `Done (${counts.done || 0})` },
      { id: "failed", label: `Failed (${counts.failed || 0})` },
    ];
    $("queue-filters").innerHTML = filters
      .map((f) => `<button type="button" class="filter-btn ${state.queueFilter === f.id ? "active" : ""}" data-qfilter="${f.id}">${esc(f.label)}</button>`)
      .join("");

    const rows = (q.jobs || []).filter((j) => state.queueFilter === "all" || j.status === state.queueFilter);
    const tbody = $("queue-tbody");
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted empty-cell">No jobs match "${esc(state.queueFilter)}".</td></tr>`;
      return;
    }
    tbody.innerHTML = rows.map((j) => `
      <tr>
        <td class="mono muted">#${j.id}</td>
        <td>
          <div class="job-name-cell">${esc(j.name)}</div>
          <div class="job-proj-sub">${esc(j.project)} · p${j.priority}</div>
        </td>
        <td><span class="status-chip ${statusChipClass(j.status)}">${esc(j.status)}</span></td>
        <td class="mono">${esc(j.gpu)}</td>
        <td class="mono">${j.elapsed_h ? fmtHours(j.elapsed_h) : "—"}</td>
        <td class="mono">${Number(j.cu_estimate || 0).toFixed(2)}</td>
        <td class="mono muted">${j.retries}/${j.max_retries}</td>
        <td><button type="button" class="link-btn" data-jump-log="${esc(j.log_source)}">Log</button></td>
      </tr>`).join("");
  }

  function renderMilestones(snap) {
    const items = snap.milestones || [];
    $("milestone-count").textContent = `${items.length} events`;
    const list = $("milestone-list");
    if (!items.length) {
      list.innerHTML = `<div class="muted empty-cell">No milestones yet.</div>`;
      return;
    }
    list.innerHTML = items.map((m) => `
      <div class="milestone-item">
        <span class="ms-badge ms-${esc(m.kind || "daemon")}">${esc(m.badge || "EVT")}</span>
        <div>
          <div class="ms-title">
            <span>${esc(m.title)}</span>
            <span class="ms-ts">${esc(fmtTimeShort(m.ts))}</span>
          </div>
          <div class="ms-detail">${esc(m.detail)}</div>
        </div>
      </div>`).join("");
  }

  function renderExports(snap) {
    const exps = snap.exports || [];
    $("exports-count").textContent = `${exps.length}`;
    const projects = ["all", ...Array.from(new Set(exps.map((e) => e.project))).sort()];
    $("export-filters").innerHTML = projects
      .map((p) => `<button type="button" class="filter-btn ${state.exportFilter === p ? "active" : ""}" data-efilter="${esc(p)}">${p === "all" ? "All Projects" : esc(p)}</button>`)
      .join("");

    const filtered = exps.filter((e) => state.exportFilter === "all" || e.project === state.exportFilter);
    const grid = $("exports-grid");
    if (!filtered.length) {
      grid.innerHTML = `<article class="card"><p class="muted">No completed exports in this filter.</p></article>`;
      return;
    }

    grid.innerHTML = filtered.map((e) => {
      const zipsHtml = (e.zips || []).length
        ? (e.zips || []).map((z) => `
            <div class="zip-pill" title="${esc(z.name)}">
              <span class="zip-name">${esc(z.name)}</span>
              <span class="zip-meta ${z.valid ? "" : "zip-bad"}">${esc(z.size_human)} · ${z.valid ? z.entry_count + " files ✓" : "BAD ZIP"}</span>
            </div>`).join("")
        : `<div class="muted small">No archive found in outputs/${esc(e.name)}/</div>`;
      const chipsHtml = (e.metrics || []).map((m) => `<span class="metric-chip"><span>${esc(m.label)}</span><strong>${esc(m.value)}</strong></span>`).join("");
      const sumHtml = e.summary_line ? `<div class="export-summary" title="${esc(e.summary_line)}">${esc(e.summary_line)}</div>` : "";
      return `
        <article class="card export-card">
          <div class="export-head">
            <h3 class="export-name">${esc(e.name)}</h3>
            <span class="status-chip ${projectChipClass(e.project)}">${esc(e.project)}</span>
          </div>
          <div class="export-meta mono">
            <span>${esc(fmtTimeShort(e.finished_at))}</span>
            <span>${fmtHours(e.runtime_h)}</span>
            <span>${Number(e.cu_spent || 0).toFixed(2)} CU</span>
            <span>${esc(e.gpu)}</span>
          </div>
          <div class="zip-list">${zipsHtml}</div>
          ${chipsHtml ? `<div class="metric-chips">${chipsHtml}</div>` : ""}
          ${sumHtml}
          <div class="export-foot">
            <span class="muted">${e.all_zips_valid ? "Verified ZIP" : e.zip_count ? "Check archive" : "Completed"}</span>
            <button type="button" class="link-btn" data-jump-log="${esc(e.log_source)}">Inspect Log</button>
          </div>
        </article>`;
    }).join("");
  }

  function syncLogSources(snap) {
    const sel = $("log-select");
    const sources = (snap.log_sources || []).filter((s) => s.group === "jobs");
    const curVal = state.logSource.startsWith("job:") ? state.logSource : "";
    const sig = sources.map((s) => s.id).join(",");
    if (sel.dataset.sig !== sig) {
      sel.dataset.sig = sig;
      sel.innerHTML = `<option value="">Historical job logs…</option>` +
        sources.map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join("");
    }
    sel.value = curVal;

    document.querySelectorAll("#log-tabs .filter-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.log === state.logSource);
    });
  }

  function classifyLogLine(line) {
    if (line.includes("[Tier-2 Extract+Omni]") || line.includes("[CU Progress]")) return "ln-prog";
    if (line.includes("Executing cell") || line.includes("[Stage ")) return "ln-cell";
    if (/\b(Traceback|RuntimeError|AssertionError|BAD |FAILED)\b/.test(line)) return "ln-err";
    if (/\b(WARN|WARNING|retry|RETRY|timeout)\b/i.test(line)) return "ln-warn";
    if (/\b(OK |DONE|Export|Complete|Verified)\b/.test(line)) return "ln-ok";
    return "";
  }

  function renderLogs() {
    const viewer = $("log-viewer");
    const needle = state.logSearch.trim().toLowerCase();
    const lines = needle
      ? state.logLines.filter((ln) => ln.toLowerCase().includes(needle))
      : state.logLines;

    $("log-source-label").textContent = state.logLabel;
    $("log-line-count").textContent = needle
      ? `${lines.length} / ${state.logLines.length} lines`
      : `${state.logLines.length} lines`;

    if (!lines.length) {
      viewer.textContent = needle ? "No log lines match filter." : "No log output available yet.";
      return;
    }

    const frag = document.createDocumentFragment();
    for (const ln of lines) {
      const span = document.createElement("span");
      const cls = classifyLogLine(ln);
      span.className = cls ? `log-line ${cls}` : "log-line";
      span.textContent = ln + "\n";
      frag.appendChild(span);
    }
    viewer.textContent = "";
    viewer.appendChild(frag);
    if (state.autoScroll && !state.paused) {
      viewer.scrollTop = viewer.scrollHeight;
    }
  }

  function applySnapshot(snap) {
    state.snapshot = snap;
    renderHeader(snap);
    renderCompute(snap);
    renderActiveJobs(snap);
    renderTelemetry(snap);
    renderQueue(snap);
    renderMilestones(snap);
    renderExports(snap);
    syncLogSources(snap);
    document.body.dataset.hydrated = "true";
  }

  async function fetchSnapshotNow() {
    try {
      const res = await fetch(`/api/snapshot?window=${encodeURIComponent(state.window)}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const snap = await res.json();
      applySnapshot(snap);
    } catch (err) {
      setSseState("err", "FETCH ERR");
    }
  }

  async function fetchLogsNow(source) {
    try {
      const res = await fetch(`/api/logs?source=${encodeURIComponent(source)}&tail=220`, { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      state.logLabel = data.label || source;
      state.logLines = data.lines || [];
      renderLogs();
    } catch (_) {
      /* SSE will populate or retry */
    }
  }

  function connectSse() {
    if (state.es) {
      state.es.close();
      state.es = null;
    }
    const url = `/api/stream?log=${encodeURIComponent(state.logSource)}&window=${encodeURIComponent(state.window)}`;
    setSseState("", "CONNECTING");
    const es = new EventSource(url);
    state.es = es;

    es.onopen = () => setSseState("live", "LIVE · 2.5s");
    es.onerror = () => setSseState("err", "RECONNECTING");

    es.addEventListener("snapshot", (ev) => {
      if (state.paused) return;
      try {
        applySnapshot(JSON.parse(ev.data));
        setSseState("live", "LIVE · 2.5s");
      } catch (_) {}
    });

    es.addEventListener("log_init", (ev) => {
      if (state.paused) return;
      try {
        const data = JSON.parse(ev.data);
        state.logLabel = data.label || state.logSource;
        state.logLines = (data.lines || []).slice(-MAX_LOG_LINES);
        renderLogs();
      } catch (_) {}
    });

    es.addEventListener("log_append", (ev) => {
      if (state.paused) return;
      try {
        const data = JSON.parse(ev.data);
        state.logLabel = data.label || state.logSource;
        const added = data.lines || [];
        if (added.length) {
          state.logLines = state.logLines.concat(added).slice(-MAX_LOG_LINES);
          renderLogs();
        }
      } catch (_) {}
    });
  }

  function switchLogSource(source, scrollIntoView = false) {
    if (!source) return;
    state.logSource = source;
    if (state.snapshot) syncLogSources(state.snapshot);
    fetchLogsNow(source);
    connectSse();
    if (scrollIntoView) {
      $("log-viewer").scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function bindEvents() {
    document.querySelectorAll(".seg-btn[data-window]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.window = btn.dataset.window;
        document.querySelectorAll(".seg-btn[data-window]").forEach((b) => b.classList.toggle("active", b === btn));
        fetchSnapshotNow();
        connectSse();
      });
    });

    $("refresh-btn").addEventListener("click", () => {
      fetchSnapshotNow();
      fetchLogsNow(state.logSource);
    });

    $("cpu-log-btn").addEventListener("click", () => switchLogSource("cpu_sidecar", true));

    document.querySelectorAll("#log-tabs .filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchLogSource(btn.dataset.log));
    });

    $("log-select").addEventListener("change", (ev) => {
      if (ev.target.value) switchLogSource(ev.target.value);
    });

    $("log-search").addEventListener("input", (ev) => {
      state.logSearch = ev.target.value || "";
      renderLogs();
    });

    $("autoscroll-btn").addEventListener("click", (ev) => {
      state.autoScroll = !state.autoScroll;
      ev.currentTarget.classList.toggle("active", state.autoScroll);
      if (state.autoScroll) {
        const v = $("log-viewer");
        v.scrollTop = v.scrollHeight;
      }
    });

    $("pause-btn").addEventListener("click", (ev) => {
      state.paused = !state.paused;
      ev.currentTarget.classList.toggle("active", state.paused);
      ev.currentTarget.textContent = state.paused ? "Paused" : "Pause";
    });

    $("copy-btn").addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      try {
        await navigator.clipboard.writeText(state.logLines.join("\n"));
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy"; }, 1200);
      } catch (_) {
        btn.textContent = "Failed";
        setTimeout(() => { btn.textContent = "Copy"; }, 1200);
      }
    });

    const viewer = $("log-viewer");
    viewer.addEventListener("scroll", () => {
      const nearBottom = viewer.scrollHeight - viewer.scrollTop - viewer.clientHeight < 40;
      if (!nearBottom && state.autoScroll) {
        state.autoScroll = false;
        $("autoscroll-btn").classList.remove("active");
      } else if (nearBottom && !state.autoScroll) {
        state.autoScroll = true;
        $("autoscroll-btn").classList.add("active");
      }
    });

    document.body.addEventListener("click", (ev) => {
      const qBtn = ev.target.closest("[data-qfilter]");
      if (qBtn) {
        state.queueFilter = qBtn.dataset.qfilter;
        if (state.snapshot) renderQueue(state.snapshot);
        return;
      }
      const eBtn = ev.target.closest("[data-efilter]");
      if (eBtn) {
        state.exportFilter = eBtn.dataset.efilter;
        if (state.snapshot) renderExports(state.snapshot);
        return;
      }
      const jBtn = ev.target.closest("[data-jump-log]");
      if (jBtn) {
        switchLogSource(jBtn.dataset.jumpLog, true);
      }
    });
  }

  bindEvents();
  fetchSnapshotNow();
  connectSse();
})();
