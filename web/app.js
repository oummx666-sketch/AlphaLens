/* AlphaLens 原生轻量单页前端（SSE 流式 Agent 交互 + 多期财务看板 + 拖拽上传入库 + Trace 监控） */

const state = {
  sessionId: null,
  streaming: false,
  metricsData: [],
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* 轻量安全 Markdown 渲染（支持标题、表格、加粗、行内代码与列表） */
function renderMarkdown(md) {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  let html = "";
  let inList = false;
  let i = 0;

  const inlineFmt = (s) =>
    escHtml(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  while (i < lines.length) {
    const line = lines[i];
    // 识别 Markdown 表格
    if (
      line.trim().startsWith("|") &&
      i + 1 < lines.length &&
      /^\|[\s:\-|]+\|$/.test(lines[i + 1].trim())
    ) {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      const parseRow = (r) =>
        r
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseRow(line);
      html += "<table><thead><tr>" + headers.map((h) => `<th>${inlineFmt(h)}</th>`).join("") + "</tr></thead><tbody>";
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        const cols = parseRow(lines[i]);
        html += "<tr>" + cols.map((c) => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
        i++;
      }
      html += "</tbody></table>";
      continue;
    }

    if (/^###\s+/.test(line)) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h3>${inlineFmt(line.replace(/^###\s+/, ""))}</h3>`;
    } else if (/^##\s+/.test(line)) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h2>${inlineFmt(line.replace(/^##\s+/, ""))}</h2>`;
    } else if (/^[-*]\s+/.test(line.trim())) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inlineFmt(line.trim().replace(/^[-*]\s+/, ""))}</li>`;
    } else if (/^\d+\.\s+/.test(line.trim())) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inlineFmt(line.trim())}</li>`;
    } else if (line.trim() === "") {
      if (inList) { html += "</ul>"; inList = false; }
    } else if (line.trim().startsWith(">")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<p style="color:#94a3b8;border-left:3px solid #38bdf8;padding-left:10px;">${inlineFmt(
        line.trim().replace(/^>\s?/, "")
      )}</p>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<p>${inlineFmt(line)}</p>`;
    }
    i++;
  }
  if (inList) html += "</ul>";
  return html;
}

/* ---------- 导航切换 ---------- */
function switchTab(tabName) {
  $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "board") loadBoard();
  if (tabName === "docs") loadDocuments();
  if (tabName === "traces") loadTraces();
}

/* ---------- 健康检查与会话列表 ---------- */
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    $("#healthDot").className = "status-dot ok";
    $("#healthText").textContent = `服务在线 · ${data.documents} 份文档 / ${data.qdrant_points} 向量`;
    $("#runtimeInfo").textContent = `${data.llm_model} | ${data.embedding_provider}:${data.embedding_model}`;
  } catch (e) {
    $("#healthDot").className = "status-dot err";
    $("#healthText").textContent = "后端离线";
  }
}

async function loadSessions() {
  try {
    const res = await fetch("/api/sessions?limit=30");
    const data = await res.json();
    const list = $("#sessionList");
    list.innerHTML = "";
    for (const s of data.sessions || []) {
      const div = document.createElement("div");
      div.className = "session-item" + (s.session_id === state.sessionId ? " active" : "");
      div.textContent = s.title || s.session_id;
      div.title = `${s.session_id} (${s.updated_at})`;
      div.onclick = () => openSession(s.session_id);
      list.appendChild(div);
    }
  } catch (e) {
    console.error("loadSessions error", e);
  }
}

async function openSession(sessionId) {
  state.sessionId = sessionId;
  switchTab("chat");
  loadSessions();
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`);
  if (!res.ok) return;
  const data = await res.json();
  const box = $("#chatMessages");
  box.innerHTML = "";
  for (const m of data.messages || []) {
    if (m.role === "user") {
      appendUserBubble(m.content);
    } else if (m.role === "assistant") {
      const card = createAssistantCard();
      if (m.tool_calls && m.tool_calls.length) {
        card.traceSummary.textContent = `Agent 工具轨迹（${m.tool_calls.length} 步）`;
        card.traceBox.classList.remove("hidden");
        for (const s of m.tool_calls) {
          appendStepRow(card.traceSteps, s);
        }
      }
      card.answerEl.innerHTML = renderMarkdown(m.content);
      renderSources(card.sourcesEl, m.sources || []);
    }
  }
  box.scrollTop = box.scrollHeight;
}

function appendUserBubble(text) {
  const box = $("#chatMessages");
  const welcome = box.querySelector(".welcome-card");
  if (welcome) welcome.remove();
  const row = document.createElement("div");
  row.className = "msg-row";
  row.innerHTML = `<div class="msg-user">${escHtml(text)}</div>`;
  box.appendChild(row);
  box.scrollTop = box.scrollHeight;
}

function createAssistantCard() {
  const box = $("#chatMessages");
  const row = document.createElement("div");
  row.className = "msg-row";
  row.innerHTML = `
    <div class="msg-assistant">
      <details class="trace-box hidden" open>
        <summary>Agent 正在规划工具调用...</summary>
        <div class="trace-steps"></div>
      </details>
      <div class="answer-body"><span style="color:#94a3b8;">正在检索与思考...</span></div>
      <div class="sources-box hidden"></div>
      <div class="msg-meta"></div>
    </div>
  `;
  box.appendChild(row);
  box.scrollTop = box.scrollHeight;
  return {
    row,
    traceBox: row.querySelector(".trace-box"),
    traceSummary: row.querySelector(".trace-box summary"),
    traceSteps: row.querySelector(".trace-steps"),
    answerEl: row.querySelector(".answer-body"),
    sourcesEl: row.querySelector(".sources-box"),
    metaEl: row.querySelector(".msg-meta"),
  };
}

function appendStepRow(container, step) {
  const div = document.createElement("div");
  div.className = "step-item";
  const okPill = step.ok === false
    ? `<span class="pill pill-red">ERR</span>`
    : `<span class="pill pill-green">OK</span>`;
  const argsText = typeof step.arguments === "string" ? step.arguments : JSON.stringify(step.arguments || {});
  const ms = step.latency_ms != null ? `${Math.round(step.latency_ms)}ms` : "...";
  div.innerHTML = `<span class="pill pill-blue">Step ${step.step}</span> ${okPill} <strong>${escHtml(step.tool_name)}</strong> <span style="color:#94a3b8;">(${ms})</span> <span>${escHtml(argsText.slice(0, 180))}</span>`;
  container.appendChild(div);
}

function renderSources(el, sources) {
  if (!sources || !sources.length) return;
  el.classList.remove("hidden");
  el.innerHTML = sources
    .slice(0, 8)
    .map(
      (s) =>
        `<span class="source-chip" title="${escHtml(s.preview || "")}">${escHtml(s.source)} · 第${s.page}页 (${escHtml(s.chunk_type)})</span>`
    )
    .join("");
}

/* ---------- SSE 流式问答 ---------- */
async function sendQuestion(question) {
  if (!question.trim() || state.streaming) return;
  state.streaming = true;
  $("#sendBtn").disabled = true;

  appendUserBubble(question);
  const card = createAssistantCard();
  let answerBuf = "";
  let stepCount = 0;

  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        session_id: state.sessionId,
        domain: $("#domainSelect").value,
        mode: $("#modeSelect").value,
      }),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const handleEvent = (evName, payload) => {
      if (evName === "trace_start") {
        state.sessionId = payload.session_id;
        card.traceBox.classList.remove("hidden");
        card.traceSummary.textContent = `Trace ${payload.trace_id} · 规划执行中...`;
      } else if (evName === "query_rewritten") {
        card.traceBox.classList.remove("hidden");
        const rw = document.createElement("div");
        rw.className = "step-item";
        rw.innerHTML = `<span class="pill pill-amber">Query改写</span> <span>${escHtml(payload.rewritten)}</span>`;
        card.traceSteps.appendChild(rw);
      } else if (evName === "tool_start") {
        card.traceBox.classList.remove("hidden");
        stepCount++;
        const pending = document.createElement("div");
        pending.className = "step-item";
        pending.dataset.pendingTool = `${payload.step}_${payload.tool_name}`;
        pending.innerHTML = `<span class="pill pill-blue">Step ${payload.step}</span> <span class="pill pill-amber">RUN</span> <strong>${escHtml(payload.tool_name)}</strong> <span>${escHtml(JSON.stringify(payload.arguments || {}).slice(0, 180))}</span>`;
        card.traceSteps.appendChild(pending);
      } else if (evName === "tool_end") {
        const pending = card.traceSteps.querySelector(
          `[data-pending-tool="${payload.step}_${payload.tool_name}"]`
        );
        if (pending) pending.remove();
        appendStepRow(card.traceSteps, {
          step: payload.step,
          tool_name: payload.tool_name,
          ok: payload.ok,
          latency_ms: payload.latency_ms,
          arguments: payload.result_preview,
        });
        card.traceSummary.textContent = `Agent 工具轨迹（已执行 ${stepCount} 次调用）`;
      } else if (evName === "token_reset") {
        answerBuf = "";
        card.answerEl.innerHTML = "";
      } else if (evName === "token") {
        answerBuf += payload.delta || "";
        card.answerEl.innerHTML = renderMarkdown(answerBuf);
      } else if (evName === "done") {
        const res = payload.result || {};
        if (res.answer && answerBuf !== res.answer) {
          answerBuf = res.answer;
          card.answerEl.innerHTML = renderMarkdown(res.answer);
        }
        card.traceSummary.textContent = `Agent 执行完成 · ${(res.tool_steps || []).length} 次工具调用`;
        if ((res.tool_steps || []).length === 0 && card.traceSteps.children.length === 0) {
          card.traceBox.classList.add("hidden");
        }
        renderSources(card.sourcesEl, res.sources || []);
        const u = res.usage || {};
        const ttftText = res.ttft_ms ? `<span>首字 TTFT: ${Math.round(res.ttft_ms)}ms</span>` : "";
        card.metaEl.innerHTML = `
          <span>Trace: ${escHtml(res.trace_id)}</span>
          ${ttftText}
          <span>总耗时: ${Math.round(res.latency_ms || 0)}ms</span>
          <span>Tokens: ${u.total_tokens || 0} (in ${u.prompt_tokens || 0} / out ${u.completion_tokens || 0})</span>
        `;
      } else if (evName === "error") {
        card.answerEl.innerHTML = `<p style="color:#f87171;">请求失败：${escHtml(payload.message || "未知错误")}</p>`;
      }
      $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const block of parts) {
        let evName = "message";
        let dataLine = "";
        for (const l of block.split("\n")) {
          if (l.startsWith("event:")) evName = l.slice(6).trim();
          else if (l.startsWith("data:")) dataLine += l.slice(5).trim();
        }
        if (dataLine) {
          try {
            handleEvent(evName, JSON.parse(dataLine));
          } catch (e) {
            console.warn("SSE parse error", e);
          }
        }
      }
    }
    loadSessions();
  } catch (err) {
    card.answerEl.innerHTML = `<p style="color:#f87171;">连接异常：${escHtml(err.message)}</p>`;
  } finally {
    state.streaming = false;
    $("#sendBtn").disabled = false;
  }
}

/* ---------- 多期财务对比看板 ---------- */
const METRIC_LABELS = {
  revenue_yi: "营业收入（亿元）",
  net_profit_yi: "归母净利润（亿元）",
  net_margin_pct: "净利率（%）",
  deducted_profit_yi: "扣非净利润（亿元）",
  cashflow_yi: "经营现金流（亿元）",
  total_assets_yi: "总资产（亿元）",
  roe: "报告期 ROE（%）",
  eps: "基本每股收益（元）",
};

async function loadBoard() {
  const periodSel = $("#periodFilter");
  const activePeriod = periodSel.value || "";
  const url = activePeriod ? `/api/finance/metrics?period=${encodeURIComponent(activePeriod)}` : "/api/finance/metrics";
  const res = await fetch(url);
  const data = await res.json();

  if (periodSel.options.length === 0) {
    const optAll = new Option("全部报告期", "ALL");
    periodSel.add(optAll);
    for (const p of data.periods || []) {
      periodSel.add(new Option(p, p));
    }
    if ((data.periods || []).includes("2026Q3")) {
      periodSel.value = "2026Q3";
      return loadBoard();
    }
  }

  state.metricsData = data.items || [];
  renderBarChart();
  renderMetricsTable();
}

function renderBarChart() {
  const key = $("#metricSelect").value;
  const label = METRIC_LABELS[key] || key;
  const valid = state.metricsData.filter((d) => d[key] !== null && d[key] !== undefined);
  const excluded = state.metricsData.filter((d) => d[key] === null || d[key] === undefined);

  valid.sort((a, b) => Number(b[key]) - Number(a[key]));
  $("#chartTitle").textContent = `${label} · 排行`;
  $("#chartNote").textContent = `有效样本 ${valid.length} / ${state.metricsData.length}`;

  const box = $("#barChartContainer");
  if (!valid.length) {
    box.innerHTML = `<div class="badge-muted">当前筛选条件下暂无可用数值</div>`;
    return;
  }

  const values = valid.map((d) => Number(d[key]));
  const minVal = Math.min(0, ...values);
  const maxVal = Math.max(0, ...values);
  const span = maxVal - minVal || 1;
  const zeroPct = ((-minVal) / span) * 100;

  box.innerHTML = valid
    .map((d) => {
      const v = Number(d[key]);
      const isNeg = v < 0;
      const wPct = (Math.abs(v) / span) * 100;
      const leftPct = isNeg ? zeroPct - wPct : zeroPct;
      return `
        <div class="bar-row">
          <div class="bar-label" title="${escHtml(d.company_name)} ${escHtml(d.period)}">${escHtml(d.company_name)} <span style="color:#64748b;font-size:11px;">${escHtml(d.period)}</span></div>
          <div class="bar-track">
            <div class="bar-zero" style="left:${zeroPct.toFixed(2)}%"></div>
            <div class="bar-fill ${isNeg ? "neg" : "pos"}" style="left:${leftPct.toFixed(2)}%;width:${Math.max(wPct, 1).toFixed(2)}%"></div>
          </div>
          <div class="bar-val ${isNeg ? "neg" : "pos"}">${v.toFixed(2)}</div>
        </div>
      `;
    })
    .join("");

  if (excluded.length) {
    box.innerHTML += `<div class="excluded-note">已排除 NULL 未披露样本（${excluded.length} 条）：${excluded
      .map((x) => `${escHtml(x.company_name)}(${escHtml(x.period)})`)
      .join("、")}</div>`;
  }
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined) return `<span style="color:#64748b;">—</span>`;
  const n = Number(v);
  const cls = n < 0 ? "val-neg" : "";
  return `<span class="${cls}">${n.toFixed(digits)}</span>`;
}

function renderMetricsTable() {
  const tbody = $("#metricsTable tbody");
  tbody.innerHTML = state.metricsData
    .map(
      (d) => `
      <tr>
        <td>${escHtml(d.stock_code)}</td>
        <td><strong>${escHtml(d.company_name)}</strong></td>
        <td><span class="pill pill-blue">${escHtml(d.period)}</span></td>
        <td class="num">${fmtNum(d.revenue_yi)}</td>
        <td class="num">${fmtNum(d.net_profit_yi)}</td>
        <td class="num">${fmtNum(d.net_margin_pct)}</td>
        <td class="num">${fmtNum(d.deducted_profit_yi)}</td>
        <td class="num">${fmtNum(d.cashflow_yi)}</td>
        <td class="num">${fmtNum(d.total_assets_yi)}</td>
        <td class="num">${fmtNum(d.roe)}</td>
        <td class="num">${fmtNum(d.eps, 4)}</td>
        <td><span class="pill pill-green">${escHtml(d.extraction_source)}</span></td>
      </tr>
    `
    )
    .join("");
}

/* ---------- 文档知识库与上传入库 ---------- */
async function loadDocuments() {
  const res = await fetch("/api/documents");
  const data = await res.json();
  $("#docSummaryBadge").textContent = `共 ${data.total} 份已索引文档`;
  const tbody = $("#docsTable tbody");
  tbody.innerHTML = (data.documents || [])
    .map((d) => {
      const m = d.metadata || {};
      return `
        <tr>
          <td><strong>${escHtml(m.doc_label || d.file_name)}</strong><div style="font-size:11px;color:#64748b;">${escHtml(d.file_name)}</div></td>
          <td><span class="pill pill-blue">${escHtml(d.domain)}</span></td>
          <td>${escHtml(m.stock_code || "—")}</td>
          <td>${escHtml(m.period || "—")}</td>
          <td class="num">${d.total_pages}</td>
          <td class="num">${d.chunk_count}</td>
          <td style="font-family:var(--font-mono);font-size:11px;color:#94a3b8;">${escHtml((d.sha256 || "").slice(0, 12))}</td>
          <td style="font-size:11.5px;color:#94a3b8;">${escHtml((d.updated_at || "").replace("T", " "))}</td>
        </tr>
      `;
    })
    .join("");
}

async function handleFileUpload(file) {
  if (!file) return;
  const out = $("#uploadResult");
  out.classList.remove("hidden");
  out.textContent = `正在解析与增量入库：${file.name}（若为大年报可能需要数十秒）...`;

  const fd = new FormData();
  fd.append("file", file);
  fd.append("domain", $("#uploadDomain").value);
  fd.append("force", $("#uploadForce").checked ? "true" : "false");

  try {
    const res = await fetch("/api/documents/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      out.textContent = `入库失败：${data.detail || res.status}`;
      return;
    }
    out.textContent =
      `状态: ${data.status.toUpperCase()} | 文件: ${data.file_name}\n` +
      `页数: ${data.total_pages} | 总块: ${data.total_chunks} | 可检索块: ${data.searchable_chunks} | 耗时: ${Math.round(data.elapsed_ms)}ms\n` +
      `元数据: ${JSON.stringify(data.metadata)}`;
    loadDocuments();
    loadHealth();
  } catch (err) {
    out.textContent = `上传异常：${err.message}`;
  }
}

/* ---------- Trace 可观测性 ---------- */
async function loadTraces() {
  const [stRes, trRes] = await Promise.all([fetch("/api/stats"), fetch("/api/traces?limit=50")]);
  const st = await stRes.json();
  const tr = await trRes.json();

  $("#kpiRequests").textContent = `${st.traces_total} 次 / ${st.traces_success_rate}%`;
  $("#kpiLatency").textContent = `${Math.round(st.avg_latency_ms)}ms / ${Math.round(st.p95_latency_ms)}ms`;
  $("#kpiTokens").textContent = Number(st.total_tokens || 0).toLocaleString();
  $("#kpiCost").textContent = `¥ ${Number(st.est_cost_cny || 0).toFixed(4)}`;
  $("#traceCountBadge").textContent = `展示最近 ${tr.total} 条`;

  const tbody = $("#tracesTable tbody");
  tbody.innerHTML = (tr.traces || [])
    .map((t) => {
      const pills = (t.tool_steps || [])
        .map(
          (s) =>
            `<span class="pill ${s.ok ? "pill-blue" : "pill-red"}" style="margin-right:4px;">${escHtml(s.tool_name)} (${Math.round(s.latency_ms)}ms)</span>`
        )
        .join("");
      const rw =
        t.rewritten_query && t.rewritten_query !== t.question
          ? `<div style="font-size:11px;color:#fbbf24;margin-top:2px;">改写：${escHtml(t.rewritten_query)}</div>`
          : "";
      return `
        <tr>
          <td style="font-family:var(--font-mono);font-size:11.5px;">${escHtml(t.trace_id)}</td>
          <td style="white-space:normal;max-width:340px;">${escHtml(t.question)}${rw}</td>
          <td style="white-space:normal;max-width:320px;">${pills || '<span style="color:#64748b;">直出</span>'}</td>
          <td class="num">${Math.round(t.total_latency_ms)}ms</td>
          <td class="num">${t.total_tokens}</td>
          <td><span class="pill ${t.status === "ok" ? "pill-green" : "pill-red"}">${escHtml(t.status)}</span></td>
          <td style="font-size:11.5px;color:#94a3b8;">${escHtml((t.created_at || "").replace("T", " "))}</td>
        </tr>
      `;
    })
    .join("");
}

/* ---------- 事件绑定与初始化 ---------- */
document.addEventListener("DOMContentLoaded", () => {
  $$(".nav-btn").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

  $("#newSessionBtn").addEventListener("click", () => {
    state.sessionId = null;
    switchTab("chat");
    $("#chatMessages").innerHTML = `
      <div class="welcome-card">
        <h2>新会话已创建</h2>
        <p>输入任意财报问题即可开启多轮投研分析。</p>
      </div>
    `;
    loadSessions();
  });

  $$(".example-chip").forEach((chip) =>
    chip.addEventListener("click", () => {
      $("#chatInput").value = chip.dataset.q;
      sendQuestion(chip.dataset.q);
    })
  );

  $("#chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("#chatInput").value.trim();
    if (!q) return;
    $("#chatInput").value = "";
    sendQuestion(q);
  });

  $("#chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("#chatForm").dispatchEvent(new Event("submit"));
    }
  });

  $("#periodFilter").addEventListener("change", loadBoard);
  $("#metricSelect").addEventListener("change", renderBarChart);
  $("#refreshBoardBtn").addEventListener("click", loadBoard);
  $("#refreshDocsBtn").addEventListener("click", loadDocuments);
  $("#refreshTracesBtn").addEventListener("click", loadTraces);

  const dropZone = $("#dropZone");
  const fileInput = $("#fileInput");
  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) handleFileUpload(fileInput.files[0]);
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });

  loadHealth();
  loadSessions();
});
