/* AlphaLens 原生轻量单页前端（SSE 流式 Agent 交互 + 多期财务看板 + 拖拽上传入库 + Trace 监控） */

const state = {
  sessionId: null,
  streaming: false,
  metricsData: [],
  plugins: [],
};

const DOMAIN_PRESETS = {
  finance: {
    title: "已加载「金融财报」知识库（domain=finance 强隔离）",
    desc: "自动装配只读财务 SQL、财报混合检索与 AST 安全计算器，仅在财报知识库内检索，绝不跨库串扰。",
    placeholder: "输入财报问题（Enter 发送）。支持连续追问，例如：那它 2025 年全年营收呢？",
    examples: [
      {
        label: "亏损公司排查 + 净利率计算 + 茅台年报风险",
        q: "2026Q3归母净利润为亏损的是哪家公司？它的营收和归母净利润分别是多少？请用计算器算出它的净利率，并检索贵州茅台2025年报提到的主要风险。",
      },
      {
        label: "2026Q3 全库营收/净利排行与净利率冠军",
        q: "对比库内所有公司2026Q3的营业收入和归母净利润排名，并计算净利率最高的是哪家？",
      },
      {
        label: "茅台多期财报（2025A vs 2026Q3）纵向对比",
        q: "贵州茅台2025年报和2026三季报的营业收入与归母净利润分别是多少？",
      },
      {
        label: "查看当前金融库覆盖范围",
        q: "查看当前知识库已经入库了哪些公司的哪些报告期？",
      },
    ],
  },
  papers: {
    title: "已加载「通用学术论文」知识库（domain=papers 强隔离）",
    desc: "自动装配论文结构化 SQL（academic_papers）、论文实验表混合检索与 AST 计算器，仅在论文库内检索。",
    placeholder: "输入学术论文问题（Enter 发送），例如：总结库内所有论文的发表年份与核心方法，或查某篇消融实验。",
    examples: [
      {
        label: "跨论文 SQL 汇总（标题/年份/核心方法/数据集）",
        q: "列出当前论文知识库中所有已入库论文的年份、会议/来源、核心方法与主要评测数据集。",
      },
      {
        label: "单篇方法细节与消融实验原文精查",
        q: "Self-RAG 论文提出了哪些特殊 reflection tokens？在实验部分它相比标准 RAG 有哪些主要提升？",
      },
      {
        label: "跨论文指标对比与计算器差值分析",
        q: "对比 Transformer 与 LoRA 两篇论文的核心动机、参数/架构特点，并检索它们在主要基准上的实验指标。",
      },
      {
        label: "查看当前论文库文档清单",
        q: "当前论文库中已经入库了哪些学术论文？",
      },
    ],
  },
  general: {
    title: "已加载「通用全库」模式（general）",
    desc: "跨所有已入库 PDF 文档执行混合检索与多步问答（无领域专属表假设）。",
    placeholder: "输入任意文档问题（Enter 发送，Shift+Enter 换行）。",
    examples: [
      { label: "查看全库已入库文档清单", q: "列出当前知识库中已入库的文档概览。" },
      { label: "跨文档事实检索", q: "检索知识库中与 RAG 或检索增强生成相关的内容并注明来源页码。" },
    ],
  },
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

/* 轻量安全 Markdown 渲染（支持 1~3 级标题、围栏代码块、表格、加粗、行内代码、无序/有序列表） */
function renderMarkdown(md) {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  let html = "";
  let listType = null; // null | "ul" | "ol"
  let i = 0;

  const closeList = () => {
    if (listType) {
      html += `</${listType}>`;
      listType = null;
    }
  };

  const inlineFmt = (s) =>
    escHtml(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  while (i < lines.length) {
    const line = lines[i];

    // 识别围栏代码块 ```lang ... ```
    if (line.trim().startsWith("```")) {
      closeList();
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length && lines[i].trim().startsWith("```")) i++;
      html += `<pre><code>${escHtml(codeLines.join("\n"))}</code></pre>`;
      continue;
    }

    // 识别 Markdown 表格
    if (
      line.trim().startsWith("|") &&
      i + 1 < lines.length &&
      /^\|[\s:\-|]+\|$/.test(lines[i + 1].trim())
    ) {
      closeList();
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
      closeList();
      html += `<h3>${inlineFmt(line.replace(/^###\s+/, ""))}</h3>`;
    } else if (/^##\s+/.test(line)) {
      closeList();
      html += `<h2>${inlineFmt(line.replace(/^##\s+/, ""))}</h2>`;
    } else if (/^#\s+/.test(line)) {
      closeList();
      html += `<h1>${inlineFmt(line.replace(/^#\s+/, ""))}</h1>`;
    } else if (/^[-*]\s+/.test(line.trim())) {
      if (listType !== "ul") { closeList(); html += "<ul>"; listType = "ul"; }
      html += `<li>${inlineFmt(line.trim().replace(/^[-*]\s+/, ""))}</li>`;
    } else if (/^\d+\.\s+/.test(line.trim())) {
      if (listType !== "ol") { closeList(); html += "<ol>"; listType = "ol"; }
      html += `<li>${inlineFmt(line.trim().replace(/^\d+\.\s+/, ""))}</li>`;
    } else if (line.trim() === "") {
      closeList();
    } else if (line.trim().startsWith(">")) {
      closeList();
      html += `<p style="color:#94a3b8;border-left:3px solid #38bdf8;padding-left:10px;">${inlineFmt(
        line.trim().replace(/^>\s?/, "")
      )}</p>`;
    } else {
      closeList();
      html += `<p>${inlineFmt(line)}</p>`;
    }
    i++;
  }
  closeList();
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

function renderWelcomeCard(domainName) {
  const box = $("#chatMessages");
  const preset = DOMAIN_PRESETS[domainName] || {
    title: `已加载「${domainName}」知识库`,
    desc: "系统已切换至该领域专属检索域与工具组，支持多步规划与原文页码溯源。",
    placeholder: "输入问题（Enter 发送，Shift+Enter 换行）。",
    examples: [{ label: "查看当前库文档清单", q: "列出当前知识库中已入库的文档。" }],
  };
  const pl = state.plugins.find((p) => p.name === domainName);
  const countBadge =
    pl && pl.doc_count != null ? ` · 当前已索引 ${pl.doc_count} 份文档` : "";
  $("#chatInput").placeholder = preset.placeholder;
  if (!box.querySelector(".msg-row")) {
    box.innerHTML = `
      <div class="welcome-card">
        <h2>${escHtml(preset.title)}${escHtml(countBadge)}</h2>
        <p>${escHtml(preset.desc)}</p>
        <div class="example-grid">
          ${preset.examples
            .map(
              (ex) =>
                `<button class="example-chip" data-q="${escHtml(ex.q)}">${escHtml(ex.label)}</button>`
            )
            .join("")}
        </div>
      </div>
    `;
    box.querySelectorAll(".example-chip").forEach((chip) =>
      chip.addEventListener("click", () => {
        $("#chatInput").value = chip.dataset.q;
        sendQuestion(chip.dataset.q);
      })
    );
  }
}

function onDomainChanged(options = {}) {
  const { resetSession = false } = options;
  const activeDomain = $("#domainSelect").value;
  if ($("#uploadDomain") && Array.from($("#uploadDomain").options).some((o) => o.value === activeDomain)) {
    $("#uploadDomain").value = activeDomain;
  }
  if ($("#boardViewSelect") && Array.from($("#boardViewSelect").options).some((o) => o.value === activeDomain)) {
    $("#boardViewSelect").value = activeDomain;
  }
  if (resetSession) {
    state.sessionId = null;
    $("#chatMessages").innerHTML = "";
    loadSessions();
  }
  renderWelcomeCard(activeDomain);
}

async function loadPlugins() {
  try {
    const res = await fetch("/api/plugins");
    if (!res.ok) return;
    const data = await res.json();
    const plugins = data.plugins || [];
    if (!plugins.length) return;
    state.plugins = plugins;
    const preferred =
      plugins.find((p) => p.name !== "general")?.name || plugins[0].name;

    for (const selId of ["#domainSelect", "#uploadDomain"]) {
      const sel = $(selId);
      if (!sel) continue;
      const prevVal = sel.dataset.userSelected ? sel.value : "";
      sel.innerHTML = "";
      for (const p of plugins) {
        const cnt = p.doc_count != null ? ` (${p.doc_count}份)` : "";
        const desc = p.description ? ` — ${p.description.slice(0, 18)}` : "";
        sel.add(new Option(`${p.name}${desc}${cnt}`, p.name));
      }
      if (prevVal && plugins.some((p) => p.name === prevVal)) {
        sel.value = prevVal;
      } else {
        sel.value = preferred;
      }
    }

    const filterSel = $("#docsDomainFilter");
    if (filterSel) {
      const prevFilter = filterSel.value || "all";
      filterSel.innerHTML = "";
      filterSel.add(new Option("全部领域", "all"));
      for (const p of plugins) {
        if (p.name === "general") continue;
        const cnt = p.doc_count != null ? ` (${p.doc_count}份)` : "";
        filterSel.add(new Option(`${p.name}${cnt}`, p.name));
      }
      filterSel.add(new Option("general", "general"));
      if (Array.from(filterSel.options).some((o) => o.value === prevFilter)) {
        filterSel.value = prevFilter;
      }
    }

    onDomainChanged();
  } catch (e) {
    console.warn("loadPlugins error", e);
  }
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
    const activeDomain = ($("#domainSelect") && $("#domainSelect").value) || "";
    const res = await fetch("/api/sessions?limit=40");
    const data = await res.json();
    const list = $("#sessionList");
    list.innerHTML = "";
    const sessions = data.sessions || [];
    // 当前工作区会话置顶高亮，其他领域会话仍可点击且带清晰领域徽标
    sessions.sort((a, b) => {
      const aMatch = a.domain === activeDomain ? 1 : 0;
      const bMatch = b.domain === activeDomain ? 1 : 0;
      if (aMatch !== bMatch) return bMatch - aMatch;
      return String(b.updated_at || "").localeCompare(String(a.updated_at || ""));
    });
    for (const s of sessions) {
      const div = document.createElement("div");
      const dom = s.domain || "general";
      const isSameDomain = !activeDomain || dom === activeDomain;
      div.className = "session-item" + (s.session_id === state.sessionId ? " active" : "");
      if (!isSameDomain) {
        div.style.opacity = "0.62";
      }
      div.innerHTML = `<span class="pill pill-blue" style="margin-right:5px;font-size:10px;padding:1px 5px;">${escHtml(dom)}</span><span>${escHtml(s.title || s.session_id)}</span>`;
      div.title = `[${dom}] ${s.session_id} (${s.updated_at})`;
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
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`);
  if (!res.ok) return;
  const data = await res.json();
  // Domain = 工作区强绑定：打开历史会话自动切回该会话所属领域
  const sessDomain = data.session && data.session.domain;
  if (sessDomain && $("#domainSelect") && Array.from($("#domainSelect").options).some((o) => o.value === sessDomain)) {
    $("#domainSelect").value = sessDomain;
    $("#domainSelect").dataset.userSelected = "1";
    onDomainChanged({ resetSession: false });
  }
  loadSessions();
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
  if (step.result_preview) {
    div.title = `返回预览：${step.result_preview}`;
  }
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
  const pendingToolArgs = new Map();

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
        const toolKey = payload.tool_call_id || `${payload.step}_${payload.tool_name}_${stepCount}`;
        pendingToolArgs.set(toolKey, payload.arguments || {});
        const pending = document.createElement("div");
        pending.className = "step-item";
        pending.dataset.pendingTool = toolKey;
        pending.innerHTML = `<span class="pill pill-blue">Step ${payload.step}</span> <span class="pill pill-amber">RUN</span> <strong>${escHtml(payload.tool_name)}</strong> <span>${escHtml(JSON.stringify(payload.arguments || {}).slice(0, 180))}</span>`;
        card.traceSteps.appendChild(pending);
      } else if (evName === "tool_end") {
        const toolKey = payload.tool_call_id || `${payload.step}_${payload.tool_name}`;
        let pending = null;
        for (const el of card.traceSteps.querySelectorAll("[data-pending-tool]")) {
          if (el.dataset.pendingTool === toolKey) {
            pending = el;
            break;
          }
        }
        if (pending) pending.remove();
        const savedArgs = pendingToolArgs.get(toolKey) || {};
        pendingToolArgs.delete(toolKey);
        appendStepRow(card.traceSteps, {
          step: payload.step,
          tool_name: payload.tool_name,
          ok: payload.ok,
          latency_ms: payload.latency_ms,
          arguments: savedArgs,
          result_preview: payload.result_preview,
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
        const g = res.grounding || {};
        const ttftText = res.ttft_ms ? `<span>首字 TTFT: ${Math.round(res.ttft_ms)}ms</span>` : "";
        const groundText =
          g.total_numbers > 0
            ? `<span>数字核验: ${g.grounded_numbers}/${g.total_numbers} (无依据 ${(Number(g.unsupported_rate || 0) * 100).toFixed(1)}%)</span>`
            : "";
        card.metaEl.innerHTML = `
          <span>Trace: ${escHtml(res.trace_id)}</span>
          ${ttftText}
          <span>总耗时: ${Math.round(res.latency_ms || 0)}ms</span>
          ${groundText}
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

async function loadPapersBoard() {
  const note = $("#papersBoardNote");
  const tbody = $("#papersTable tbody");
  try {
    const res = await fetch("/api/papers");
    if (!res.ok) {
      note.textContent = "学术论文插件未挂载或暂无数据";
      tbody.innerHTML = "";
      return;
    }
    const data = await res.json();
    const items = data.items || [];
    note.textContent = `共 ${data.total ?? items.length} 篇已抽取论文`;
    tbody.innerHTML = items
      .map((p) => {
        const ds = Array.isArray(p.datasets) ? p.datasets.join(", ") : "";
        const kms = Array.isArray(p.key_metrics)
          ? p.key_metrics
              .slice(0, 3)
              .map((m) => `${m.metric_name || ""}: ${m.value ?? ""}`)
              .join("；")
          : "";
        return `
          <tr>
            <td style="font-family:var(--font-mono);font-size:11.5px;">${escHtml(p.arxiv_id || p.doc_id || "—")}</td>
            <td style="white-space:normal;max-width:260px;"><strong>${escHtml(p.title || "—")}</strong></td>
            <td style="white-space:normal;max-width:160px;">${escHtml(p.authors || "—")}</td>
            <td class="num">${escHtml(p.year ?? "—")}</td>
            <td><span class="pill pill-blue">${escHtml(p.venue || "arXiv")}</span></td>
            <td style="white-space:normal;max-width:280px;">${escHtml((p.core_method || "—").slice(0, 140))}</td>
            <td style="white-space:normal;max-width:180px;">${escHtml(ds || "—")}</td>
            <td style="white-space:normal;max-width:240px;">${escHtml(kms || "—")}</td>
          </tr>
        `;
      })
      .join("");
  } catch (e) {
    note.textContent = `加载失败：${e.message}`;
  }
}

async function loadGeneralBoard() {
  const note = $("#generalBoardNote");
  const tbody = $("#generalTable tbody");
  try {
    const res = await fetch("/api/general/summaries");
    if (!res.ok) {
      note.textContent = "暂无通用文档画像数据";
      tbody.innerHTML = "";
      return;
    }
    const data = await res.json();
    const items = data.items || [];
    note.textContent = `共 ${data.total ?? items.length} 份通用画像文档`;
    tbody.innerHTML = items
      .map((g) => {
        const ents = Array.isArray(g.key_entities) ? g.key_entities.join("、") : "";
        return `
          <tr>
            <td><span class="pill pill-blue">${escHtml(g.doc_type || "通用文档")}</span></td>
            <td style="white-space:normal;max-width:260px;"><strong>${escHtml(g.title || g.doc_id)}</strong></td>
            <td style="white-space:normal;max-width:200px;">${escHtml(ents || "—")}</td>
            <td class="num">${g.page_count ?? 0}</td>
            <td class="num">${g.table_count ?? 0}</td>
            <td style="white-space:normal;max-width:340px;">${escHtml((g.summary || "—").slice(0, 180))}</td>
          </tr>
        `;
      })
      .join("");
  } catch (e) {
    note.textContent = `加载失败：${e.message}`;
  }
}

async function loadBoard() {
  const view = ($("#boardViewSelect") && $("#boardViewSelect").value) || "finance";
  const isPapers = view === "papers";
  const isGeneral = view === "general";
  const isFinance = !isPapers && !isGeneral;
  $("#financeBoardView").classList.toggle("hidden", !isFinance);
  $("#papersBoardView").classList.toggle("hidden", !isPapers);
  if ($("#generalBoardView")) {
    $("#generalBoardView").classList.toggle("hidden", !isGeneral);
  }
  $("#periodFilterWrap").classList.toggle("hidden", !isFinance);
  $("#metricSelectWrap").classList.toggle("hidden", !isFinance);
  if (isPapers) {
    $("#boardHeading").textContent = "学术论文结构化总览";
    $("#boardSubtitle").textContent = "只读 academic_papers 表 · 原文回溯核验 · 跨论文方法与实验指标总览";
    await loadPapersBoard();
    return;
  }
  if (isGeneral) {
    $("#boardHeading").textContent = "通用文档画像索引";
    $("#boardSubtitle").textContent = "只读 doc_summaries 表 · 自动文档类型识别、表格统计与关键实体索引";
    await loadGeneralBoard();
    return;
  }
  $("#boardHeading").textContent = "多期财务对比看板";
  $("#boardSubtitle").textContent = "只读 financial_metrics 表 · 严格 NULL 隔离不填 0 · 净利率现场计算";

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

async function deleteDocumentById(docId, label) {
  if (!window.confirm(`确认删除文档「${label}」？将同步清理其向量、分块与结构化表记录。`)) {
    return;
  }
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      window.alert(`删除失败：${err.detail || res.status}`);
      return;
    }
    loadPlugins();
    loadDocuments();
    loadHealth();
  } catch (e) {
    window.alert(`删除异常：${e.message}`);
  }
}

/* ---------- 文档知识库与上传入库 ---------- */
async function loadDocuments() {
  const dom = ($("#docsDomainFilter") && $("#docsDomainFilter").value) || "all";
  const url = dom && dom !== "all" ? `/api/documents?domain=${encodeURIComponent(dom)}` : "/api/documents";
  const res = await fetch(url);
  const data = await res.json();
  $("#docSummaryBadge").textContent = `共 ${data.total} 份已索引文档` + (dom !== "all" ? ` (${dom})` : "");
  const tbody = $("#docsTable tbody");
  tbody.innerHTML = (data.documents || [])
    .map((d) => {
      const m = d.metadata || {};
      const label = m.doc_label || d.file_name;
      const keyId = m.stock_code || (m.arxiv_id ? `arXiv:${m.arxiv_id}` : m.doc_type || m.venue || "—");
      const timeTag = m.period || (m.year ? String(m.year) : "—");
      return `
        <tr>
          <td><strong>${escHtml(label)}</strong><div style="font-size:11px;color:#64748b;">${escHtml(d.file_name)}</div></td>
          <td><span class="pill pill-blue">${escHtml(d.domain)}</span></td>
          <td>${escHtml(keyId)}</td>
          <td>${escHtml(timeTag)}</td>
          <td class="num">${d.total_pages}</td>
          <td class="num">${d.chunk_count}</td>
          <td style="font-family:var(--font-mono);font-size:11px;color:#94a3b8;">${escHtml((d.sha256 || "").slice(0, 12))}</td>
          <td style="font-size:11.5px;color:#94a3b8;">${escHtml((d.updated_at || "").replace("T", " "))}</td>
          <td><button class="ghost-btn doc-del-btn" data-doc-id="${escHtml(d.doc_id)}" data-doc-label="${escHtml(label)}" style="color:#f87171;padding:2px 8px;font-size:11.5px;">删除</button></td>
        </tr>
      `;
    })
    .join("");
  tbody.querySelectorAll(".doc-del-btn").forEach((btn) =>
    btn.addEventListener("click", () =>
      deleteDocumentById(btn.dataset.docId, btn.dataset.docLabel || btn.dataset.docId)
    )
  );
}

async function handleFileUpload(file) {
  if (!file) return;
  const out = $("#uploadResult");
  out.classList.remove("hidden");
  out.textContent = `正在提交异步入库任务：${file.name}...`;

  const fd = new FormData();
  fd.append("file", file);
  fd.append("domain", $("#uploadDomain").value);
  fd.append("force", $("#uploadForce").checked ? "true" : "false");

  try {
    const res = await fetch("/api/documents/upload_async", { method: "POST", body: fd });
    const job = await res.json();
    if (!res.ok) {
      out.textContent = `提交失败：${job.detail || res.status}`;
      return;
    }
    const jobId = job.job_id;
    out.textContent = `任务已入队 (${jobId}) · 文件: ${job.file_name} · 正在后台解析入库（期间可正常对话）...`;

    // 轮询后台入库任务状态，避免长连接阻塞浏览器或服务端
    const maxPolls = 360;
    for (let p = 0; p < maxPolls; p++) {
      await new Promise((r) => setTimeout(r, 1000));
      const jr = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (!jr.ok) {
        out.textContent = `查询任务进度失败：HTTP ${jr.status}`;
        return;
      }
      const st = await jr.json();
      if (st.status === "done") {
        const data = st.result || {};
        out.textContent =
          `状态: ${String(data.status || "done").toUpperCase()} | 任务: ${jobId} | 文件: ${data.file_name || file.name}\n` +
          `页数: ${data.total_pages ?? 0} | 总块: ${data.total_chunks ?? 0} | 可检索块: ${data.searchable_chunks ?? 0} | 耗时: ${Math.round(data.elapsed_ms || 0)}ms\n` +
          `元数据: ${JSON.stringify(data.metadata || {})}`;
        loadPlugins();
        loadDocuments();
        loadHealth();
        return;
      }
      if (st.status === "failed") {
        out.textContent = `后台入库失败 (${jobId})：${st.error_message || "未知错误"}`;
        return;
      }
      out.textContent = `后台处理中 (${jobId}) · 状态: ${st.status} · 已等待 ${p + 1}s...`;
    }
    out.textContent = `任务 ${jobId} 仍在后台运行，请稍后刷新文档清单查看结果。`;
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
  $("#kpiTtft").textContent = `${Math.round(st.avg_ttft_ms || 0)}ms / ${Math.round(st.p95_ttft_ms || 0)}ms`;
  $("#kpiLatency").textContent = `${Math.round(st.avg_latency_ms)}ms / ${Math.round(st.p95_latency_ms)}ms`;
  $("#kpiGrounding").textContent = `${(Number(st.avg_unsupported_number_rate || 0) * 100).toFixed(2)}%`;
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
      const ttftCell = t.ttft_ms > 0 ? `${Math.round(t.ttft_ms)}ms` : "—";
      const g = t.grounding || {};
      const groundCell =
        g.total_numbers > 0
          ? `${(Number(g.unsupported_rate || 0) * 100).toFixed(1)}% (${g.grounded_numbers}/${g.total_numbers})`
          : "—";
      return `
        <tr>
          <td style="font-family:var(--font-mono);font-size:11.5px;">${escHtml(t.trace_id)}</td>
          <td style="white-space:normal;max-width:300px;">${escHtml(t.question)}${rw}</td>
          <td style="white-space:normal;max-width:280px;">${pills || '<span style="color:#64748b;">直出</span>'}</td>
          <td class="num">${ttftCell}</td>
          <td class="num">${Math.round(t.total_latency_ms)}ms</td>
          <td class="num">${groundCell}</td>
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
    $("#chatMessages").innerHTML = "";
    renderWelcomeCard($("#domainSelect").value);
    loadSessions();
  });

  $("#domainSelect").addEventListener("change", () => {
    $("#domainSelect").dataset.userSelected = "1";
    onDomainChanged({ resetSession: true });
  });
  $("#uploadDomain").addEventListener("change", () => {
    $("#uploadDomain").dataset.userSelected = "1";
  });
  if ($("#boardViewSelect")) {
    $("#boardViewSelect").addEventListener("change", loadBoard);
  }
  if ($("#docsDomainFilter")) {
    $("#docsDomainFilter").addEventListener("change", loadDocuments);
  }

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

  loadPlugins();
  loadHealth();
  loadSessions();
});
