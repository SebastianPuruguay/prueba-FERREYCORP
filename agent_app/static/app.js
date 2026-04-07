const elements = {
  accessCode: document.getElementById("accessCode"),
  loginButton: document.getElementById("loginButton"),
  token: document.getElementById("token"),
  sessionId: document.getElementById("sessionId"),
  userId: document.getElementById("userId"),
  role: document.getElementById("role"),
  quickActions: document.getElementById("quickActions"),
  metrics: document.getElementById("metrics"),
  budgetNotice: document.getElementById("budgetNotice"),
  versionMeta: document.getElementById("versionMeta"),
  messages: document.getElementById("messages"),
  messageInput: document.getElementById("messageInput"),
  sendButton: document.getElementById("sendButton"),
  refreshMetrics: document.getElementById("refreshMetrics"),
  filters: document.getElementById("filters"),
  summary: document.getElementById("summary"),
  tableHead: document.querySelector("#resultTable thead"),
  tableBody: document.querySelector("#resultTable tbody"),
  exportLink: document.getElementById("exportLink"),
};

function authHeaders() {
  const token = elements.token.value.trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function saveLocalState() {
  localStorage.setItem("ferrey_demo_access_code", elements.accessCode.value.trim());
  localStorage.setItem("ferrey_demo_token", elements.token.value.trim());
  localStorage.setItem("ferrey_demo_session_id", elements.sessionId.value.trim());
  localStorage.setItem("ferrey_demo_user_id", elements.userId.value.trim());
  localStorage.setItem("ferrey_demo_role", elements.role.value);
}

function loadLocalState() {
  elements.accessCode.value = localStorage.getItem("ferrey_demo_access_code") || "";
  elements.token.value = localStorage.getItem("ferrey_demo_token") || "";
  elements.sessionId.value = localStorage.getItem("ferrey_demo_session_id") || elements.sessionId.value;
  elements.userId.value = localStorage.getItem("ferrey_demo_user_id") || elements.userId.value;
  elements.role.value = localStorage.getItem("ferrey_demo_role") || elements.role.value;
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatMessage(text) {
  const escaped = escapeHtml(text || "");
  const lines = escaped.split(/\r?\n/);
  let html = "";
  let inList = false;

  const closeList = () => {
    if (inList) {
      html += "</ul>";
      inList = false;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeList();
      continue;
    }

    const formattedLine = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    if (formattedLine.startsWith("- ")) {
      if (!inList) {
        html += "<ul>";
        inList = true;
      }
      html += `<li>${formattedLine.slice(2)}</li>`;
    } else {
      closeList();
      html += `<p>${formattedLine}</p>`;
    }
  }

  closeList();
  return html || `<p>${escaped}</p>`;
}

function appendMessage(role, text) {
  const box = document.createElement("div");
  box.className = `message ${role}`;
  box.innerHTML = formatMessage(text);
  elements.messages.appendChild(box);
  elements.messages.scrollTop = elements.messages.scrollHeight;
}

function renderChips(container, items, formatter) {
  container.innerHTML = "";
  items.forEach((item) => {
    const chip = document.createElement("button");
    chip.className = "chip action";
    chip.type = "button";
    chip.textContent = formatter(item);
    if (item.prompt) {
      chip.addEventListener("click", () => {
        elements.messageInput.value = item.prompt;
      });
    }
    container.appendChild(chip);
  });
}

function renderFilterChips(filters) {
  elements.filters.innerHTML = "";
  if (!filters || filters.length === 0) {
    return;
  }
  filters.forEach((item) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `${item.field} ${item.operator} ${Array.isArray(item.value) ? item.value.join(" - ") : item.value}`;
    elements.filters.appendChild(chip);
  });
}

function renderSummary(summary) {
  elements.summary.innerHTML = "";
  const entries = Object.entries(summary || {});
  entries.slice(0, 8).forEach(([key, value]) => {
    const card = document.createElement("div");
    card.className = "summary-item";
    const label = document.createElement("span");
    label.textContent = key;
    const strong = document.createElement("strong");
    strong.textContent = typeof value === "number" ? Number(value).toLocaleString("es-PE", { maximumFractionDigits: 4 }) : value;
    card.append(label, strong);
    elements.summary.appendChild(card);
  });
}

function renderTable(rows) {
  elements.tableHead.innerHTML = "";
  elements.tableBody.innerHTML = "";
  if (!rows || rows.length === 0) {
    return;
  }

  const columns = Object.keys(rows[0]);
  const headRow = document.createElement("tr");
  columns.forEach((column) => {
    const th = document.createElement("th");
    th.textContent = column;
    headRow.appendChild(th);
  });
  elements.tableHead.appendChild(headRow);

  rows.forEach((row) => {
    const tr = document.createElement("tr");
    columns.forEach((column) => {
      const td = document.createElement("td");
      const value = row[column];
      td.textContent = typeof value === "number" ? Number(value).toLocaleString("es-PE", { maximumFractionDigits: 6 }) : value;
      tr.appendChild(td);
    });
    elements.tableBody.appendChild(tr);
  });
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(),
      ...(options.headers || {}),
    },
  });

  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || "No se pudo completar la solicitud.");
  }
  return response.json();
}

async function loadSuggestions() {
  try {
    const suggestions = await fetchJson("/api/chat/suggestions", { method: "GET" });
    renderChips(elements.quickActions, suggestions, (item) => item.label);
  } catch (error) {
    appendMessage("assistant", `No pude cargar las sugerencias: ${error.message}`);
  }
}

async function loadVersion() {
  try {
    const version = await fetchJson("/api/version", { method: "GET" });
    elements.versionMeta.textContent = `Proveedor: ${version.llm_provider} | Modelo: ${version.openai_model}`;
    if (version.budget_guardrails_enabled === "true") {
      elements.budgetNotice.textContent =
        `${version.budget_notice} Limite por sesion: ${version.session_query_limit} consultas. ` +
        `Longitud maxima sugerida: ${version.max_user_message_chars} caracteres.`;
    } else {
      elements.budgetNotice.textContent = "Sin restricciones especiales de presupuesto activas.";
    }
    if (version.demo_access_enabled === "true") {
      elements.budgetNotice.textContent += " Acceso disponible con clave demo.";
    }
  } catch (error) {
    elements.versionMeta.textContent = "";
    elements.budgetNotice.textContent = `No pude cargar la configuración de demo: ${error.message}`;
  }
}

async function loginWithAccessCode() {
  const accessCode = elements.accessCode.value.trim();
  if (!accessCode) {
    appendMessage("assistant", "Ingresa la clave demo para generar el acceso automatico.");
    return;
  }

  try {
    const payload = {
      access_code: accessCode,
      user_name: elements.userId.value.trim() || "demo-user",
    };
    const result = await fetchJson("/api/demo/login", {
      method: "POST",
      body: JSON.stringify(payload),
      headers: { "Content-Type": "application/json" },
    });
    elements.token.value = result.token;
    elements.userId.value = result.user_id;
    elements.role.value = result.role;
    saveLocalState();
    appendMessage("assistant", "Acceso generado correctamente. El token ya quedo cargado para esta demo.");
  } catch (error) {
    appendMessage("assistant", `No pude generar el acceso demo: ${error.message}`);
  }
}

async function loadMetrics() {
  try {
    const metrics = await fetchJson("/api/metrics/summary", { method: "GET" });
    elements.metrics.innerHTML = "";
    [
      ["ROC-AUC", metrics.roc_auc],
      ["F1", metrics.f1],
      ["Precision", metrics.precision],
      ["Recall", metrics.recall],
      ["Top30 Recall", metrics.top30_recall],
      ["Top30 Lift", metrics.top30_lift],
    ].forEach(([label, value]) => {
      const row = document.createElement("div");
      row.className = "metric-row";
      row.innerHTML = `<span>${label}</span><strong>${Number(value).toLocaleString("es-PE", { maximumFractionDigits: 4 })}</strong>`;
      elements.metrics.appendChild(row);
    });
  } catch (error) {
    elements.metrics.innerHTML = `<div class="subtle">${error.message}</div>`;
  }
}

async function sendMessage() {
  const message = elements.messageInput.value.trim();
  if (!message) return;
  saveLocalState();

  const maxCharsMatch = elements.budgetNotice.textContent.match(/(\d+)\s+caracteres/);
  if (maxCharsMatch && message.length > Number(maxCharsMatch[1])) {
    appendMessage("assistant", `La demo esta configurada para preguntas cortas. Reduce tu prompt a menos de ${maxCharsMatch[1]} caracteres.`);
    return;
  }

  appendMessage("user", message);
  elements.messageInput.value = "";

  try {
    const payload = {
      session_id: elements.sessionId.value.trim(),
      user_id: elements.userId.value.trim(),
      role: elements.role.value,
      message,
    };
    const result = await fetchJson("/api/chat/query", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    appendMessage("assistant", result.answer);
    renderFilterChips(result.filters_applied);
    renderSummary(result.summary_metrics);
    renderTable(result.table_preview);

    if (result.export_token) {
      elements.exportLink.classList.remove("hidden");
      elements.exportLink.href = `/api/exports/${result.export_token}`;
    } else {
      elements.exportLink.classList.add("hidden");
      elements.exportLink.removeAttribute("href");
    }
  } catch (error) {
    appendMessage("assistant", `No pude procesar la consulta: ${error.message}`);
  }
}

elements.sendButton.addEventListener("click", sendMessage);
elements.refreshMetrics.addEventListener("click", loadMetrics);
elements.loginButton.addEventListener("click", loginWithAccessCode);
elements.messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});

loadLocalState();
appendMessage("assistant", "Listo para consultas sobre scores, segmentos, lift y exportaciones.");
loadVersion();
loadSuggestions();
loadMetrics();
