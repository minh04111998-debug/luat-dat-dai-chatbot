(() => {
  const state = {
    sessionId: "web-" + (crypto.randomUUID ? crypto.randomUUID() : Date.now()),
    sessionCount: 1,
    articles: [],
    chapters: [],
    isStreaming: false,
  };

  const elHealthPill = document.getElementById("health-pill");
  const elHealthText = document.getElementById("health-text");
  const elFilterChuong = document.getElementById("filter-chuong");
  const elFilterDieu = document.getElementById("filter-dieu");
  const elFilterTopK = document.getElementById("filter-topk");
  const elActiveFilterBadge = document.getElementById("active-filter-badge");
  const elSessionLabel = document.getElementById("session-label");
  const elMessages = document.getElementById("chat-messages");
  const elWelcome = document.getElementById("welcome-card");
  const elForm = document.getElementById("chat-form");
  const elInput = document.getElementById("chat-input");
  const elSendBtn = document.getElementById("btn-send");
  const elResetFilters = document.getElementById("btn-reset-filters");
  const elNewChat = document.getElementById("btn-new-chat");

  const elModal = document.getElementById("article-modal");
  const elModalBackdrop = document.getElementById("modal-backdrop");
  const elModalClose = document.getElementById("modal-close");
  const elModalBreadcrumb = document.getElementById("modal-breadcrumb");
  const elModalTitle = document.getElementById("modal-title");
  const elModalBody = document.getElementById("modal-body");

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInline(escaped) {
    let out = escaped
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

    // Linkify [Điều X...] citations or standalone Điều X mentions.
    out = out.replace(/\[([^\]]*Điều\s+(\d+)[^\]]*)\]/gi, (_, full, dNum) => {
      return `<button type="button" class="cite-link" data-dieu="${dNum}">[${full}]</button>`;
    });
    return out;
  }

  function renderMarkdown(rawText) {
    const escaped = escapeHtml(rawText || "");
    const lines = escaped.split(/\r?\n/);
    const html = [];
    let listType = null;

    function closeList() {
      if (listType) {
        html.push(listType === "ul" ? "</ul>" : "</ol>");
        listType = null;
      }
    }

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeList();
        continue;
      }

      const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        closeList();
        const tag = hMatch[1].length <= 2 ? "h3" : "h4";
        html.push(`<${tag}>${formatInline(hMatch[2])}</${tag}>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (listType !== "ul") {
          closeList();
          html.push("<ul>");
          listType = "ul";
        }
        html.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        if (listType !== "ol") {
          closeList();
          html.push("<ol>");
          listType = "ol";
        }
        html.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      closeList();
      html.push(`<p>${formatInline(trimmed)}</p>`);
    }
    closeList();
    return html.join("");
  }

  function populateDieuDropdown(selectedChuong) {
    const currentVal = elFilterDieu.value;
    const filtered = selectedChuong
      ? state.articles.filter((a) => a.chuong_so === selectedChuong)
      : state.articles;

    elFilterDieu.innerHTML = "";
    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = selectedChuong
      ? `Tất cả (${filtered.length} Điều trong ${selectedChuong})`
      : `Tất cả ${state.articles.length} Điều`;
    elFilterDieu.appendChild(defaultOpt);

    for (const art of filtered) {
      const opt = document.createElement("option");
      opt.value = String(art.dieu_so);
      opt.textContent = art.dieu_tieu_de.length > 72
        ? art.dieu_tieu_de.slice(0, 69) + "..."
        : art.dieu_tieu_de;
      elFilterDieu.appendChild(opt);
    }

    if (filtered.some((a) => String(a.dieu_so) === currentVal)) {
      elFilterDieu.value = currentVal;
    } else {
      elFilterDieu.value = "";
    }
    updateFilterBadge();
  }

  function updateFilterBadge() {
    const ch = elFilterChuong.value;
    const d = elFilterDieu.value;
    const parts = [];
    if (ch) parts.push(ch);
    if (d) parts.push(`Điều ${d}`);
    if (parts.length) {
      elActiveFilterBadge.textContent = `Đang lọc: ${parts.join(" · ")}`;
      elActiveFilterBadge.classList.remove("hidden");
    } else {
      elActiveFilterBadge.classList.add("hidden");
    }
  }

  async function initData() {
    try {
      const [healthRes, catRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/catalog"),
      ]);
      if (!healthRes.ok) throw new Error("Health check failed");
      const health = await healthRes.json();
      const cat = await catRes.json();

      elHealthPill.classList.remove("loading", "error");
      elHealthPill.classList.add("ok");
      elHealthText.textContent = `Qdrant OK · ${health.points_count} chunks · ${cat.articles.length} Điều`;

      state.chapters = cat.chapters || [];
      state.articles = cat.articles || [];

      for (const ch of state.chapters) {
        const opt = document.createElement("option");
        opt.value = ch.chuong_so;
        const shortName = ch.chuong_ten.length > 46
          ? ch.chuong_ten.slice(0, 43) + "..."
          : ch.chuong_ten;
        opt.textContent = `${ch.chuong_so} - ${shortName} (${ch.dieu_count} Điều)`;
        elFilterChuong.appendChild(opt);
      }

      populateDieuDropdown("");
    } catch (err) {
      elHealthPill.classList.remove("loading", "ok");
      elHealthPill.classList.add("error");
      elHealthText.textContent = "Lỗi kết nối Qdrant/API";
      console.error(err);
    }
  }

  function appendUserMessage(text) {
    if (elWelcome) elWelcome.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    elMessages.appendChild(row);
    elMessages.scrollTop = elMessages.scrollHeight;
  }

  function createAssistantPlaceholder() {
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = `<span class="typing-cursor"></span>`;

    const sourcesContainer = document.createElement("div");
    sourcesContainer.style.width = "100%";

    row.appendChild(bubble);
    row.appendChild(sourcesContainer);
    elMessages.appendChild(row);
    elMessages.scrollTop = elMessages.scrollHeight;
    return { bubble, sourcesContainer };
  }

  function renderSources(container, sources) {
    container.innerHTML = "";
    if (!sources || !sources.length) return;

    const details = document.createElement("details");
    details.className = "sources-box";
    details.open = true;

    const summary = document.createElement("summary");
    summary.textContent = `Nguồn căn cứ pháp lý (${sources.length} trích đoạn)`;
    details.appendChild(summary);

    const grid = document.createElement("div");
    grid.className = "sources-grid";

    for (const s of sources) {
      const card = document.createElement("div");
      card.className = "source-card";

      const top = document.createElement("div");
      top.className = "source-top";
      const badge = document.createElement("span");
      badge.className = "source-badge";
      badge.textContent = s.dieu_so > 0 ? `Điều ${s.dieu_so}` : s.dieu_tieu_de;

      const score = document.createElement("span");
      score.className = "source-score";
      score.textContent = `${Math.round((s.score || 0) * 100)}% khớp`;
      top.append(badge, score);

      const loc = document.createElement("div");
      loc.className = "source-loc";
      const khoanText = s.khoan_list && s.khoan_list.length ? `Khoản ${s.khoan_list.join(", ")}` : "";
      const diemText = s.diem_list && s.diem_list.length ? `Điểm ${s.diem_list.join(", ")}` : "";
      loc.textContent = [s.chuong_so, s.muc_so, khoanText, diemText].filter(Boolean).join(" · ");

      const title = document.createElement("div");
      title.className = "source-title";
      title.textContent = s.dieu_tieu_de || "";

      const snippet = document.createElement("div");
      snippet.className = "source-snippet";
      snippet.textContent = s.snippet || "";

      card.append(top, loc, title, snippet);

      if (s.dieu_so > 0) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn-view-article";
        btn.dataset.dieu = String(s.dieu_so);
        btn.textContent = `Xem toàn văn Điều ${s.dieu_so}`;
        card.appendChild(btn);
      }
      grid.appendChild(card);
    }

    details.appendChild(grid);
    container.appendChild(details);
  }

  async function openArticleModal(dieuSo) {
    elModalBreadcrumb.textContent = "Đang tải...";
    elModalTitle.textContent = `Điều ${dieuSo}`;
    elModalBody.textContent = "Đang truy xuất dữ liệu từ Qdrant...";
    elModal.classList.remove("hidden");

    try {
      const res = await fetch(`/api/articles/${dieuSo}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      elModalBreadcrumb.textContent = [
        data.chuong_so ? `${data.chuong_so} - ${data.chuong_ten}` : "",
        data.muc_so ? `${data.muc_so} - ${data.muc_ten}` : "",
      ]
        .filter(Boolean)
        .join(" > ");
      elModalTitle.textContent = data.dieu_tieu_de || `Điều ${dieuSo}`;
      elModalBody.textContent = data.full_text || "";
    } catch (err) {
      elModalBody.textContent = `Không thể tải Điều ${dieuSo}: ${err.message}`;
    }
  }

  function closeModal() {
    elModal.classList.add("hidden");
  }

  async function sendQuery(queryText) {
    const query = queryText.trim();
    if (!query || state.isStreaming) return;

    state.isStreaming = true;
    elSendBtn.disabled = true;
    elInput.value = "";

    appendUserMessage(query);
    const { bubble, sourcesContainer } = createAssistantPlaceholder();

    const payload = {
      session_id: state.sessionId,
      query,
      top_k: Number(elFilterTopK.value || 6),
      dieu_filter: elFilterDieu.value ? Number(elFilterDieu.value) : null,
      chuong_filter: elFilterChuong.value || null,
    };

    let accumulated = "";

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const line = frame
            .split("\n")
            .find((l) => l.startsWith("data: "));
          if (!line) continue;

          const event = JSON.parse(line.slice(6));
          if (event.type === "meta") {
            renderSources(sourcesContainer, event.sources || []);
          } else if (event.type === "token") {
            accumulated += event.text || "";
            bubble.innerHTML = renderMarkdown(accumulated) + '<span class="typing-cursor"></span>';
            elMessages.scrollTop = elMessages.scrollHeight;
          } else if (event.type === "done") {
            accumulated = event.answer || accumulated;
            bubble.innerHTML = renderMarkdown(accumulated);
          } else if (event.type === "error") {
            bubble.innerHTML = `<p style="color:#b91c1c"><strong>Lỗi:</strong> ${escapeHtml(event.message || "Không thể tạo phản hồi")}</p>`;
          }
        }
      }

      if (accumulated) {
        bubble.innerHTML = renderMarkdown(accumulated);
      }
    } catch (err) {
      bubble.innerHTML = `<p style="color:#b91c1c"><strong>Lỗi kết nối:</strong> ${escapeHtml(err.message)}</p>`;
    } finally {
      state.isStreaming = false;
      elSendBtn.disabled = false;
      elInput.focus();
      elMessages.scrollTop = elMessages.scrollHeight;
    }
  }

  elFilterChuong.addEventListener("change", () => {
    populateDieuDropdown(elFilterChuong.value);
  });

  elFilterDieu.addEventListener("change", updateFilterBadge);

  elResetFilters.addEventListener("click", () => {
    elFilterChuong.value = "";
    populateDieuDropdown("");
    elFilterDieu.value = "";
    elFilterTopK.value = "6";
    updateFilterBadge();
  });

  elNewChat.addEventListener("click", async () => {
    try {
      await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}`, {
        method: "DELETE",
      });
    } catch (_) {
      // Ignore network errors on cleanup.
    }
    state.sessionId = "web-" + (crypto.randomUUID ? crypto.randomUUID() : Date.now());
    state.sessionCount += 1;
    elSessionLabel.textContent = `Phiên: #${state.sessionCount}`;

    for (const row of elMessages.querySelectorAll(".msg-row")) {
      row.remove();
    }
    if (elWelcome) elWelcome.classList.remove("hidden");
  });

  document.getElementById("preset-list").addEventListener("click", (e) => {
    const chip = e.target.closest(".preset-chip");
    if (!chip) return;
    const q = chip.dataset.query || "";
    if (q) sendQuery(q);
  });

  elMessages.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-dieu]");
    if (!btn) return;
    const dieu = Number(btn.dataset.dieu);
    if (dieu > 0) openArticleModal(dieu);
  });

  elForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuery(elInput.value);
  });

  elInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuery(elInput.value);
    }
  });

  elModalClose.addEventListener("click", closeModal);
  elModalBackdrop.addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !elModal.classList.contains("hidden")) {
      closeModal();
    }
  });

  initData();
})();
