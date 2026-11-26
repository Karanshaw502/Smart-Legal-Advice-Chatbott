/* ============================================================
   Smart Legal Advice Chatbot - administrator dashboard
   Vanilla JavaScript. Same-origin, session-authenticated API calls.
   ============================================================ */

(function () {
  "use strict";

  /* ---------------------------- state ---------------------------- */

  var state = {
    csrfToken: "",
    username: "",
    categories: [],
    storage: null,
    section: "overview",
    history: { page: 1, limit: 10, total: 0, totalPages: 1 },
    loading: { overview: false, history: false, analytics: false }
  };

  var SECTION_TITLES = {
    overview: ["Overview", "A live summary of chatbot activity."],
    history: ["Chat History", "Search and review all stored conversations."],
    analytics: ["Analytics", "Category, daily and frequent-question insights."],
    export: ["Export Data", "Download chat history with your active filters."],
    settings: ["Settings", "Account, storage and privacy information."]
  };

  var el = {};
  [
    "sidebar", "sidebarClose", "sidebarOverlay", "menuToggle",
    "pageTitle", "pageSubtitle", "refreshBtn", "adminName", "adminAvatar",
    "logoutBtn", "settingsLogout", "globalAlert", "globalAlertText", "globalAlertClose",
    "sidebarStorage", "sidebarStorageText", "sidebarStatusDot",
    "statTotalQuestions", "statTotalSessions", "statToday", "statCategories",
    "recentActivityBody",
    "historyFilters", "historySearch", "historyCategory", "historyFrom", "historyTo",
    "historyReset", "historyBody", "historySubtitle", "historyPagination", "histPrev",
    "histNext", "histPageInfo",
    "categoryChart", "dailyChart", "topQuestionsBody",
    "exportFilters", "exportSearch", "exportCategory", "exportFrom", "exportTo", "exportBtn",
    "settingsUsername", "settingsSession", "settingsStorageBackend", "settingsStorageDb",
    "settingsStorageStatus", "settingsStorageMessage",
    "detailModal", "modalClose", "modalBody"
  ].forEach(function (id) { el[id] = document.getElementById(id); });

  /* ---------------------------- helpers -------------------------- */

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function formatNumber(value) {
    return Number(value || 0).toLocaleString();
  }

  function showGlobalAlert(message) {
    el.globalAlertText.textContent = message || "Something went wrong. Please try again.";
    el.globalAlert.hidden = false;
  }

  function clearGlobalAlert() {
    el.globalAlertText.textContent = "";
    el.globalAlert.hidden = true;
  }

  function apiGet(path) {
    return fetch(path, {
      method: "GET",
      credentials: "same-origin",
      cache: "no-store",
      headers: { Accept: "application/json" }
    }).then(function (response) {
      return response.json().catch(function () { return null; }).then(function (data) {
        if (response.status === 401) {
          window.location.assign("/admin/login");
          throw new Error("Session expired.");
        }
        if (!response.ok) {
          var message = data && data.error && data.error.message
            ? data.error.message
            : "Request failed (" + response.status + ").";
          throw new Error(message);
        }
        return data;
      });
    });
  }

  function buildQueryString(prefix) {
    var params = new URLSearchParams();
    var q = el[prefix + "Search"].value.trim();
    var category = el[prefix + "Category"].value;
    var from = el[prefix + "From"].value;
    var to = el[prefix + "To"].value;
    if (q) params.set("q", q);
    if (category) params.set("category", category);
    if (from) params.set("from", from);
    if (to) params.set("to", to);
    if (prefix === "history") {
      params.set("page", String(state.history.page));
      params.set("limit", String(state.history.limit));
    }
    var text = params.toString();
    return text ? "?" + text : "";
  }

  /* ------------------------ navigation --------------------------- */

  function switchSection(section) {
    if (!SECTION_TITLES[section]) return;
    state.section = section;

    document.querySelectorAll(".nav-item").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-section") === section);
    });
    document.querySelectorAll(".view").forEach(function (view) {
      view.classList.toggle("active", view.id === "view-" + section);
    });

    el.pageTitle.textContent = SECTION_TITLES[section][0];
    el.pageSubtitle.textContent = SECTION_TITLES[section][1];
    closeSidebar();
    clearGlobalAlert();

    if (section === "overview") loadOverview();
    else if (section === "history") loadHistory();
    else if (section === "analytics") loadAnalytics();
    else if (section === "settings") renderSettings();
  }

  function openSidebar() {
    el.sidebar.classList.add("open");
    el.sidebarOverlay.hidden = false;
  }

  function closeSidebar() {
    el.sidebar.classList.remove("open");
    el.sidebarOverlay.hidden = true;
  }

  /* --------------------------- session --------------------------- */

  function loadSession() {
    return apiGet("/api/admin/session").then(function (data) {
      state.csrfToken = data.csrf_token || "";
      state.username = data.username || "Administrator";
      state.storage = data.storage || null;
      el.adminName.textContent = state.username;
      el.adminAvatar.textContent = state.username.charAt(0) || "A";
      el.settingsUsername.textContent = state.username;
      el.settingsSession.textContent = (data.session_hours || 8) + " hours";
      renderStorageInfo();
    });
  }

  function renderSettings() {
    // Account, session and storage details all come from the session endpoint.
    return loadSession();
  }

  function renderStorageInfo() {
    var storage = state.storage;
    if (!storage) return;
    var backend = storage.backend || "unknown";
    var label = backend === "mongodb-atlas"
      ? "MongoDB Atlas"
      : "Local JSON (temporary)";
    el.sidebarStorageText.textContent = label;
    el.settingsStorageBackend.textContent = label;
    el.settingsStorageDb.textContent = storage.database || "Local file (backend/data/chat_history.json)";
    el.settingsStorageStatus.textContent = storage.connected ? "Connected / available" : "Unavailable";
    el.settingsStorageMessage.textContent = storage.message || "";

    var dot = el.sidebarStatusDot;
    dot.className = "status-dot";
    if (backend === "mongodb-atlas" && storage.connected) dot.classList.add("ok");
    else if (storage.connected) dot.classList.add("warn");
    else dot.classList.add("warn");
  }

  /* -------------------------- categories ------------------------- */

  function loadCategories() {
    return apiGet("/api/legal/categories").then(function (data) {
      state.categories = (data && data.categories) || [];
      var selects = [el.historyCategory, el.exportCategory];
      selects.forEach(function (select) {
        var current = select.value;
        select.innerHTML = '<option value="">All categories</option>';
        state.categories.forEach(function (cat) {
          var option = document.createElement("option");
          option.value = cat.name;
          option.textContent = cat.name + " (" + (cat.question_count || 0) + ")";
          select.appendChild(option);
        });
        select.value = current;
      });
    }).catch(function () {
      // Filters still work without the category list (free-text search).
    });
  }

  /* --------------------------- overview -------------------------- */

  function loadOverview() {
    if (state.loading.overview) return;
    state.loading.overview = true;
    clearGlobalAlert();

    el.statTotalQuestions.textContent = "…";
    el.statTotalSessions.textContent = "…";
    el.statToday.textContent = "…";
    el.statCategories.textContent = "…";
    el.recentActivityBody.innerHTML = '<tr><td colspan="5" class="empty-cell">Loading recent activity…</td></tr>';

    Promise.all([
      apiGet("/api/admin/stats"),
      apiGet("/api/admin/chat-history?limit=5&page=1")
    ]).then(function (results) {
      var stats = results[0];
      var recent = results[1];
      el.statTotalQuestions.textContent = formatNumber(stats.total_questions);
      el.statTotalSessions.textContent = formatNumber(stats.total_sessions);
      el.statToday.textContent = formatNumber(stats.today_questions);
      el.statCategories.textContent = formatNumber(stats.total_categories);
      renderRecent(recent.records || []);
      if (stats.storage) {
        state.storage = stats.storage;
        renderStorageInfo();
      }
    }).catch(function (error) {
      showGlobalAlert(error.message);
      el.recentActivityBody.innerHTML = '<tr><td colspan="5" class="empty-cell">Could not load activity.</td></tr>';
    }).then(function () {
      state.loading.overview = false;
    });
  }

  function renderRecent(records) {
    if (!records.length) {
      el.recentActivityBody.innerHTML = '<tr><td colspan="5" class="empty-cell">No conversations stored yet. Chat history appears here after users ask questions.</td></tr>';
      return;
    }
    el.recentActivityBody.innerHTML = records.map(function (record) {
      return "<tr>" +
        '<td><div class="cell-clamp" title="' + escapeHtml(record.question) + '">' + escapeHtml(record.question) + "</div></td>" +
        '<td><div class="cell-clamp answer" title="' + escapeHtml(record.answer) + '">' + escapeHtml(record.answer) + "</div></td>" +
        "<td>" + (record.category ? '<span class="badge">' + escapeHtml(record.category) + "</span>" : '<span class="badge warn">Uncategorised</span>') + "</td>" +
        '<td class="cell-mono">' + escapeHtml(shortSession(record.session_id)) + "</td>" +
        "<td>" + escapeHtml(record.date) + "<br><span class=\"cell-mono\">" + escapeHtml(record.time) + "</span></td>" +
        "</tr>";
    }).join("");
  }

  function shortSession(sessionId) {
    var text = String(sessionId || "");
    return text.length > 12 ? text.slice(0, 12) + "…" : text;
  }

  /* --------------------------- history --------------------------- */

  function loadHistory() {
    if (state.loading.history) return;
    state.loading.history = true;
    clearGlobalAlert();
    el.historyBody.innerHTML = '<tr><td colspan="7" class="empty-cell">Loading chat history…</td></tr>';

    apiGet("/api/admin/chat-history" + buildQueryString("history"))
      .then(function (data) {
        state.history.page = data.page;
        state.history.limit = data.limit;
        state.history.total = data.total;
        state.history.totalPages = data.total_pages;
        renderHistory(data.records || []);
      })
      .catch(function (error) {
        showGlobalAlert(error.message);
        el.historyBody.innerHTML = '<tr><td colspan="7" class="empty-cell">Could not load chat history.</td></tr>';
      })
      .then(function () {
        state.loading.history = false;
      });
  }

  function renderHistory(records) {
    var filters = buildQueryString("history");
    var hasFilters = filters.indexOf("q=") !== -1 || filters.indexOf("category=") !== -1 ||
      filters.indexOf("from=") !== -1 || filters.indexOf("to=") !== -1;
    el.historySubtitle.textContent = hasFilters
      ? "Filtered results (" + formatNumber(state.history.total) + " matching records)."
      : "All stored conversations (" + formatNumber(state.history.total) + " records).";

    if (!records.length) {
      el.historyBody.innerHTML = '<tr><td colspan="7" class="empty-cell">No records match the selected filters.</td></tr>';
    } else {
      el.historyBody.innerHTML = records.map(function (record) {
        return "<tr>" +
          '<td><div class="cell-clamp" title="' + escapeHtml(record.question) + '">' + escapeHtml(record.question) + "</div></td>" +
          '<td><div class="cell-clamp answer" title="' + escapeHtml(record.answer) + '">' + escapeHtml(record.answer) + "</div></td>" +
          '<td class="cell-mono">' + escapeHtml(shortSession(record.session_id)) + "</td>" +
          "<td>" + (record.category ? '<span class="badge">' + escapeHtml(record.category) + "</span>" : '<span class="badge warn">Uncategorised</span>') + "</td>" +
          "<td>" + escapeHtml(record.date) + "</td>" +
          '<td class="cell-mono">' + escapeHtml(record.time) + "</td>" +
          '<td><button class="view-btn" type="button" data-view-id="' + escapeHtml(record.id) + '">View</button></td>' +
          "</tr>";
      }).join("");
      el.historyBody.querySelectorAll("[data-view-id]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          openDetail(btn.getAttribute("data-view-id"));
        });
      });
    }

    var pages = state.history.totalPages;
    el.historyPagination.hidden = state.history.total === 0;
    el.histPageInfo.textContent = "Page " + state.history.page + " of " + pages +
      " · " + formatNumber(state.history.total) + " records";
    el.histPrev.disabled = state.history.page <= 1;
    el.histNext.disabled = state.history.page >= pages;
  }

  /* --------------------- conversation detail --------------------- */

  function openDetail(recordId) {
    el.modalBody.innerHTML = '<p class="empty-cell">Loading conversation…</p>';
    el.detailModal.hidden = false;
    apiGet("/api/admin/chat-history/" + encodeURIComponent(recordId))
      .then(function (data) {
        var record = data.record || {};
        el.modalBody.innerHTML =
          '<div class="modal-section"><h3>Question</h3><p>' + escapeHtml(record.question) + "</p></div>" +
          '<div class="modal-section answer"><h3>Chatbot answer</h3><p>' + escapeHtml(record.answer) + "</p></div>" +
          '<div class="modal-meta">' +
          metaItem("Category", record.category || "Uncategorised") +
          metaItem("Session ID", record.session_id) +
          metaItem("Timestamp (UTC)", (record.created_at || "").replace("T", " ").replace("Z", "")) +
          metaItem("Intent", record.intent || "—") +
          metaItem("Confidence", record.confidence == null ? "—" : record.confidence) +
          metaItem("Similarity", record.similarity == null ? "—" : record.similarity) +
          metaItem("Matched KB question", record.matched_question || "—") +
          metaItem("Act / section", record.act_name || "—") +
          "</div>";
      })
      .catch(function (error) {
        el.modalBody.innerHTML = '<p class="empty-cell">' + escapeHtml(error.message) + "</p>";
      });
  }

  function metaItem(label, value) {
    return "<div><span>" + escapeHtml(label) + "</span><strong>" + escapeHtml(value) + "</strong></div>";
  }

  function closeDetail() {
    el.detailModal.hidden = true;
    el.modalBody.innerHTML = "";
  }

  /* --------------------------- analytics ------------------------- */

  function loadAnalytics() {
    if (state.loading.analytics) return;
    state.loading.analytics = true;
    clearGlobalAlert();
    el.categoryChart.innerHTML = '<p class="empty-cell">Loading analytics…</p>';
    el.dailyChart.innerHTML = '<p class="empty-cell">Loading analytics…</p>';
    el.topQuestionsBody.innerHTML = '<tr><td colspan="3" class="empty-cell">Loading analytics…</td></tr>';

    apiGet("/api/admin/analytics")
      .then(function (data) {
        renderBars(el.categoryChart, (data.categories || []).map(function (row) {
          return { label: row.category, count: row.count };
        }), "No category data yet.");
        renderBars(el.dailyChart, (data.daily || []).map(function (row) {
          return { label: row.date.slice(5), count: row.count, title: row.date };
        }), "No daily activity yet.");

        var top = data.top_questions || [];
        if (!top.length) {
          el.topQuestionsBody.innerHTML = '<tr><td colspan="3" class="empty-cell">No questions have been repeated yet.</td></tr>';
        } else {
          el.topQuestionsBody.innerHTML = top.map(function (row, index) {
            return "<tr><td>" + (index + 1) + "</td><td>" + escapeHtml(row.question) +
              "</td><td><span class=\"badge\">" + formatNumber(row.count) + "</span></td></tr>";
          }).join("");
        }
      })
      .catch(function (error) {
        showGlobalAlert(error.message);
        el.categoryChart.innerHTML = '<p class="empty-cell">Could not load analytics.</p>';
        el.dailyChart.innerHTML = '<p class="empty-cell">Could not load analytics.</p>';
        el.topQuestionsBody.innerHTML = '<tr><td colspan="3" class="empty-cell">Could not load analytics.</td></tr>';
      })
      .then(function () {
        state.loading.analytics = false;
      });
  }

  function renderBars(container, rows, emptyMessage) {
    if (!rows.length) {
      container.innerHTML = '<p class="empty-cell">' + escapeHtml(emptyMessage) + "</p>";
      return;
    }
    var max = rows.reduce(function (acc, row) { return Math.max(acc, row.count || 0); }, 0) || 1;
    container.innerHTML = rows.map(function (row) {
      var width = Math.max(2, Math.round(((row.count || 0) / max) * 100));
      var title = row.title || row.label;
      return '<div class="bar-row" title="' + escapeHtml(title) + ": " + formatNumber(row.count) + '">' +
        '<span class="bar-label">' + escapeHtml(row.label) + "</span>" +
        '<span class="bar-track"><span class="bar-fill" style="width:' + width + '%"></span></span>' +
        '<span class="bar-count">' + formatNumber(row.count) + "</span>" +
        "</div>";
    }).join("");
  }

  /* ---------------------------- export --------------------------- */

  function downloadExport() {
    clearGlobalAlert();
    var from = el.exportFrom.value;
    var to = el.exportTo.value;
    if (from && to && from > to) {
      showGlobalAlert("The 'From' date must be on or before the 'To' date.");
      return;
    }
    // Same-origin GET: the session cookie is sent by the browser and no CSRF
    // token is required for a read-only download.
    window.location.assign("/api/admin/export" + buildQueryString("export"));
  }

  /* ---------------------------- logout --------------------------- */

  function logout() {
    if (!state.csrfToken) {
      showGlobalAlert("Your security token is missing. Reload the page, then sign out.");
      return;
    }
    fetch("/api/admin/logout", {
      method: "POST",
      credentials: "same-origin",
      cache: "no-store",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
        "X-CSRF-Token": state.csrfToken
      },
      body: "{}"
    }).then(function (response) {
      return response.json().catch(function () { return null; }).then(function () {
        window.location.assign("/admin/login");
      });
    }).catch(function () {
      showGlobalAlert("Could not sign out. Please try again.");
    });
  }

  /* --------------------------- refresh --------------------------- */

  function refreshCurrent() {
    var btn = el.refreshBtn;
    btn.classList.add("spinning");
    btn.disabled = true;
    var tasks = [loadSession()];
    if (state.section === "overview") tasks.push(loadOverview());
    else if (state.section === "history") tasks.push(loadHistory());
    else if (state.section === "analytics") tasks.push(loadAnalytics());
    else if (state.section === "settings") tasks.push(renderSettings());
    Promise.all(tasks).catch(function (error) {
      showGlobalAlert(error.message);
    }).then(function () {
      btn.classList.remove("spinning");
      btn.disabled = false;
    });
  }

  /* ---------------------------- events --------------------------- */

  document.querySelectorAll(".nav-item").forEach(function (btn) {
    btn.addEventListener("click", function () {
      switchSection(btn.getAttribute("data-section"));
    });
  });
  document.querySelectorAll("[data-goto]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      switchSection(btn.getAttribute("data-goto"));
    });
  });

  el.menuToggle.addEventListener("click", openSidebar);
  el.sidebarClose.addEventListener("click", closeSidebar);
  el.sidebarOverlay.addEventListener("click", closeSidebar);

  el.refreshBtn.addEventListener("click", refreshCurrent);
  el.logoutBtn.addEventListener("click", logout);
  el.settingsLogout.addEventListener("click", logout);
  el.globalAlertClose.addEventListener("click", clearGlobalAlert);

  el.historyFilters.addEventListener("submit", function (event) {
    event.preventDefault();
    var from = el.historyFrom.value;
    var to = el.historyTo.value;
    if (from && to && from > to) {
      showGlobalAlert("The 'From' date must be on or before the 'To' date.");
      return;
    }
    state.history.page = 1;
    loadHistory();
  });
  el.historyReset.addEventListener("click", function () {
    el.historySearch.value = "";
    el.historyCategory.value = "";
    el.historyFrom.value = "";
    el.historyTo.value = "";
    state.history.page = 1;
    loadHistory();
  });
  el.histPrev.addEventListener("click", function () {
    if (state.history.page > 1) { state.history.page -= 1; loadHistory(); }
  });
  el.histNext.addEventListener("click", function () {
    if (state.history.page < state.history.totalPages) { state.history.page += 1; loadHistory(); }
  });

  el.exportBtn.addEventListener("click", downloadExport);

  el.modalClose.addEventListener("click", closeDetail);
  el.detailModal.addEventListener("click", function (event) {
    if (event.target === el.detailModal) closeDetail();
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && !el.detailModal.hidden) closeDetail();
  });

  /* ----------------------------- init ---------------------------- */

  loadSession()
    .then(function () {
      return loadCategories();
    })
    .then(function () {
      switchSection("overview");
    })
    .catch(function (error) {
      showGlobalAlert(error.message);
    });
})();
