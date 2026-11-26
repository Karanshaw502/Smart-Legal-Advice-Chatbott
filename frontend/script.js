/* ============================================================
   Smart Legal Advice Chatbot - frontend logic
   Vanilla JavaScript, Fetch API, session-only chat history.
   ============================================================ */

(function () {
  "use strict";

  /* ------------------------------------------------------------------
     1. Configuration and constants
     ------------------------------------------------------------------ */

  // When the page is opened directly (file://) or served by a static
  // server, the Flask API lives on port 5000. When Flask itself serves
  // the frontend, same-origin requests are used.
  var API_BASE = (function () {
    var protocol = window.location.protocol;
    var host = window.location.hostname || "127.0.0.1";
    var port = window.location.port;
    if (protocol === "file:") return "http://127.0.0.1:5000";
    if (port === "5000" || (port === "" && protocol === "http:" && host === "127.0.0.1")) return "";
    return "http://" + host + ":5000";
  })();

  var MAX_INPUT = 1000;
  var MAX_STORED_MESSAGES = 80;
  var STORAGE_SESSION = "slac_session_v1";
  var STORAGE_HISTORY = "slac_history_v1";
  var REQUEST_TIMEOUT = 20000;

  var FALLBACK_CATEGORIES = [
    {
      id: "constitution",
      name: "Constitution & Fundamental Rights",
      description: "Equality, freedom, constitutional remedies and the basic structure of your rights.",
      act_name: "Constitution of India, 1950",
      source_url: "https://www.indiacode.nic.in/",
      starter_question: "What are my fundamental rights under the Constitution of India?",
      question_count: 10
    },
    {
      id: "consumer-protection",
      name: "Consumer Protection Act, 2019",
      description: "Consumer rights, unfair trade practices, refunds and complaint remedies.",
      act_name: "Consumer Protection Act, 2019",
      source_url: "https://consumerhelpline.gov.in/",
      starter_question: "What are my rights as a consumer under the Consumer Protection Act, 2019?",
      question_count: 10
    },
    {
      id: "information-technology",
      name: "Information Technology Act, 2000",
      description: "Electronic records, digital signatures, intermediary duties and cyber offences.",
      act_name: "Information Technology Act, 2000",
      source_url: "https://www.indiacode.nic.in/",
      starter_question: "What does the Information Technology Act, 2000 cover?",
      question_count: 10
    },
    {
      id: "bharatiya-nyaya-sanhita",
      name: "Bharatiya Nyaya Sanhita, 2023",
      description: "Core criminal offences, punishments and general principles of criminal law.",
      act_name: "Bharatiya Nyaya Sanhita, 2023",
      source_url: "https://www.indiacode.nic.in/",
      starter_question: "What is the Bharatiya Nyaya Sanhita, 2023?",
      question_count: 10
    },
    {
      id: "bharatiya-nagarik-suraksha-sanhita",
      name: "Bharatiya Nagarik Suraksha Sanhita, 2023",
      description: "FIRs, investigation, arrest, bail and everyday criminal procedure.",
      act_name: "Bharatiya Nagarik Suraksha Sanhita, 2023",
      source_url: "https://www.indiacode.nic.in/",
      starter_question: "How do I file an FIR under the Bharatiya Nagarik Suraksha Sanhita, 2023?",
      question_count: 10
    },
    {
      id: "cybercrime",
      name: "Cybercrime & Online Fraud",
      description: "UPI fraud, phishing, identity theft, hacking and where to report a cyber incident.",
      act_name: "Information Technology Act, 2000 & Bharatiya Nyaya Sanhita, 2023",
      source_url: "https://www.cybercrime.gov.in/",
      starter_question: "I think I am a victim of online fraud. What should I do?",
      question_count: 10
    },
    {
      id: "womens-rights",
      name: "Women's Legal Rights",
      description: "Dignity, workplace safety, protection from harassment, maintenance and support.",
      act_name: "Multiple Acts protecting women's rights",
      source_url: "https://www.indiacode.nic.in/",
      starter_question: "What legal protection is available against workplace sexual harassment?",
      question_count: 10
    },
    {
      id: "motor-vehicles",
      name: "Motor Vehicles Act, 1988",
      description: "Licences, traffic penalties, insurance and compensation after road accidents.",
      act_name: "Motor Vehicles Act, 1988",
      source_url: "https://www.indiacode.nic.in/",
      starter_question: "What is the penalty for driving without a valid licence?",
      question_count: 10
    },
    {
      id: "right-to-information",
      name: "Right to Information Act, 2005",
      description: "How to request public information, timelines, fees and the appeal process.",
      act_name: "Right to Information Act, 2005",
      source_url: "https://rtionline.gov.in/",
      starter_question: "How do I file a Right to Information application?",
      question_count: 10
    },
    {
      id: "employment-labour",
      name: "Employment & Labour Laws",
      description: "Wages, provident fund, working conditions and workplace grievance remedies.",
      act_name: "Applicable central and state labour laws",
      source_url: "https://www.indiacode.nic.in/",
      starter_question: "What are my rights if my employer does not pay my salary?",
      question_count: 10
    }
  ];

  var FALLBACK_QUESTIONS = [
    { question: "What are my fundamental rights under the Constitution of India?", category: "Constitution & Fundamental Rights" },
    { question: "What can I do if a shop refuses to replace a defective product?", category: "Consumer Protection Act, 2019" },
    { question: "What should I do if my social media account is hacked?", category: "Cybercrime & Online Fraud" },
    { question: "How do I file an FIR at a police station?", category: "Bharatiya Nagarik Suraksha Sanhita, 2023" },
    { question: "What is the punishment for online fraud in India?", category: "Bharatiya Nyaya Sanhita, 2023" },
    { question: "What legal protection is available against workplace sexual harassment?", category: "Women's Legal Rights" },
    { question: "What documents do I need for a driving licence?", category: "Motor Vehicles Act, 1988" },
    { question: "How do I file a Right to Information application online?", category: "Right to Information Act, 2005" },
    { question: "What are my rights if my employer does not pay my salary?", category: "Employment & Labour Laws" },
    { question: "What is the difference between a fundamental right and a legal right?", category: "Constitution & Fundamental Rights" },
    { question: "How can I report a phishing link or fake website?", category: "Cybercrime & Online Fraud" },
    { question: "What is the time limit for filing a consumer complaint?", category: "Consumer Protection Act, 2019" }
  ];

  // Small, dependency-free icon set. Only these trusted strings are
  // inserted with innerHTML; all user and API text uses textContent.
  var ICONS = {
    constitution:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 6.5C10.5 5 8.5 4.5 5 4.8v13.4c3.5-.3 5.5.2 7 1.6 1.5-1.4 3.5-1.9 7-1.6V4.8c-3.5-.3-5.5.2-7 1.7Z"/><path d="M12 6.5v13.3"/></svg>',
    "consumer-protection":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3 19 6v5c0 4.4-3 7.7-7 9-4-1.3-7-4.6-7-9V6l7-3Z"/><path d="m9 12 2 2 4-4"/></svg>',
    "information-technology":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="11.5" rx="2"/><path d="M2 20h20M9.5 16.5 9 20M14.5 16.5l.5 3.5"/></svg>',
    "bharatiya-nyaya-sanhita":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="m14 4 6 6M17 7l-7.5 7.5M12.5 6.5l5 5M4 20l6.5-6.5M3 21l1-1"/></svg>',
    "bharatiya-nagarik-suraksha-sanhita":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4V3h6v1M8.5 9h7M8.5 12.5h7M8.5 16h4"/></svg>',
    cybercrime:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4M12 7.5v3.2"/><circle cx="12" cy="13" r=".7" fill="currentColor" stroke="none"/></svg>',
    "womens-rights":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20.5S4 15.6 4 10.6A4.1 4.1 0 0 1 12 8a4.1 4.1 0 0 1 8 2.6c0 5-8 9.9-8 9.9Z"/></svg>',
    "motor-vehicles":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4 16l1.6-5A2.4 2.4 0 0 1 8 9h8a2.4 2.4 0 0 1 2.4 2L20 16"/><path d="M3 16h18M5 16v2M19 16v2"/><circle cx="7" cy="18" r="1"/><circle cx="17" cy="18" r="1"/></svg>',
    "right-to-information":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5Z"/><path d="M14 3v5h5"/><circle cx="11.5" cy="13.5" r="2.4"/><path d="m13.4 15.4 1.6 1.6"/></svg>',
    "employment-labour":
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2M3 12h18M10 12v2h4v-2"/></svg>',
    default:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18M6 21h12M7.5 7h9M7.5 7 5 12h5L7.5 7ZM16.5 7 14 12h5l-2.5-5Z"/></svg>',
    arrow:
      '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 10h12M11 5l5 5-5 5"/></svg>',
    external:
      '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M11 4h5v5M16 4l-7 7M9 5H5.5A1.5 1.5 0 0 0 4 6.5v8A1.5 1.5 0 0 0 5.5 16h8a1.5 1.5 0 0 0 1.5-1.5V11"/></svg>',
    bot:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18M6 21h12M7.5 7h9M7.5 7 5 12h5L7.5 7ZM16.5 7 14 12h5l-2.5-5Z"/></svg>'
  };

  /* ------------------------------------------------------------------
     2. State and DOM references
     ------------------------------------------------------------------ */

  var state = {
    view: "home",
    categories: FALLBACK_CATEGORIES.slice(),
    questions: FALLBACK_QUESTIONS.slice(),
    messages: [],
    sessionId: "",
    pending: false,
    backendOnline: null,
    requestSeq: 0,
    clearArmed: false
  };

  var $ = function (selector, scope) {
    return (scope || document).querySelector(selector);
  };

  var homeView = $("#homeView");
  var chatView = $("#chatView");
  var chatMessages = $("#chatMessages");
  var chatForm = $("#chatForm");
  var chatInput = $("#chatInput");
  var sendBtn = $("#sendBtn");
  var charCount = $("#charCount");
  var clearChatBtn = $("#clearChatBtn");
  var clearLabel = $("#clearLabel");
  var categoryGrid = $("#categoryGrid");
  var sidebarCategories = $("#sidebarCategories");
  var sidebarSuggestions = $("#sidebarSuggestions");
  var composerSuggestions = $("#composerSuggestions");
  var statusDot = $("#statusDot");
  var serverStatus = $("#serverStatus");
  var offlineNotice = $("#offlineNotice");
  var chatContext = $("#chatContext");
  var currentTopic = $("#currentTopic");
  var navToggle = $("#navToggle");
  var siteNav = $("#siteNav");
  var toastEl = $("#toast");
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var typingEl = null;
  var clearArmTimer = null;
  var toastTimer = null;
  var toastHideTimer = null;

  /* ------------------------------------------------------------------
     3. Small helpers
     ------------------------------------------------------------------ */

  function createEl(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function isNonEmptyString(value) {
    return typeof value === "string" && value.trim().length > 0;
  }

  function asString(value) {
    if (typeof value === "string") return value.trim();
    if (typeof value === "number") return String(value);
    return "";
  }

  function asNumber(value) {
    if (value === null || value === undefined || value === "") return null;
    var n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function toPercent(value) {
    var n = Number(value);
    if (!Number.isFinite(n)) return null;
    if (n <= 1) n = n * 100;
    return Math.max(0, Math.min(100, Math.round(n)));
  }

  function isValidUrl(url) {
    return typeof url === "string" && /^https?:\/\/[^\s]+$/i.test(url.trim());
  }

  function uniqueQuestions(list, limit) {
    var seen = Object.create(null);
    var out = [];
    (list || []).forEach(function (item) {
      var text = typeof item === "string" ? item : item && item.question;
      if (!isNonEmptyString(text)) return;
      var key = text.trim().toLowerCase();
      if (seen[key]) return;
      seen[key] = true;
      out.push(text.trim());
    });
    return out.slice(0, limit || out.length);
  }

  function toast(message) {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.hidden = false;
    // Force a frame so the transition runs when the element was hidden.
    window.requestAnimationFrame(function () {
      toastEl.classList.add("is-visible");
    });
    window.clearTimeout(toastTimer);
    window.clearTimeout(toastHideTimer);
    toastTimer = window.setTimeout(function () {
      toastEl.classList.remove("is-visible");
      toastHideTimer = window.setTimeout(function () {
        toastEl.hidden = true;
      }, 220);
    }, 3400);
  }

  /* ------------------------------------------------------------------
     4. Session and chat history persistence
     ------------------------------------------------------------------ */

  function generateSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return "sess-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
  }

  function loadSessionId() {
    var existing = null;
    try {
      existing = window.sessionStorage.getItem(STORAGE_SESSION);
    } catch (err) {
      existing = null;
    }
    if (isNonEmptyString(existing)) return existing;
    var fresh = generateSessionId();
    try {
      window.sessionStorage.setItem(STORAGE_SESSION, fresh);
    } catch (err) {
      /* Private mode or storage disabled: the session simply lasts for the page. */
    }
    return fresh;
  }

  function resetSessionId() {
    state.sessionId = generateSessionId();
    try {
      window.sessionStorage.setItem(STORAGE_SESSION, state.sessionId);
    } catch (err) {
      /* Ignore storage errors. */
    }
  }

  function readHistory() {
    var raw = null;
    try {
      raw = window.sessionStorage.getItem(STORAGE_HISTORY);
    } catch (err) {
      return [];
    }
    if (!raw) return [];
    try {
      var parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed.filter(function (msg) {
        return msg && (msg.role === "user" || msg.role === "bot") && typeof msg.text === "string";
      }).slice(-MAX_STORED_MESSAGES);
    } catch (err) {
      return [];
    }
  }

  function persistHistory() {
    try {
      if (!state.messages.length) {
        window.sessionStorage.removeItem(STORAGE_HISTORY);
        return;
      }
      var trimmed = state.messages.slice(-MAX_STORED_MESSAGES);
      window.sessionStorage.setItem(STORAGE_HISTORY, JSON.stringify(trimmed));
    } catch (err) {
      /* Storage may be full or disabled; the live chat still works. */
    }
  }

  /* ------------------------------------------------------------------
     5. API access
     ------------------------------------------------------------------ */

  function apiFetch(path, options) {
    options = options || {};
    var controller = new AbortController();
    var timer = window.setTimeout(function () {
      controller.abort();
    }, options.timeout || REQUEST_TIMEOUT);

    var headers = { Accept: "application/json" };
    if (options.body) headers["Content-Type"] = "application/json";

    return fetch(API_BASE + path, {
      method: options.method || "GET",
      headers: headers,
      body: options.body,
      signal: controller.signal,
      mode: "cors"
    }).then(function (response) {
      return response.json().catch(function () {
        return null;
      }).then(function (data) {
        if (!response.ok) {
          var message =
            data && data.error && data.error.message
              ? data.error.message
              : "Request failed with status " + response.status + ".";
          var error = new Error(message);
          error.status = response.status;
          error.code = data && data.error && data.error.code ? data.error.code : "HTTP_ERROR";
          throw error;
        }
        return data || {};
      });
    }).catch(function (error) {
      if (error && error.name === "AbortError") {
        var timeoutError = new Error("The server took too long to respond.");
        timeoutError.code = "TIMEOUT";
        throw timeoutError;
      }
      if (!error.status) {
        var networkError = new Error("Could not reach the backend server.");
        networkError.code = "NETWORK";
        throw networkError;
      }
      throw error;
    }).finally(function () {
      window.clearTimeout(timer);
    });
  }

  function setStatus(kind, text) {
    state.backendOnline = kind === "online";
    if (statusDot) {
      statusDot.className =
        "status-dot " +
        (kind === "online"
          ? "is-online"
          : kind === "offline"
          ? "is-offline"
          : kind === "degraded"
          ? "is-degraded"
          : "is-unknown");
    }
    if (serverStatus) serverStatus.textContent = text;
    if (offlineNotice) offlineNotice.hidden = kind !== "offline";
  }

  /* ------------------------------------------------------------------
     6. Categories and sample questions
     ------------------------------------------------------------------ */

  function normalizeCategories(payload) {
    var list = Array.isArray(payload) ? payload : payload && payload.categories;
    if (!Array.isArray(list) || !list.length) return null;
    return list.map(function (raw, index) {
      if (!raw || typeof raw !== "object") return null;
      var fallback =
        FALLBACK_CATEGORIES.filter(function (c) {
          return c.id === raw.id;
        })[0] || FALLBACK_CATEGORIES[index] || {};
      var name = asString(raw.name || raw.title || fallback.name) || "Legal category";
      return {
        id: asString(raw.id) || fallback.id || "category-" + (index + 1),
        name: name,
        description: asString(raw.description || fallback.description),
        act_name: asString(raw.act_name || raw.act || fallback.act_name),
        source_url: asString(raw.source_url || fallback.source_url),
        starter_question:
          asString(raw.starter_question || raw.sample_question) ||
          fallback.starter_question ||
          "Tell me about " + name + ".",
        question_count: asNumber(raw.question_count || raw.count) || fallback.question_count || 0
      };
    }).filter(function (category) {
      return category !== null;
    });
  }

  function normalizeQuestions(payload) {
    var list = Array.isArray(payload) ? payload : payload && payload.questions;
    if (!Array.isArray(list)) return [];
    return list.map(function (item) {
      if (typeof item === "string") return { question: item, category: "" };
      if (!item || typeof item !== "object") return null;
      return {
        question: asString(item.question || item.text),
        category: asString(item.category)
      };
    }).filter(function (item) {
      return item && item.question;
    });
  }

  function renderCategories() {
    if (!categoryGrid) return;
    categoryGrid.replaceChildren();
    if (!state.categories.length) {
      categoryGrid.appendChild(createEl("p", "loading-note", "No legal categories available."));
      return;
    }

    state.categories.forEach(function (category) {
      var card = createEl("article", "category-card");
      var top = createEl("div", "category-top");

      var icon = createEl("span", "category-icon");
      icon.setAttribute("aria-hidden", "true");
      icon.innerHTML = ICONS[category.id] || ICONS.default;
      top.appendChild(icon);

      if (category.question_count > 0) {
        top.appendChild(createEl("span", "category-count", category.question_count + " Q&A"));
      } else {
        top.appendChild(createEl("span", "category-count", "Legal guide"));
      }
      card.appendChild(top);

      card.appendChild(createEl("h3", "", category.name));
      card.appendChild(createEl("p", "category-desc", category.description));

      var foot = createEl("div", "category-foot");
      foot.appendChild(createEl("span", "category-act", category.act_name));
      var ask = createEl("button", "category-ask");
      ask.type = "button";
      ask.dataset.question = category.starter_question;
      ask.innerHTML = "Ask" + ICONS.arrow;
      ask.setAttribute("aria-label", "Ask about " + category.name);
      foot.appendChild(ask);
      card.appendChild(foot);

      categoryGrid.appendChild(card);
    });
  }

  function renderSidebarCategories() {
    if (!sidebarCategories) return;
    sidebarCategories.replaceChildren();
    if (!state.categories.length) {
      var placeholder = createEl("li", "sidebar-placeholder", "No categories available.");
      sidebarCategories.appendChild(placeholder);
      return;
    }
    state.categories.forEach(function (category) {
      var li = document.createElement("li");
      var button = createEl("button", "sidebar-cat", category.name);
      button.type = "button";
      button.dataset.question = category.starter_question;
      button.title = category.act_name || category.name;
      li.appendChild(button);
      sidebarCategories.appendChild(li);
    });
  }

  function renderSidebarSuggestions() {
    if (!sidebarSuggestions) return;
    sidebarSuggestions.replaceChildren();
    var questions = uniqueQuestions(state.questions, 8);
    if (!questions.length) {
      sidebarSuggestions.appendChild(
        createEl("span", "sidebar-placeholder", "No sample questions available.")
      );
      return;
    }
    questions.forEach(function (question) {
      var button = createEl("button", "sidebar-suggestion", question);
      button.type = "button";
      button.dataset.question = question;
      sidebarSuggestions.appendChild(button);
    });
  }

  function renderComposerSuggestions() {
    if (!composerSuggestions) return;
    composerSuggestions.replaceChildren();
    uniqueQuestions(state.questions, 4).forEach(function (question) {
      var chip = createEl("button", "suggestion-chip", question);
      chip.type = "button";
      chip.dataset.question = question;
      composerSuggestions.appendChild(chip);
    });
  }

  function refreshData(fromRetry) {
    setStatus("unknown", "Checking backend\u2026");

    var requests = [
      apiFetch("/api/legal/categories"),
      apiFetch("/api/legal/questions?limit=30"),
      apiFetch("/api/health")
    ];

    return Promise.allSettled(requests).then(function (results) {
      var categoriesLoaded = false;
      var questionsLoaded = false;
      var health = null;

      if (results[0].status === "fulfilled") {
        var categories = normalizeCategories(results[0].value);
        if (categories) {
          state.categories = categories;
          categoriesLoaded = true;
        }
      }

      if (results[1].status === "fulfilled") {
        var questions = normalizeQuestions(results[1].value);
        if (questions.length) {
          state.questions = questions;
          questionsLoaded = true;
        }
      }

      if (results[2].status === "fulfilled") {
        health = results[2].value || {};
      }

      renderCategories();
      renderSidebarCategories();
      renderSidebarSuggestions();
      renderComposerSuggestions();

      if (health && health.ready === false) {
        setStatus("degraded", "Backend online \u00b7 AI engine not ready");
        if (fromRetry) {
          toast("The server is reachable, but the AI engine is not ready. Check the backend console.");
        }
      } else if (categoriesLoaded || questionsLoaded) {
        var records = health
          ? asNumber(health.kb_records || health.records || health.total_records)
          : null;
        setStatus(
          "online",
          records ? "Connected \u00b7 " + records + " Q&A records" : "Backend connected"
        );
        if (fromRetry) toast("Backend connected.");
      } else {
        setStatus("offline", "Backend offline");
        if (fromRetry) {
          toast("Still offline. Start the Flask server and try again.");
        }
      }
    });
  }

  /* ------------------------------------------------------------------
     7. View navigation
     ------------------------------------------------------------------ */

  function closeNav() {
    if (!siteNav || !navToggle) return;
    siteNav.classList.remove("is-open");
    navToggle.setAttribute("aria-expanded", "false");
    navToggle.setAttribute("aria-label", "Open navigation menu");
  }

  function scrollToSection(id) {
    var target = document.getElementById(id);
    if (!target) return;
    var header = document.getElementById("siteHeader");
    var offset = (header ? header.offsetHeight : 72) + 18;
    var top = target.getBoundingClientRect().top + window.pageYOffset - offset;
    window.scrollTo({
      top: Math.max(0, top),
      behavior: reduceMotion ? "auto" : "smooth"
    });
  }

  function switchView(view, options) {
    options = options || {};
    var updateHash = options.updateHash !== false;
    var shouldScroll = options.scroll !== false;

    if (state.view === view) {
      if (!shouldScroll) return;
      if (view === "chat") {
        scrollChatToBottom("auto");
      } else {
        window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
      }
      return;
    }

    state.view = view;

    if (homeView) homeView.hidden = view !== "home";
    if (chatView) chatView.hidden = view !== "chat";
    document.body.classList.toggle("chat-open", view === "chat");

    var navLinks = document.querySelectorAll(".nav-link");
    Array.prototype.forEach.call(navLinks, function (link) {
      link.classList.toggle("is-active", link.dataset.viewLink === view);
    });

    if (updateHash) {
      try {
        window.history.replaceState(null, "", "#" + view);
      } catch (err) {
        /* file:// may restrict history updates; navigation still works. */
      }
    }

    if (view === "chat") {
      window.requestAnimationFrame(function () {
        scrollChatToBottom("auto");
        if (window.matchMedia("(min-width: 861px)").matches && chatInput) {
          chatInput.focus({ preventScroll: true });
        }
      });
    } else if (shouldScroll) {
      window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
    }
  }

  /* ------------------------------------------------------------------
     8. Chat rendering
     ------------------------------------------------------------------ */

  function createBotAvatar() {
    var avatar = createEl("div", "msg-avatar");
    avatar.setAttribute("aria-hidden", "true");
    avatar.innerHTML = ICONS.bot;
    return avatar;
  }

  function scrollChatToBottom(behavior) {
    if (!chatMessages) return;
    window.requestAnimationFrame(function () {
      chatMessages.scrollTo({
        top: chatMessages.scrollHeight,
        behavior: behavior || (reduceMotion ? "auto" : "smooth")
      });
    });
  }

  function buildMeta(meta, bubble) {
    var wrap = createEl("div", "bubble-meta");

    if (isNonEmptyString(meta.category)) {
      wrap.appendChild(createEl("span", "pill pill-category", meta.category));
    }

    if (isNonEmptyString(meta.act_name) || isValidUrl(meta.source_url)) {
      var sourceWrap = createEl("span", "bubble-source");
      if (isNonEmptyString(meta.act_name)) {
        sourceWrap.appendChild(createEl("span", "bubble-act", "Act: " + meta.act_name));
      }
      if (isValidUrl(meta.source_url)) {
        var link = document.createElement("a");
        link.className = "source-link";
        link.href = meta.source_url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.setAttribute("aria-label", "Open the official legal source in a new tab");
        link.innerHTML = "Official source" + ICONS.external;
        sourceWrap.appendChild(link);
      }
      wrap.appendChild(sourceWrap);
    }

    var percent = toPercent(meta.confidence);
    if (percent !== null) {
      var confidence = createEl("span", "confidence" + (percent < 50 ? " is-low" : ""));
      var track = createEl("span", "confidence-track");
      var bar = document.createElement("i");
      bar.style.width = Math.max(2, percent) + "%";
      track.appendChild(bar);
      confidence.appendChild(track);
      confidence.appendChild(document.createTextNode(percent + "% confidence"));
      wrap.appendChild(confidence);
    }

    if (wrap.childNodes.length) {
      bubble.appendChild(wrap);
    }
  }

  function buildWhy(meta, bubble) {
    var similarity = toPercent(meta.similarity);

    if (
      !isNonEmptyString(meta.matched_question) &&
      similarity === null &&
      toPercent(meta.confidence) === null &&
      (!meta.related_concepts || !meta.related_concepts.length)
    ) {
      return;
    }

    var details = document.createElement("details");
    details.className = "why";
    var summary = document.createElement("summary");
    summary.textContent = "Why this answer?";
    details.appendChild(summary);

    var grid = createEl("div", "why-grid");

    if (isNonEmptyString(meta.matched_question)) {
      var matched = createEl("div");
      matched.appendChild(createEl("span", "", "Matched question"));
      matched.appendChild(createEl("p", "", meta.matched_question));
      grid.appendChild(matched);
    }

    if (similarity !== null) {
      var sim = createEl("div");
      sim.appendChild(createEl("span", "", "TF-IDF similarity"));
      sim.appendChild(createEl("p", "", similarity + "%"));
      grid.appendChild(sim);
    }

    if (toPercent(meta.confidence) !== null) {
      var conf = createEl("div");
      conf.appendChild(createEl("span", "", "Final confidence"));
      conf.appendChild(createEl("p", "", toPercent(meta.confidence) + "%"));
      grid.appendChild(conf);
    }

    if (meta.related_concepts && meta.related_concepts.length) {
      var related = createEl("div");
      related.appendChild(createEl("span", "", "Related concepts"));
      var tags = createEl("p", "why-concepts");
      meta.related_concepts.slice(0, 6).forEach(function (concept) {
        tags.appendChild(createEl("em", "", concept));
      });
      related.appendChild(tags);
      grid.appendChild(related);
    }

    details.appendChild(grid);
    bubble.appendChild(details);
  }

  function buildBotMessage(message) {
    var row = createEl("div", "msg-row msg-bot");
    row.appendChild(createBotAvatar());

    var main = createEl("div", "msg-main");
    var bubble = createEl(
      "div",
      "bubble bubble-bot" + (message.error ? " bubble-error" : "")
    );

    var text = createEl("p", "bubble-text" + (message.error ? " is-error" : ""), message.text);
    bubble.appendChild(text);

    var meta = message.meta || {};

    if (isNonEmptyString(meta.clarification)) {
      bubble.appendChild(createEl("div", "clarification", meta.clarification));
    }

    if (!message.error) {
      buildMeta(meta, bubble);
      buildWhy(meta, bubble);
    }

    main.appendChild(bubble);

    var suggestions = Array.isArray(message.suggestions)
      ? message.suggestions.filter(isNonEmptyString).slice(0, 4)
      : [];
    if (suggestions.length) {
      var chips = createEl("div", "bubble-suggestions");
      suggestions.forEach(function (question) {
        var chip = createEl("button", "suggestion-chip", question);
        chip.type = "button";
        chip.dataset.question = question;
        chips.appendChild(chip);
      });
      main.appendChild(chips);
    }

    row.appendChild(main);
    return row;
  }

  function buildUserMessage(message) {
    var row = createEl("div", "msg-row msg-user");
    var main = createEl("div", "msg-main");
    var bubble = createEl("div", "bubble bubble-user");
    bubble.appendChild(createEl("p", "bubble-text", message.text));
    main.appendChild(bubble);
    row.appendChild(main);
    return row;
  }

  function appendMessageNode(message, animate) {
    if (!chatMessages) return null;
    var node =
      message.role === "user" ? buildUserMessage(message) : buildBotMessage(message);
    if (!animate) node.classList.add("is-instant");
    chatMessages.appendChild(node);
    return node;
  }

  function addMessage(message, options) {
    options = options || {};
    var animate = options.animate !== false;

    state.messages.push(message);
    if (state.messages.length > MAX_STORED_MESSAGES) {
      state.messages = state.messages.slice(-MAX_STORED_MESSAGES);
    }

    appendMessageNode(message, animate);
    if (options.save !== false) persistHistory();
    scrollChatToBottom(animate ? "smooth" : "auto");
  }

  function welcomeMessage() {
    var suggestions = uniqueQuestions(state.questions, 4);
    return {
      role: "bot",
      welcome: true,
      text:
        "Namaste! I am the Smart Legal Assistant. I can explain basic Indian law in simple English " +
        "and point you to the Act and an official government source.\n\n" +
        "Ask me about fundamental rights, consumer complaints, cyber fraud, FIRs, women's legal " +
        "rights, motor vehicles, RTI or workplace issues. If I am not confident about a question, " +
        "I will say so instead of guessing.",
      meta: {},
      suggestions: suggestions
    };
  }

  function seedChat() {
    if (!chatMessages) return;
    var saved = readHistory();
    if (saved.length) {
      state.messages = saved;
      saved.forEach(function (message) {
        appendMessageNode(message, false);
      });
      scrollChatToBottom("auto");
    } else {
      addMessage(welcomeMessage(), { animate: false });
    }
  }

  function updateContext(meta) {
    if (!chatContext || !currentTopic) return;
    var label = isNonEmptyString(meta.category) ? meta.category : "";
    if (isNonEmptyString(meta.act_name) && meta.act_name !== label) {
      label = label ? label + " \u00b7 " + meta.act_name : meta.act_name;
    }
    if (!label) return;
    currentTopic.textContent = label;
    chatContext.hidden = false;
  }

  /* ------------------------------------------------------------------
     9. Normalising chatbot replies
     ------------------------------------------------------------------ */

  function normalizeSuggestions(value) {
    if (!Array.isArray(value)) return [];
    return value.map(function (item) {
      if (typeof item === "string") return item.trim();
      if (item && typeof item === "object") return asString(item.question || item.text);
      return "";
    }).filter(isNonEmptyString).slice(0, 4);
  }

  function normalizeReply(data) {
    data = data || {};
    var meta = {
      category: asString(data.category),
      act_name: asString(data.act_name || data.act),
      source_url: asString(data.source_url || data.source),
      confidence: asNumber(data.confidence),
      similarity: asNumber(
        data.similarity !== undefined ? data.similarity : data.tfidf_similarity
      ),
      matched_question: asString(data.matched_question),
      related_concepts: Array.isArray(data.related_concepts)
        ? data.related_concepts.filter(isNonEmptyString).slice(0, 8)
        : [],
      fallback: Boolean(data.fallback),
      clarification: isNonEmptyString(data.clarification) ? data.clarification : ""
    };

    var text = asString(data.reply || data.answer);
    if (!text) {
      text = "I received an empty response from the server. Please try rephrasing your question.";
    }

    return {
      role: "bot",
      text: text,
      meta: meta,
      suggestions: normalizeSuggestions(data.suggestions)
    };
  }

  function errorReply(error) {
    if (error && (error.code === "NETWORK" || error.code === "TIMEOUT")) {
      return (
        "I could not reach the legal knowledge server. Please make sure the Flask backend is " +
        "running on http://127.0.0.1:5000 and then try your question again."
      );
    }
    if (error && error.code === "CHATBOT_NOT_READY") {
      return (
        "The backend is running, but its AI engine is not ready yet. The knowledge base or an " +
        "NLP component still needs to be set up. Please check the backend console or the " +
        "/api/health endpoint, then restart the server."
      );
    }
    if (error && error.code === "INVALID_INPUT") {
      return "That question could not be processed. Please rewrite it as a complete sentence and try again.";
    }
    return (
      "Something went wrong while analysing your question" +
      (error && error.message ? " (" + error.message + ")" : "") +
      ". Please try again in a moment."
    );
  }

  /* ------------------------------------------------------------------
     10. Sending a message
     ------------------------------------------------------------------ */

  function showTyping() {
    if (!chatMessages || typingEl) return;
    typingEl = createEl("div", "msg-row msg-bot is-instant");
    typingEl.id = "typingIndicator";
    typingEl.appendChild(createBotAvatar());

    var main = createEl("div", "msg-main");
    var bubble = createEl("div", "bubble bubble-bot typing-bubble");
    var dots = createEl("span", "typing-dots");
    dots.setAttribute("aria-hidden", "true");
    dots.appendChild(document.createElement("i"));
    dots.appendChild(document.createElement("i"));
    dots.appendChild(document.createElement("i"));
    bubble.appendChild(dots);
    bubble.appendChild(createEl("span", "typing-label", "Analysing your question\u2026"));

    main.appendChild(bubble);
    typingEl.appendChild(main);
    chatMessages.appendChild(typingEl);
    scrollChatToBottom("smooth");
  }

  function hideTyping() {
    if (typingEl && typingEl.parentNode) typingEl.parentNode.removeChild(typingEl);
    typingEl = null;
  }

  function setPending(pending) {
    state.pending = pending;
    if (!sendBtn || !chatInput) return;
    sendBtn.classList.toggle("is-loading", pending);
    sendBtn.disabled = pending || !chatInput.value.trim();
    sendBtn.setAttribute("aria-label", pending ? "Waiting for the answer" : "Send message");
  }

  function updateComposer() {
    if (!chatInput) return;
    var length = chatInput.value.length;
    if (charCount) charCount.textContent = length + " / " + MAX_INPUT;
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 132) + "px";
    if (sendBtn) sendBtn.disabled = state.pending || !chatInput.value.trim();
  }

  function clearComposer() {
    if (!chatInput) return;
    chatInput.value = "";
    updateComposer();
  }

  function sendMessage(rawText) {
    var text = asString(rawText);
    if (!text) {
      toast("Please type a legal question first.");
      if (chatInput) chatInput.focus();
      return;
    }
    if (text.length > MAX_INPUT) {
      toast("Please keep your question under " + MAX_INPUT + " characters.");
      return;
    }
    if (state.pending) {
      toast("Please wait for the current answer.");
      return;
    }

    if (state.view !== "chat") switchView("chat");

    var requestId = ++state.requestSeq;

    addMessage({ role: "user", text: text });
    clearComposer();
    setPending(true);
    showTyping();

    apiFetch("/api/chat", {
      method: "POST",
      body: JSON.stringify({ message: text, session_id: state.sessionId })
    }).then(function (data) {
      if (requestId !== state.requestSeq) return;
      hideTyping();

      var reply = normalizeReply(data);
      addMessage(reply);

      if (reply.meta && (reply.meta.category || reply.meta.act_name)) {
        updateContext(reply.meta);
      }
      if (state.backendOnline !== true) {
        setStatus("online", "Backend connected");
      }
    }).catch(function (error) {
      if (requestId !== state.requestSeq) return;
      hideTyping();

      if (error.code === "NETWORK" || error.code === "TIMEOUT") {
        setStatus("offline", "Backend offline");
      }

      addMessage({
        role: "bot",
        error: true,
        text: errorReply(error),
        suggestions: uniqueQuestions(state.questions, 3)
      });
    }).finally(function () {
      if (requestId === state.requestSeq) setPending(false);
    });
  }

  /* ------------------------------------------------------------------
     11. Clear chat
     ------------------------------------------------------------------ */

  function disarmClear() {
    if (!clearChatBtn) return;
    state.clearArmed = false;
    clearChatBtn.classList.remove("is-armed");
    if (clearLabel) clearLabel.textContent = "Clear chat";
  }

  function clearChat() {
    window.clearTimeout(clearArmTimer);
    disarmClear();

    // Invalidate any answer that is still in flight.
    state.requestSeq += 1;
    hideTyping();

    state.messages = [];
    persistHistory();
    resetSessionId();

    if (chatMessages) chatMessages.replaceChildren();
    if (chatContext) chatContext.hidden = true;
    if (currentTopic) currentTopic.textContent = "";
    setPending(false);

    addMessage(welcomeMessage(), { animate: false });
    clearComposer();
    if (chatInput) chatInput.focus();
    toast("Chat cleared. A new session has started.");
  }

  /* ------------------------------------------------------------------
     12. Event wiring
     ------------------------------------------------------------------ */

  function bindEvents() {
    // Delegated navigation and suggested-question clicks.
    document.addEventListener("click", function (event) {
      var viewLink = event.target.closest("[data-view-link]");
      if (viewLink) {
        event.preventDefault();
        closeNav();
        switchView(viewLink.dataset.viewLink);
        return;
      }

      var scrollLink = event.target.closest("[data-scroll-link]");
      if (scrollLink) {
        event.preventDefault();
        closeNav();
        var targetId = scrollLink.dataset.scrollLink;
        if (state.view !== "home") {
          switchView("home", { scroll: false });
          window.setTimeout(function () {
            scrollToSection(targetId);
          }, 80);
        } else {
          scrollToSection(targetId);
        }
        return;
      }

      var ask = event.target.closest("[data-question]");
      if (ask) {
        event.preventDefault();
        closeNav();
        sendMessage(ask.dataset.question);
        return;
      }

      if (!event.target.closest(".site-header")) closeNav();
    });

    if (navToggle) {
      navToggle.addEventListener("click", function (event) {
        event.stopPropagation();
        var isOpen = siteNav.classList.toggle("is-open");
        navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
        navToggle.setAttribute("aria-label", isOpen ? "Close navigation menu" : "Open navigation menu");
      });
    }

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape") closeNav();
    });

    window.addEventListener("resize", function () {
      if (window.innerWidth > 900) closeNav();
    });

    window.addEventListener("hashchange", function () {
      var hash = window.location.hash.replace("#", "");
      if (hash === "chat") {
        switchView("chat", { updateHash: false });
      } else if (hash === "home" || hash === "") {
        switchView("home", { updateHash: false });
      }
    });

    if (chatForm) {
      chatForm.addEventListener("submit", function (event) {
        event.preventDefault();
        sendMessage(chatInput.value);
      });
    }

    if (chatInput) {
      chatInput.addEventListener("input", updateComposer);
      chatInput.addEventListener("keydown", function (event) {
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
          event.preventDefault();
          if (!sendBtn.disabled) chatForm.requestSubmit();
        }
      });
    }

    if (clearChatBtn) {
      clearChatBtn.addEventListener("click", function () {
        if (!state.clearArmed) {
          state.clearArmed = true;
          clearChatBtn.classList.add("is-armed");
          if (clearLabel) clearLabel.textContent = "Click again to clear";
          window.clearTimeout(clearArmTimer);
          clearArmTimer = window.setTimeout(disarmClear, 3200);
          return;
        }
        clearChat();
      });
    }

    var retryBtn = $("#retryBtn");
    var offlineRetryBtn = $("#offlineRetryBtn");
    if (retryBtn) {
      retryBtn.addEventListener("click", function () {
        refreshData(true);
      });
    }
    if (offlineRetryBtn) {
      offlineRetryBtn.addEventListener("click", function () {
        refreshData(true);
      });
    }

    // Keep the chat pinned to the newest message while the viewport changes.
    window.addEventListener("orientationchange", function () {
      if (state.view === "chat") {
        window.setTimeout(function () {
          scrollChatToBottom("auto");
        }, 250);
      }
    });
  }

  /* ------------------------------------------------------------------
     13. Initialisation
     ------------------------------------------------------------------ */

  function init() {
    var yearEl = $("#year");
    if (yearEl) yearEl.textContent = String(new Date().getFullYear());

    state.sessionId = loadSessionId();

    renderCategories();
    renderSidebarCategories();
    renderSidebarSuggestions();
    renderComposerSuggestions();
    seedChat();
    updateComposer();
    setPending(false);
    bindEvents();

    // Deep link support: #chat opens the chatbot directly.
    if (window.location.hash.replace("#", "") === "chat") {
      switchView("chat", { updateHash: false, scroll: false });
    }

    refreshData(false).catch(function () {
      setStatus("offline", "Backend offline");
    });
  }

  init();
})();
