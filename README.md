# Smart Legal Advice Chatbot

An offline, AI-powered chatbot that explains basic Indian law in simple English.
It is a B.Tech CSE (AI & ML) academic project built with a **hybrid NLP pipeline**:
NLTK preprocessing, TF-IDF retrieval with cosine similarity, a semantic network,
rule-based reasoning and a curated JSON knowledge base of **137 legal records**
covering **10 categories**.

The chatbot never invents a legal answer. It only replies when a question can be
confidently matched to a verified record; otherwise it asks for more detail or
falls back to topic suggestions.

> **Disclaimer**
>
> This chatbot provides general legal information for educational purposes only. It does not provide professional legal advice. Please consult a qualified lawyer for advice regarding your specific legal situation.

---

## Table of contents

1. [Features](#features)
2. [Technology stack](#technology-stack)
3. [How it works](#how-it-works)
4. [Project structure](#project-structure)
5. [Requirements](#requirements)
6. [Installation on Windows 10/11](#installation-on-windows-1011)
7. [Running the project](#running-the-project)
8. [Configuration](#configuration)
9. [MongoDB Atlas setup](#mongodb-atlas-setup)
10. [Admin credentials](#admin-credentials)
11. [Admin login and dashboard](#admin-login-and-dashboard)
12. [Privacy and data handling](#privacy-and-data-handling)
13. [REST API](#rest-api)
14. [Knowledge base](#knowledge-base)
15. [Sample questions](#sample-questions)
16. [Testing and verification](#testing-and-verification)
17. [Troubleshooting](#troubleshooting)
18. [Limitations and safety](#limitations-and-safety)
19. [Data sources](#data-sources)
20. [Disclaimer](#disclaimer)

---

## Features

**Chat experience**

- Professional, responsive home page plus a ChatGPT-style chat view.
- Typing indicator while the backend is thinking, and clear loading/error states.
- Every answer shows its **category**, **Act name**, **official source link**,
  **confidence score** and related concepts, with a collapsible "Why this answer?" panel.
- Clickable follow-up suggestions after every reply, including fallbacks.
- Session-only chat history, "clear chat" support and automatic new session.
- Multi-turn context: short follow-ups such as "what about a second appeal?" stay on topic.
- Fully mobile-friendly layout with an accessible navigation menu and keyboard support.

**Language understanding**

- Lowercasing, Unicode/quote normalisation, punctuation and URL/email cleanup.
- NLTK tokenisation, stop-word removal, POS tagging and WordNet lemmatisation,
  with safe regex-based fallbacks if NLTK data is unavailable.
- Conservative spelling correction for common typos such as `drivng`, `fundamntal`,
  `maintanance` and `gratuty`.
- Keyword and phrase extraction, plus simple intent recognition
  (greeting, thanks, help, about, identity, legal query).
- Dual sparse **TF-IDF** index: word 1–2 grams + character 3–5 grams.
- **Cosine similarity** ranking without scikit-learn, NumPy or pandas.

**Reasoning and safety**

- Semantic concept graph with Jaccard co-occurrence edges and spreading activation.
- Weighted score fusion plus category, domain and conversation bonuses.
- Confidence thresholds decide between a direct answer, a clarification request,
  and a safe fallback — an unrelated law is never substituted.
- Guard against weak topic jumps inside a conversation.
- Emergency, self-harm and harmful-request patterns return safety guidance instead
  of legal information.
- Exact disclaimer attached to every API response.

**Chat history and administration**

- Every successfully processed question and answer is stored (anonymised) in
  MongoDB Atlas through PyMongo, with UTC timestamps, deterministic ids (no
  duplicates), indexes, pagination and safe connection-failure handling.
- Local JSON fallback (`backend/data/chat_history.json`) keeps the chatbot and
  dashboard fully usable when `MONGODB_URI` is not set or Atlas is unreachable.
- Separate, professional admin login page and responsive dashboard with Overview,
  Chat History, Analytics, Export Data and Settings sections.
- Session-based admin authentication with bcrypt password hashes, constant-time
  verification, HttpOnly/SameSite cookies, CSRF protection on state-changing
  requests, audit logging and guarded routes.
- Dashboard stats are computed only from real stored records — no dummy data.
  Search, date/category filters, pagination, full conversation view, live refresh
  and filtered CSV export are included.
- A clear privacy notice tells users that conversations may be stored and reviewed
  by the administrator for project monitoring and improvement.

**Engineering**

- REST API with validation, bounded limits, JSON error envelopes and security headers.
- CORS enabled for the public chatbot API so `frontend/index.html` can also be
  opened directly from disk; admin APIs are same-origin only.
- Bounded in-memory session store (500 sessions × 4 turns) for multi-turn context.
- Degraded-mode startup: the server still runs and reports the problem through
  `/api/health` if the AI modules, knowledge base or database fail to load.

---

## Technology stack

| Layer | Technology |
| --- | --- |
| Frontend | HTML5, CSS3, Vanilla JavaScript (ES5-compatible), Fetch API |
| Backend | Python 3, Flask, Flask-CORS |
| API style | REST / JSON over HTTP |
| NLP | NLTK (tokenisation, stop words, POS tagging, WordNet lemmatisation) |
| Retrieval | TF-IDF vectors + cosine similarity, implemented in pure Python |
| Knowledge representation | JSON knowledge base + semantic network (concept graph) |
| Reasoning | Rule-based scoring, thresholds, context rules and safety rules |
| Chat storage | MongoDB Atlas via PyMongo (with a local JSON fallback) |
| Admin auth | Flask sessions + bcrypt password hashes + CSRF tokens |
| Configuration | Environment variables, optionally loaded with python-dotenv |

Deliberately **not** used: React, Node.js, FastAPI, Streamlit, scikit-learn, NumPy,
paid APIs or OpenAI keys. The AI pipeline is offline and free; MongoDB Atlas is
used only for chat history and admin audit records, never to replace the JSON
knowledge base.

---

## How it works

```text
Browser (HTML/CSS/JS)
        │  fetch() JSON
        ▼
Flask REST API  ──►  chatbot.py  (orchestration)
        │                  │
        │          ┌───────┼────────────────┬──────────────────┐
        │          ▼       ▼                ▼                  ▼
        │       nlp.py  semantic_network.py  reasoning.py  knowledge_base.json
        │    preprocess,    concept graph,   fusion, rules,  137 curated
        │    TF-IDF, cosine activation        thresholds,    legal records
        │    similarity     spreading         context, safety
        ▼
  storage.py  ──►  MongoDB Atlas (chat_history, admin_logs)
        └───────►  Local JSON fallback (backend/data/)

Admin browser  ──►  /admin/login  ──►  Flask session (bcrypt + CSRF)
                          │
                          ▼
                  /admin/dashboard  ──►  protected admin JSON APIs
```

1. **Preprocess** the question: normalise, correct obvious typos, tokenise, remove
   stop words, POS-tag, lemmatise, extract keywords and detect intent.
2. **Retrieve** the top candidates with word-level and character-level TF-IDF
   cosine similarity (character n-grams make the matcher tolerant of spelling errors).
3. **Expand** the query through the semantic network to related legal concepts and
   categories using spreading activation.
4. **Fuse and reason**: combine similarity, keyword evidence, semantic activation
   and intent prior; add conversation/category bonuses; apply confidence thresholds.
5. **Respond** with either a verified answer, a clarification request, a safe
   fallback, or safety guidance.
6. **Persist** the question and generated answer to the configured store as a
   best-effort step. Storage failure never changes the answer shown to the user.

Scoring used by `reasoning.py` (before bonuses):

```text
fused = 0.55 × similarity
      + 0.20 × keyword score
      + 0.15 × semantic score
      + 0.10 × intent prior
```

Decision bands:

| Confidence | Behaviour |
| --- | --- |
| `≥ 0.50` and strong evidence | Answer from the matched knowledge-base record |
| `0.32 – 0.50` | Ask a clarifying question and show suggestions |
| `< 0.32` | Safe fallback with topic suggestions |

---

## Project structure

```text
Smart-Legal-Advice-Chatbot/
├── .env.example            # Example environment configuration (copy to .env)
├── .gitignore              # Keeps secrets, caches and local data out of Git
├── frontend/
│   ├── index.html              # Home page + chat view (single page)
│   ├── style.css               # Theme, layout, responsive and chat styling
│   ├── script.js               # API calls, UI state, history, suggestions
│   ├── admin-login.html        # Separate administrator sign-in page
│   ├── admin-login.css         # Login page styling
│   ├── admin-login.js          # Show/hide password, validation, CSRF login
│   ├── admin-dashboard.html    # Admin dashboard layout and sections
│   ├── admin-dashboard.css     # Dashboard, table, chart and modal styling
│   └── admin-dashboard.js      # Stats, history, analytics, export, logout
├── backend/
│   ├── app.py                  # Flask app, public + admin routes, static serving
│   ├── config.py               # Environment validation and app settings
│   ├── storage.py              # MongoStore + LocalStore implementations
│   ├── auth.py                 # bcrypt verification, sessions, CSRF helpers
│   ├── create_admin.py         # CLI to generate a bcrypt admin password hash
│   ├── chatbot.py              # Orchestration, KB loading, session context
│   ├── nlp.py                  # Preprocessing, keywords, TF-IDF, cosine similarity
│   ├── semantic_network.py     # Concept graph and spreading activation
│   ├── reasoning.py            # Rule-based reasoning, confidence and safety policy
│   ├── knowledge_base.json     # 137 legal Q&A records + metadata (unchanged)
│   └── data/                   # Generated: local JSON fallback (gitignored)
│       ├── chat_history.json
│       └── admin_logs.json
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

Generated folders such as `backend/__pycache__/`, `backend/data/` and the local
`.venv/` are not part of the source structure and can be deleted or ignored.
`.env` is intentionally **not** shipped — create it from `.env.example`.

---

## Requirements

- Windows 10 or Windows 11 (the project also runs on macOS/Linux).
- **Python 3.9 or newer.** Tested with Python 3.13.
- A modern browser (Edge, Chrome, Firefox).
- No Node.js, database server, GPU or API key is required for the chatbot.
- Optional: a free MongoDB Atlas account for permanent cloud chat history. Without
  it, the app uses a local JSON file automatically.
- Internet access is needed only for the first NLTK data download and for Atlas.

---

## Installation on Windows 10/11

Open **PowerShell** in the project folder (`Smart-Legal-Advice-Chatbot`).

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once for the current user and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Command Prompt (`cmd`) equivalent:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download the NLTK data (recommended once)

The backend downloads missing datasets automatically on first start. To avoid
waiting later — or if the automatic download is blocked — run:

```powershell
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger averaged_perceptron_tagger_eng
```

If `punkt_tab` is unavailable for your NLTK version, the older `punkt` package is
used instead. If all NLTK data is unavailable, the backend still works with its
built-in tokenizer, stop-word list and suffix lemmatizer.

### 4. Create your environment file (for admin and optional Atlas)

Copy the example and edit it with your own values:

```powershell
Copy-Item .env.example .env
notepad .env
```

At minimum, generate a session key and admin credentials (see
[Admin credentials](#admin-credentials) and [MongoDB Atlas setup](#mongodb-atlas-setup)).
If you leave `MONGODB_URI` empty, chat history is stored locally in
`backend/data/chat_history.json` and the dashboard still works.

Command Prompt (`cmd`) equivalent:

```bat
copy .env.example .env
notepad .env
```

> Never commit `.env`, share it, or paste real credentials into a chat. It is
> already listed in `.gitignore`.

---

## Running the project

### Option A — Flask serves both API and frontend (recommended)

```powershell
cd backend
python app.py
```

You should see:

```text
==================================================================
  SMART LEGAL ADVICE CHATBOT - FLASK BACKEND
==================================================================
  API      : http://127.0.0.1:5000/api
  Frontend : http://127.0.0.1:5000/
  Health   : http://127.0.0.1:5000/api/health
  AI engine: READY (137 knowledge-base records)
  Admin    : http://127.0.0.1:5000/admin/login
  Storage  : LOCAL-JSON (connected)
  Admin    : configured
  Stop     : press Ctrl+C
==================================================================
```

Open **http://127.0.0.1:5000/** in your browser.
Open **http://127.0.0.1:5000/admin/login** for the administrator dashboard.

Stop the server with `Ctrl+C`.

### Option B — open the frontend file directly

1. Start the backend as above (`cd backend` → `python app.py`).
2. Double-click `frontend/index.html`, or open it in a browser.

The JavaScript detects the `file://` origin and sends requests to
`http://127.0.0.1:5000`. CORS is configured to allow this (`Origin: null`).

> Do not open `index.html` without starting Flask; the page will show an
> "offline" status with a retry button.

### Quick smoke test with PowerShell

```powershell
# Health
Invoke-RestMethod http://127.0.0.1:5000/api/health | ConvertTo-Json -Depth 4

# Ask a question
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/chat `
  -ContentType "application/json" `
  -Body '{"message":"What is the penalty for drunk driving?"}' |
  ConvertTo-Json -Depth 4
```

### Quick reference: exact Windows commands

Run these from the project root (`Smart-Legal-Advice-Chatbot`).

**PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger averaged_perceptron_tagger_eng
Copy-Item .env.example .env
notepad .env
cd backend
python create_admin.py
python app.py
```

Then open `http://127.0.0.1:5000/` and `http://127.0.0.1:5000/admin/login`.

**Command Prompt (CMD)**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger averaged_perceptron_tagger_eng
copy .env.example .env
notepad .env
cd backend
python create_admin.py
python app.py
```

If PowerShell blocks activation, run
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once.

---

## Configuration

All settings come from environment variables. Values placed in a `.env` file in the
project root are loaded automatically by python-dotenv; real environment variables
take precedence. See `.env.example` for a commented template.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MONGODB_URI` | *(empty)* | MongoDB Atlas connection string. Empty = local JSON fallback. |
| `MONGODB_DATABASE` | `smart_legal_chatbot` | Atlas database name. |
| `SECRET_KEY` | random per start | Signs the Flask admin session. **Set a stable value.** |
| `ADMIN_USERNAME` | *(empty)* | Administrator account name. |
| `ADMIN_PASSWORD_HASH` | *(empty)* | bcrypt hash from `create_admin.py`. |
| `SESSION_COOKIE_SECURE` | `0` | Set to `1` only when serving over HTTPS. |
| `ADMIN_SESSION_HOURS` | `8` | Admin session lifetime (1–168 hours). |
| `SLAC_HOST` | `127.0.0.1` | Bind address. Use `0.0.0.0` to allow LAN access. |
| `SLAC_PORT` | `5000` | HTTP port. |
| `SLAC_DEBUG` | `0` | Set to `1` for verbose logging. |

Generate a stable session key (PowerShell):

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Copy the printed value into `SECRET_KEY` in `.env`. Without it, an ephemeral key
is generated and admins are signed out whenever Flask restarts.

Example of overriding a variable for one terminal session (PowerShell):

```powershell
$env:SLAC_PORT = "8000"
cd backend
python app.py
```

If you change the port, also update the fallback API port in
`frontend/script.js` (`API_BASE`), or serve the frontend through Flask so it uses
same-origin requests automatically. The admin pages are always same-origin.

---

## MongoDB Atlas setup

MongoDB Atlas stores chat history and admin audit events in the cloud. The legal
knowledge base remains the local `backend/knowledge_base.json` file — **it is never
migrated or modified.**

### 1. Create a free cluster

1. Sign up at <https://www.mongodb.com/atlas> and create a free (M0) cluster.
2. Under **Database Access**, add a database user with a strong password and the
   **Read and write to any database** role (or `readWrite` on `smart_legal_chatbot`).
3. Under **Network Access**, add your current public IP, or `0.0.0.0/0` only for
   testing (restrict it later).
4. Choose **Database → Connect → Connect your application**, driver **Python**,
   version **4.12 or later**, and copy the connection string.

It looks like:

```text
mongodb+srv://USERNAME:<password>@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
```

Replace `<password>` with your database user's password. If the password contains
`@`, `:`, `/`, `#` or other reserved characters, URL-encode it first.

### 2. Put it in `.env`

```dotenv
MONGODB_URI=mongodb+srv://USERNAME:URL_ENCODED_PASSWORD@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
MONGODB_DATABASE=smart_legal_chatbot
```

Restart Flask. On startup the app pings Atlas and creates these indexes:

- `chat_history.message_id` — unique (prevents duplicates)
- `chat_history.created_at` — descending (fast recent-history queries)
- `chat_history.category` + `created_at` — category filtering
- `chat_history.session_id` + `created_at` — per-session filtering
- `admin_logs.created_at` — descending

Collections are created automatically when the first record is written.

### 3. Verify

Check `/api/health` — `chat_storage.backend` should be `"mongodb-atlas"` and
`chat_storage.connected` should be `true`. Ask a question in the chatbot, then open
the admin dashboard: the record should appear in Chat History.

### Offline / fallback behaviour

- If `MONGODB_URI` is empty, the app uses `backend/data/chat_history.json` and the
  dashboard labels it **Local JSON (temporary)**.
- If Atlas is configured but unreachable (wrong password, IP not whitelisted, no
  internet), the app logs a safe warning and switches to the local JSON fallback.
- Chatbot answers are never lost or delayed by a storage failure.
- Local JSON is **not** a cloud backup; configure Atlas for permanent storage.

---

## Admin credentials

Credentials are defined only by environment variables — no password is stored in
source code, HTML or JavaScript.

### 1. Generate a bcrypt hash (PowerShell or CMD)

```powershell
cd backend
python create_admin.py
```

The script prompts for a username and password (minimum 12 characters), hashes the
password with bcrypt cost 12, and prints only this:

```text
ADMIN_USERNAME=youradmin
ADMIN_PASSWORD_HASH=$2b$12$...
```

It never prints or saves the plaintext password. Copy both lines into `.env` in the
project root and restart Flask.

To verify a password against the current `.env` values:

```powershell
cd backend
python create_admin.py --verify
```

### 2. Protect production deployments

- Set `SECRET_KEY` to a stable random value (see [Configuration](#configuration)).
- Set `SESSION_COOKIE_SECURE=1` and serve the app over HTTPS (for example behind a
  reverse proxy). With HTTP, leave it at `0` or the browser will drop the cookie.
- Keep `ADMIN_SESSION_HOURS` short (default 8).
- Never commit `.env`; it is covered by `.gitignore`.

Normal chatbot users are **not** asked to log in.

---

## Admin login and dashboard

1. Start Flask and open **http://127.0.0.1:5000/admin/login**.
2. Enter the `ADMIN_USERNAME` and password you configured. Use the eye button to
   show/hide the password.
3. On success you are redirected to **/admin/dashboard**. Incorrect credentials
   return a generic error and are recorded in `admin_logs`.

The dashboard has five sections:

| Section | What it does |
| --- | --- |
| **Overview** | Live totals for questions, sessions, today's questions and categories, plus the five most recent conversations. |
| **Chat History** | Search, category/date filters, pagination, and a **View** button showing the complete question, answer and metadata. |
| **Analytics** | Category-wise counts, a 14-day UTC daily activity chart and the most frequently asked questions. |
| **Export Data** | Apply the same filters and download a UTF-8 CSV with newest records first (max 10,000 rows). |
| **Settings** | Signed-in username, session lifetime, storage backend/status and sign out. |

Use the refresh button in the top bar to reload live data. All statistics are
computed from stored records — no sample or dummy rows are inserted. Admin routes
redirect unauthenticated page requests to the login screen and return HTTP 401 for
unauthenticated API requests. State-changing POSTs require a CSRF token held in the
signed HttpOnly session cookie.

---

## Privacy and data handling

- Only the **question**, generated **answer**, matched category/intent/scores, an
  **anonymous session id** and a **UTC timestamp** are stored. No password, IP
  address, browser fingerprint or personal account data is collected.
- The chatbot interface displays a notice that conversations may be stored and
  reviewed by the administrator for project monitoring and improvement. Users are
  asked not to share sensitive personal or legal details.
- Stored history is visible only to authenticated administrators. Normal users
  cannot read any chat history, and one session's history is never exposed to
  another user through the public API.
- Passwords are stored as bcrypt hashes in environment configuration and are never
  returned by any endpoint. Secret keys and Atlas credentials never appear in the
  frontend or in API responses.
- The exact legal disclaimer is preserved on every chat response. The chatbot is
  general legal information for education only, not professional legal advice.

---

## REST API

Base URL: `http://127.0.0.1:5000`

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/chat` | Ask a legal question |
| `GET` | `/api/legal/categories` | List the 10 categories with metadata |
| `GET` | `/api/legal/questions` | Sample questions, optionally by category |
| `GET` | `/api/legal/search` | Search the knowledge base directly |
| `GET` | `/api/health` | Server, AI-engine and knowledge-base status |

### POST `/api/chat`

Request body:

```json
{
  "message": "What is the penalty for drunk driving?",
  "session_id": "optional-existing-session-id"
}
```

- `message` — required string, 1–1000 characters.
- `session_id` — optional string up to 128 characters. Omit it to start a new
  session; reuse the returned value for follow-up questions.

Successful response (abridged):

```json
{
  "session_id": "e6d2f0f7-...",
  "reply": "Driving with a blood alcohol concentration above the legal limit is an offence under Section 185 of the Motor Vehicles Act, 1988 ...",
  "intent": "legal_query",
  "category": "Motor Vehicles Act, 1988",
  "act_name": "Motor Vehicles Act, 1988",
  "source_url": "https://morth.nic.in/",
  "confidence": 0.6493,
  "similarity": 0.4021,
  "matched_question": "What is the penalty for drunk driving?",
  "related_concepts": ["drunk driving", "section 185", "fine", "licence"],
  "fallback": false,
  "clarification": "",
  "suggestions": ["What is the penalty for driving without a valid licence?", "..."],
  "disclaimer": "This chatbot provides general legal information for educational purposes only. It does not provide professional legal advice. Please consult a qualified lawyer for advice regarding your specific legal situation.",
  "timestamp": "2026-11-12T16:20:00Z"
}
```

Notes:

- When `fallback` is `true`, `reply` asks for detail or offers safe suggestions and
  `matched_question` / `category` may be empty.
- `clarification` is non-empty when the bot needs more information.
- `section` and `effective_date` appear only when the matched record provides them.
- Every response carries the exact disclaimer.

### GET `/api/legal/categories`

```json
{
  "status": "success",
  "count": 10,
  "categories": [
    {
      "id": "constitution",
      "name": "Constitution & Fundamental Rights",
      "description": "Equality, freedom, constitutional remedies and the basic structure of your rights.",
      "act_name": "Constitution of India, 1950",
      "source_url": "https://www.indiacode.nic.in/",
      "question_count": 13,
      "starter_question": "What are my fundamental rights under the Constitution of India?"
    }
  ]
}
```

### GET `/api/legal/questions`

| Query | Required | Default | Limits |
| --- | --- | --- | --- |
| `category` | no | all | a valid category id from `/api/legal/categories` |
| `limit` | no | `30` | 1–100 |

```text
GET /api/legal/questions?category=cybercrime&limit=5
```

### GET `/api/legal/search`

| Query | Required | Default | Limits |
| --- | --- | --- | --- |
| `q` | yes | — | at least 2 characters |
| `category` | no | all | a valid category id |
| `limit` | no | `10` | 1–50 |

```text
GET /api/legal/search?q=upi%20fraud&limit=5
```

Each result includes `id`, `question`, `category`, `act_name`, `source_url` and a
`similarity` score.

### GET `/api/health`

Always returns HTTP 200 so the frontend can distinguish a
"reachable but degraded" backend from an offline one:

```json
{
  "status": "ok",
  "api": "ok",
  "version": "1.0.0",
  "ready": true,
  "kb_records": 137,
  "categories": 10,
  "categories_with_records": 10,
  "components": {
    "knowledge_base": true,
    "nlp": true,
    "semantic_network": true,
    "reasoning": true
  },
  "active_sessions": 0,
  "uptime_seconds": 12.4,
  "timestamp": "2026-11-12T16:20:00Z",
  "chat_storage": {
    "backend": "local-json",
    "configured": false,
    "connected": true,
    "database": "",
    "collection": "chat_history.json",
    "message": "MONGODB_URI is not set; using local JSON storage."
  },
  "admin_login_configured": true,
  "nlp": {
    "documents": 137,
    "word_vocabulary": 7807,
    "char_vocabulary": 13703,
    "word_analyzer": "word n-grams 1-2",
    "char_analyzer": "char n-grams 3-5",
    "nltk": {
      "tokenizer": true,
      "stopwords": true,
      "wordnet": true,
      "pos_tagger": true
    }
  }
}
```

If `ready` is `false`, `status` is `"degraded"` and an `error` / `hint` pair explains
what to fix. `/api/chat` then returns HTTP `503` with code `CHATBOT_NOT_READY`.

### Error format

```json
{
  "status": "error",
  "error": {
    "code": "INVALID_INPUT",
    "message": "The 'message' field is required and must be a string.",
    "details": { "field": "message" }
  }
}
```

Common codes: `INVALID_INPUT`, `INVALID_JSON`, `MESSAGE_TOO_LONG`,
`INVALID_SESSION`, `INVALID_CATEGORY`, `MISSING_QUERY`, `INVALID_PARAMETER`,
`UNSUPPORTED_MEDIA_TYPE`, `NOT_FOUND`, `CHATBOT_NOT_READY`,
`ADMIN_AUTH_REQUIRED`, `ADMIN_NOT_CONFIGURED`, `CSRF_INVALID`,
`STORAGE_UNAVAILABLE`.

### Administrator endpoints

These are same-origin only and require the signed admin session cookie. `POST`
requests also require the `X-CSRF-Token` header returned by `/api/admin/session`
(or `/api/admin/csrf` on the login page).

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/admin/csrf` | Public: starts the session and returns a login CSRF token. |
| `GET` | `/admin/login` | Administrator sign-in page. |
| `POST` | `/api/admin/login` | Verify credentials and start the admin session. |
| `POST` | `/api/admin/logout` | End the session (CSRF required). |
| `GET` | `/admin/dashboard` | Dashboard page (redirects to login if not signed in). |
| `GET` | `/api/admin/session` | Current admin username, CSRF token and storage info. |
| `GET` | `/api/admin/stats` | Total questions/sessions, today's questions, categories, storage. |
| `GET` | `/api/admin/chat-history` | Paginated, filtered history records. |
| `GET` | `/api/admin/chat-history/<id>` | Complete question and answer for one record. |
| `GET` | `/api/admin/analytics` | Category counts, 14-day daily counts, top questions. |
| `GET` | `/api/admin/export` | CSV download of filtered history. |

Chat-history query parameters:

| Query | Default | Limits |
| --- | --- | --- |
| `q` | — | up to 200 characters, searches question and answer |
| `category` | all | a valid category id or name |
| `from`, `to` | — | inclusive UTC dates in `YYYY-MM-DD` |
| `session_id` | — | up to 128 characters |
| `page` | `1` | 1–100000 |
| `limit` | `20` | 1–100 (history); export ignores paging and caps at 10,000 rows |

Example:

```text
GET /api/admin/chat-history?q=rti&category=right-to-information&from=2026-11-01&to=2026-11-30&page=1&limit=20
```

---

## Knowledge base

`backend/knowledge_base.json` contains **137 records** across **10 categories**.
File metadata: `version: "1.0"`, `last_updated: "2026-11-09"`.

| Category id | Category name | Records |
| --- | --- | --- |
| `constitution` | Constitution & Fundamental Rights | 13 |
| `consumer-protection` | Consumer Protection Act, 2019 | 12 |
| `information-technology` | Information Technology Act, 2000 | 11 |
| `bharatiya-nyaya-sanhita` | Bharatiya Nyaya Sanhita, 2023 | 16 |
| `bharatiya-nagarik-suraksha-sanhita` | Bharatiya Nagarik Suraksha Sanhita, 2023 | 13 |
| `cybercrime` | Cybercrime & Online Fraud | 13 |
| `womens-rights` | Women's Legal Rights | 16 |
| `motor-vehicles` | Motor Vehicles Act, 1988 | 14 |
| `right-to-information` | Right to Information Act, 2005 | 13 |
| `employment-labour` | Employment & Labour Laws | 16 |

Each record has these fields:

| Field | Meaning |
| --- | --- |
| `id` | Stable record id (for example `rti-3`) |
| `question` | Canonical question used for retrieval and display |
| `answer` | Plain-English legal information with Act/section references |
| `category` | Canonical category name |
| `keywords` | Terms and phrases used for keyword evidence and the semantic graph |
| `act_name` | Governing Act or Acts |
| `source_url` | Official government source |
| `section` | *Optional* relevant section or rule |
| `effective_date` | *Optional* commencement/version date |

To add a record, append a JSON object with the fields above (keeping ids unique),
restart the backend, and confirm the new count at `/api/health`.

---

## Sample questions

Try these in the chat:

- What are my fundamental rights under the Constitution of India?
- Does Article 19 give me absolute freedom of speech?
- What are my rights as a consumer under the Consumer Protection Act, 2019?
- Where should I file a consumer complaint?
- I lost money in a UPI fraud. Can I get it back?
- Someone asked for my OTP and I shared it. What should I do?
- How do I file an FIR under the Bharatiya Nagarik Suraksha Sanhita, 2023?
- What is the punishment for theft under the BNS?
- What is the penalty for drunk driving?
- What is the penalty for driving without a valid licence?
- How do I file a Right to Information application?
- What is the fee for an RTI application?
- My employer has not paid my salary. What can I do?
- How is gratuity calculated?
- What is the POSH Act and how does it protect women at work?

Follow-up context works too:

```text
User: How do I file a Right to Information application?
Bot : <answer>
User: What about a second appeal?
Bot : <answer about the second appeal under the RTI Act>
```

Typos are tolerated: `drivng without licence fine`, `fundamntal rights`,
`consumer complain refund`, `maintanance for wife`, `gratuty calculation`.

---

## Testing and verification

The project was verified at several levels while it was built.

### 1. Knowledge-base and reasoning checks (offline)

- **40-question knowledge-base suite:** category routing, answer relevance and
  confidence calibration — **0 failures**.
- **26 reasoning assertions:** thresholds, fallbacks, safety rules, intent
  recognition, context follow-ups, ambiguity handling and answer guards —
  **all passed**.

### 2. Live API integration checks

- **51 checks:** health, categories, questions, search, chat, validation errors,
  HTTP methods, CORS (including `Origin: null`), static files, path-traversal
  protection, security headers and JSON 404s — **0 failures**.

### 3. Browser UI checks (Selenium, headless Edge)

- **49 checks:** home page, navigation, category cards, chat flow, typing state,
  source/confidence display, suggestions, history, clear chat, reload, mobile
  viewport, offline notice, degraded-mode notice and retry — **0 failures**.

### 4. Phase 9 regression checks

- **82 checks:** typo tolerance, ambiguity/fallback behaviour, context switching,
  safety refusals, XSS/HTML/Unicode/emoji/SQL-like input, request validation,
  schema bounds, determinism and latency budgets — **all passed**.

### 5. Admin / MongoDB upgrade checks

- **15 requested tests:** homepage, NLP engine, categories, chat responses, Mongo
  connection logic (simulated with `mongomock`), permanent saves, admin login,
  rejected bad credentials, dashboard protection, unauthenticated API blocking,
  history viewing, search/date filters, CSV export, logout, and chatbot survival
  when MongoDB is unreachable — **15/15 passed**.
- **21 headless-browser admin checks:** login page, show/hide password, validation,
  bad/good credentials, redirect, overview stats, recent activity, history table,
  full-conversation modal, analytics charts, export view, settings, logout and
  console-error check — **21/21 passed**.

> **Live MongoDB Atlas was not tested** because no Atlas credentials were available
> during verification. The Mongo repository logic (connection, indexes, writes,
> duplicate prevention, queries, stats and analytics) was exercised against
> `mongomock`, and the unreachable-Atlas fallback was tested with a deliberately
> invalid URI. Follow [MongoDB Atlas setup](#mongodb-atlas-setup) and re-run the
> health check with your own credentials to confirm the cloud connection.

### Manual smoke test

```powershell
cd backend
python app.py
```

Then, in another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/health
Invoke-RestMethod http://127.0.0.1:5000/api/legal/categories
Invoke-RestMethod "http://127.0.0.1:5000/api/legal/search?q=upi%20fraud"
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/chat `
  -ContentType "application/json" `
  -Body '{"message":"How do I file an RTI application?"}'
```

Expected: `ready: true`, `kb_records: 137`, search results in the Cybercrime
category, and a direct RTI answer with `fallback: false`.

---

## Troubleshooting

**`python` is not recognised**

Install Python 3.9+ from <https://www.python.org/downloads/windows/> and tick
"Add python.exe to PATH". Reopen the terminal and check `python --version`.

**`Activate.ps1 cannot be loaded`**

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Or use `.venv\Scripts\activate.bat` in Command Prompt.

**`ModuleNotFoundError: No module named 'flask'`**

The virtual environment is not active, or dependencies are missing:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**NLTK download errors / no internet**

The backend auto-downloads only what is missing and otherwise falls back to
built-in processing. To pre-download:

```powershell
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger averaged_perceptron_tagger_eng
```

Behind a proxy, configure it before running:

```powershell
$env:HTTPS_PROXY = "http://your-proxy:8080"
```

**Port 5000 already in use**

```powershell
Get-NetTCPConnection -LocalPort 5000 -State Listen
Stop-Process -Id <OwningProcess> -Force
```

Or run on another port:

```powershell
$env:SLAC_PORT = "8000"; python app.py
```

Remember to update `API_BASE` in `frontend/script.js` if you open the frontend
directly instead of through Flask.

**Health shows `"ready": false`**

Read `error` and `hint` in the `/api/health` response. Typical causes: missing
Python packages, a malformed `knowledge_base.json`, or fewer than 100 records.
The server intentionally stays up so the problem can be diagnosed.

**Frontend says "Cannot reach the server"**

- Confirm Flask is running at `http://127.0.0.1:5000/api/health`.
- If you opened `frontend/index.html` directly, keep Flask running on port 5000.
- Check antivirus/firewall prompts for Python.
- Use the retry button on the status banner.

**Garbled characters in the terminal**

The API is UTF-8; Windows consoles may use a legacy code page. This affects
terminal output only, not the browser. Use Windows Terminal or set:

```powershell
$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8
```

**Slow first response**

The first question builds the TF-IDF indexes and may initialise NLTK data.
Subsequent requests are fast (well under the 3-second test budget).

**Admin login says "not configured"**

Run `cd backend && python create_admin.py`, copy the two printed lines into `.env`,
then restart Flask. Check that `ADMIN_PASSWORD_HASH` starts with `$2b$` (or `$2a$`
/ `$2y$`) and has no surrounding quotes.

**Admin login page shows a "security token" error**

Reload `/admin/login` so a fresh CSRF token is issued. Make sure you are not
blocking cookies and that the system clock is correct. Sessions require a stable
`SECRET_KEY`.

**After login the page redirects back to login**

With `SESSION_COOKIE_SECURE=1`, browsers only send the cookie over HTTPS. Set it
back to `0` for local HTTP testing. Also confirm `SECRET_KEY` did not change between
requests.

**Dashboard shows "Local JSON (temporary)" instead of MongoDB Atlas**

`MONGODB_URI` is empty or Atlas could not be reached. Check the server console for
a MongoDB warning. Verify the connection string, URL-encoded password, database
user role and Network Access IP whitelist. The chatbot and dashboard still work
with local storage while you fix it.

**No records appear in Chat History**

Chat history is created by real chatbot questions. Use the chat page first, then
refresh the dashboard. If you just configured Atlas, earlier local records are not
copied into the cloud automatically — they remain in `backend/data/chat_history.json`.

**CSV download does not start**

Keep the browser tab open; the export is a same-origin GET from the signed-in
session. Check that at least one record matches your filters and that pop-ups are
not blocked.

---

## Limitations and safety

- **Educational information only.** The knowledge base is intentionally small
  (137 records) and does not cover every Indian law, state amendment or local rule.
- The bot **cannot give legal advice**, draft documents, predict case outcomes or
  guarantee results. It says so when asked whether it is a lawyer.
- Law changes frequently. Always verify the current text on the official source
  linked in the answer, or consult an advocate.
- It does not handle Hindi or other Indian-language input yet; such queries fall
  back safely rather than guessing.
- Multi-turn conversation context is kept in memory, bounded to 500 sessions ×
  4 turns, and disappears on restart. **Stored chat history is different:** every
  question/answer pair is saved to MongoDB Atlas (or the local JSON fallback) and
  can be reviewed by an administrator in the dashboard.
- Harmful requests (for example, help concealing a crime), immediate-danger
  messages and self-harm messages return safety guidance instead of legal content.
  For emergencies call **112**; for mental-health support call Tele-MANAS
  **14416**.
- The Flask development server is intended for local use and a classroom demo,
  not production deployment.

---

## Data sources

Answers cite official or authoritative Indian sources, including:

- India Code — <https://www.indiacode.nic.in/>
- Department of Consumer Affairs / National Consumer Helpline — <https://consumerhelpline.gov.in/>
- Cyber Crime Portal, Ministry of Home Affairs — <https://www.cybercrime.gov.in/>
- Reserve Bank of India — <https://www.rbi.org.in/>
- Ministry of Road Transport and Highways — <https://morth.nic.in/>
- Central Information Commission — <https://cic.gov.in/>
- Ministry of Labour and Employment — <https://labour.gov.in/>
- Ministry of Women and Child Development — <https://wcd.nic.in/>
- Supreme Court of India — <https://www.sci.gov.in/>

The knowledge base records short, plain-English summaries. It does not reproduce
statutory text, and it avoids inventing section numbers or penalties.

---

## Disclaimer

This chatbot provides general legal information for educational purposes only. It does not provide professional legal advice. Please consult a qualified lawyer for advice regarding your specific legal situation.

---

**Project:** Smart Legal Advice Chatbot
**Programme:** B.Tech CSE (AI & ML)
**Version:** 1.0.0 · Knowledge base 1.0 (last updated 2026-11-09)
