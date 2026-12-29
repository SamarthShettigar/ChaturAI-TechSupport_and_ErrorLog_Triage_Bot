# Chatur AI — Tech Support & Error-Log Triage Bot

An L1 technical support and error-log triage assistant powered by **local dense vector retrieval (RAG)**, **Model Context Protocol (MCP)** documentation fetching, and **Groq** (`openai/gpt-oss-120b`).

---

## About the Project

**Chatur AI** helps developers and support engineers quickly diagnose software errors, API failures, database connection issues, and environment/Git problems. Instead of sending arbitrary prompts straight to an LLM, Chatur AI grounds every answer in a curated knowledge base of troubleshooting tickets and verified official documentation:

- **Zero-hallucination escalation gate:** Unrelated questions or unknown errors are rejected locally with **`No matching ticket found—escalate to L2.`** without calling Groq or MCP.
- **Structured L1 output:** Every matched issue is answered in a consistent **Cause → Fix → Next Step** format with source links, copy-to-clipboard support, and clickable follow-up questions.
- **Offline-friendly resilience:** If Groq or the documentation MCP servers are unavailable (or no `GROQ_API_KEY` is configured), Chatur AI automatically falls back to the matched local ticket resolution with a visible notice.
- **Sanitized input handling:** Supports pasted error messages as well as `.txt` / `.log` uploads (UTF-8, up to 64 KB) with best-effort redaction of API keys, auth headers, tokens, and email addresses.

> **Note:** The included 20 tickets (`dataset/ticket_001.txt`–`ticket_020.txt`) are synthetic troubleshooting examples for demonstration, not production customer logs.

---

## How Does This Work?

```text
User Query / .txt or .log Upload
        │
        ▼
1. Greeting & Redaction Gate
   ├── Greeting ("Hi", "Hello", ...) ──► Local welcome reply (no API calls)
   └── Error / Log ──► Best-effort secret & email redaction
        │
        ▼
2. Local Ticket Retrieval (Sentence Transformers + Signature Gate)
   ├── Matches exact title / error signature (cosine distance ≤ 0.70)
   │   or natural-language paraphrase (cosine distance ≤ 0.55)
   └── No qualifying match ──► "No matching ticket found—escalate to L2."
        │
        ▼
3. Official Documentation Retrieval via MCP
   ├── learn.microsoft.com URLs ──► Microsoft Learn MCP (Streamable HTTP)
   └── Other allowlisted URLs / fallback ──► Local FastMCP stdio server
        │
        ▼
4. Grounded Response Generation (Groq)
   └── Combines sanitized query + matched ticket + docs excerpt
       ──► Outputs ### Cause, ### Fix, ### Next Step + Related Questions
```

1. **Greeting & Redaction:** Simple greetings receive an instant local response. Error inputs pass through `redact()` to mask common secrets (`authorization`, `api_key`, `password`, `token`, `gsk_`/`sk-`/`tvly-` keys) and email addresses before retrieval or LLM inference.
2. **Dense Vector + Signature Retrieval:** Ticket titles, aliases, and error messages are embedded locally using `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional unit vectors stored in `ticket_index.json`). Retrieval requires both an explicit signature/paraphrase/title gate (plus HTTP context checks for HTTP status tickets) and a cosine distance check before selecting the closest ticket.
3. **Allowlisted MCP Documentation Fetch:** For a matched ticket, the MCP client fetches an excerpt from that ticket's curated `Source` URL. Microsoft Learn URLs first query the remote Microsoft Learn MCP endpoint (`https://learn.microsoft.com/api/mcp`); other URLs (and Microsoft Learn fallbacks) run through the bundled local `FastMCP` stdio server (`final.py --docs-server`), which strictly enforces an HTTPS allowlist derived from `dataset/ticket_*.txt`.
4. **Grounded Groq Triage:** Groq's `openai/gpt-oss-120b` receives only the sanitized query excerpt, the matched ticket, and the bounded documentation excerpt, returning **Cause**, **Fix**, and **Next Step** sections.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend UI** | [Streamlit](https://streamlit.io/) (`>=1.57,<2`) with custom CSS & session chat history |
| **Embeddings & Local RAG** | [Sentence Transformers](https://www.sbert.net/) (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim CPU inference) |
| **LLM Inference** | [Groq Python SDK](https://console.groq.com/) (`openai/gpt-oss-120b`) |
| **Documentation Tooling** | [MCP Python SDK](https://pypi.org/project/mcp/1.29.0/) (`mcp==1.29.0`: Streamable HTTP client & `FastMCP` stdio server) |
| **HTTP Client** | [HTTPX](https://www.python-httpx.org/) (`>=0.27,<1`) |
| **Config & Testing** | `python-dotenv`, Python `unittest` (with `unittest.mock`) |

---

## Project Structure

| File / Folder | Purpose |
|---|---|
| `final.py` | Single-file application containing dataset indexing, retrieval, local MCP server, MCP client, Groq triage, self-tests, and Streamlit UI |
| `dataset/ticket_001.txt` – `ticket_020.txt` | 20 synthetic troubleshooting tickets with signatures, causes, fixes, next steps, and official doc URLs |
| `chatur.png` | Sidebar mascot logo |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | Streamlit theme configuration |
| `.gitignore` | Excludes `.env`, `venv/`, `__pycache__/`, `ticket_index.json`, and `fonts/` |

---

## Setup (Windows PowerShell)

### 1. Clone the repository
```powershell
git clone <your-repo-url>
cd TechSupportBot
```

### 2. Create and populate the virtual environment
```powershell
py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Alternatively, activate the environment with `.\venv\Scripts\Activate.ps1` if PowerShell execution policy permits.)*

### 3. Configure environment variables
Create a `.env` file in the project root and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```
> If `GROQ_API_KEY` is omitted, Chatur AI will still match tickets and display the local ticket resolution with a warning banner.

### 4. Build the vector index & run offline tests
```powershell
.\venv\Scripts\python.exe final.py --ingest
.\venv\Scripts\python.exe final.py --self-test
```
> **Note:** Running `--ingest` or `--self-test` downloads `sentence-transformers/all-MiniLM-L6-v2` on first use and generates `ticket_index.json` (which is gitignored and auto-rebuilt whenever `dataset/ticket_*.txt` changes).

### 5. Optional: Test live MCP documentation fetching (internet required)
```powershell
.\venv\Scripts\python.exe final.py --docs-test TICKET-001
.\venv\Scripts\python.exe final.py --docs-test TICKET-010
```

### 6. Launch the Streamlit app
```powershell
.\venv\Scripts\python.exe -m streamlit run final.py
```

---

## Example Queries

| Query | Expected Behavior |
|---|---|
| `Hi` | Local greeting without retrieval or API calls |
| `ModuleNotFoundError: No module named 'pandas'` | Matches `TICKET-001` |
| `My database is not connecting` | Matches `TICKET-017` |
| `HTTP 429 Too Many Requests` | Matches `TICKET-015` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Matches `TICKET-010` |
| `Port 8501 already in use` | Matches `TICKET-019` |
| `Industrial PLC controller fault E782` | Refuses with `No matching ticket found—escalate to L2.` |
| `Explain OOPS concept` | Refuses with `No matching ticket found—escalate to L2.` |

---

## Privacy & Safety Notes

- Never paste production secrets, passwords, private source code, or real customer data.
- Built-in `redact()` regex scrubbing is best-effort only.
- The MCP documentation tool receives only the ticket's allowlisted `Source` URL—never the user's raw error log.
- Chatur AI only suggests troubleshooting steps; it never executes commands or modifies your system.
