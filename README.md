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

## Workflow

```mermaid
flowchart TD
    A["1. User Input (Text, Quick Card, or .txt/.log Upload)"] --> B{"2. Greeting Check"}
    B -- "Yes" --> C["Return Local Welcome Message"]
    B -- "No" --> D["3. Best-Effort Redaction (Secrets, Tokens, Emails)"]
    D --> E["4. Signature / Paraphrase Gate + Sentence-Transformers Retrieval"]
    E -- "No Qualified Ticket" --> F["Return: No matching ticket found—escalate to L2."]
    E -- "Ticket Matched" --> G{"5. Documentation MCP Source"}
    G -- "learn.microsoft.com" --> H["Microsoft Learn MCP (Streamable HTTP)"]
    G -- "Other Allowlisted URL / Fallback" --> I["Local FastMCP Stdio Server"]
    H --> J["6. Groq Triage (openai/gpt-oss-120b)"]
    I --> J
    J -- "Success" --> K["7. Render Cause / Fix / Next Step + Sources + Follow-ups"]
    J -- "API Unavailable" --> L["7. Fallback to Local Ticket Resolution + Warning"]
```

1. **Input & Sanitization:** User pastes an error, clicks a quick-start card, or uploads a UTF-8 `.txt`/`.log` file (max 64 KB); greetings return immediately, and errors are scrubbed with `redact()`.
2. **Local Ticket Matching:** `retrieve()` checks exact titles, regex error `Signatures`, and natural-language `PARAPHRASE_SIGNATURES` (with HTTP status context checks), then ranks candidates via `all-MiniLM-L6-v2` cosine distance (`<= 0.70` or `<= 0.55`). Out-of-scope queries escalate locally without external API calls.
3. **Documentation Fetch (MCP):** Fetches a bounded excerpt from the matched ticket's `Source` URL via Microsoft Learn MCP (Streamable HTTP) or the bundled allowlisted `FastMCP` stdio server (`final.py --docs-server`).
4. **Response & Fallbacks:** Groq formats the grounded **Cause**, **Fix**, and **Next Step** cards alongside documentation links, a copy button, and clickable follow-up questions—or falls back cleanly to the local ticket if Groq/MCP is unreachable.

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
git clone https://github.com/SamarthShettigar/ChaturAI-TechSupport_and_ErrorLog_Triage_Bot.git
cd ChaturAI-TechSupport_and_ErrorLog_Triage_Bot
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
