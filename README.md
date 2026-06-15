# Gemini Chatbot

A Python chatbot with a web UI, powered by **Google Gemini**, with **RAG over your
own PDFs**. Type questions, get streamed answers grounded in your documents, with
the sources shown. Everything is stored locally — your documents never go to a
third-party vector database.

## Stack

- **UI:** [Streamlit](https://streamlit.io/) — chat input + message history
- **LLM:** Google Gemini via the official [`google-genai`](https://pypi.org/project/google-genai/) SDK
- **Default model:** `gemini-2.5-flash` (switchable in the sidebar)
- **RAG:** `pypdf` for parsing, Gemini `gemini-embedding-001` for embeddings, and a
  local NumPy vector store (`index/`) — see `rag.py`

## Setup

1. **Create and activate a virtual environment** (recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Add your API key.** Get one at <https://aistudio.google.com/apikey>, then
   copy the example env file and fill it in:

   ```powershell
   Copy-Item .env.example .env
   # edit .env and set GEMINI_API_KEY
   ```

   (Alternatively, set it for the session: `$env:GEMINI_API_KEY = "your-key"`.)

## Run

```powershell
py -m streamlit run app.py
```

> Using `py -m streamlit` (rather than just `streamlit`) avoids needing the
> Python `Scripts` folder on your PATH. `python -m streamlit run app.py` works too.

Streamlit opens the app in your browser (default <http://localhost:8501>).

## Usage

- Type a question in the box at the bottom and press Enter.
- The assistant streams its reply token-by-token.
- Use the **sidebar** to switch models or clear the conversation.

### Chatting with your PDFs (RAG)

1. In the sidebar under **📚 Your documents**, click **Add PDFs** and select one
   or more files.
2. Click **➕ Index uploaded PDFs**. Each file is parsed, split into chunks, and
   embedded; the index is saved to `index/`.
3. Make sure **Answer from my documents** is toggled on. Now ask questions — the
   app retrieves the most relevant chunks and answers from them, showing the
   sources under each reply.
4. **Chunks to retrieve** controls how much context is pulled in per question.
   **Clear document index** removes everything.

Your PDFs and the embeddings index stay on your machine (`index/`, gitignored).
Only the text being embedded/answered is sent to the Gemini API.

### Email (Gmail via MCP)

The chatbot can read, search, summarize, and send your Gmail through a local
**MCP server** (`gmail_mcp_server.py`). Gemini calls the email tools automatically
— e.g. "summarize my unread emails from this week" makes it search, read, then
summarize.

**One-time Google setup** (only you can do this):

1. Go to the [Google Cloud Console](https://console.cloud.google.com/) and create
   (or pick) a project.
2. **Enable the Gmail API:** APIs & Services → Library → search "Gmail API" → Enable.
3. **Configure the OAuth consent screen** (External is fine for personal use). Add
   your own Google account under **Test users**.
4. **Create credentials:** APIs & Services → Credentials → Create Credentials →
   OAuth client ID → Application type **Desktop app**.
5. **Download the JSON** and save it as `credentials.json` in this project folder.
6. **Sign in once** from a terminal:

   ```powershell
   py gmail_auth.py
   ```

   A browser opens; grant access. This writes `token.json` (cached, refreshed
   automatically). You won't need to repeat this unless you revoke access.

**Using it:** in the sidebar under **📧 Gmail**, toggle **Read & write my email**.

- **Sending is OFF by default** — when off, "send" requests are saved as **drafts**
  in your Gmail instead of being sent. Flip **Allow sending** to send for real.
- The assistant is instructed to confirm recipient/subject/body with you before
  sending.

**Scopes requested:** `gmail.modify` (read + drafts) and `gmail.send`.
`credentials.json` and `token.json` are gitignored — never commit them.

## Project layout

```
app.py                # Streamlit chat UI + Gemini calls + RAG + Gmail wiring
rag.py                # PDF parsing, chunking, embeddings, local vector store
gmail_mcp_server.py   # Local MCP server exposing Gmail tools
gmail_auth.py         # One-time interactive Gmail OAuth sign-in
gmail_common.py       # Shared Gmail auth + message parsing
requirements.txt      # Python dependencies
.env.example          # Template for your API key
index/                # Local embeddings index (gitignored)
credentials.json      # Your Google OAuth client (you add this; gitignored)
token.json            # Cached Gmail token (created by gmail_auth.py; gitignored)
.gitignore            # Keeps secrets, index/, and PDFs out of version control
```
