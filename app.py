"""A chatbot UI powered by Google Gemini, with optional RAG over your PDFs.

Run with:  py -m streamlit run app.py
"""

import asyncio
import os
import sys
import threading
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import rag

GMAIL_SERVER = str(Path(__file__).resolve().parent / "gmail_mcp_server.py")
GMAIL_TOKEN = Path(__file__).resolve().parent / "token.json"

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MODELS = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]

BASE_INSTRUCTION = "You are a helpful, concise assistant."
RAG_INSTRUCTION = (
    "You are a helpful assistant answering questions about the user's personal "
    "documents. Use the context below to answer. If the answer is not in the "
    "context, say you couldn't find it in the documents rather than guessing. "
    "Cite the source file when relevant.\n\n"
    "=== CONTEXT FROM THE USER'S DOCUMENTS ===\n{context}\n"
    "=== END CONTEXT ==="
)
GMAIL_NOTE = (
    "\n\nYou have Gmail tools to list, search, read and send the user's email. "
    "Use them when the user asks about their email. To read or summarize several "
    "emails, call list_recent_emails or search_emails ONCE with include_body=true "
    "instead of calling read_email repeatedly — this is faster and avoids rate "
    "limits. Use read_email only for a single specific message. Before sending, "
    "always show the recipient, subject and body and get the user's confirmation."
)


@st.cache_resource
def get_client() -> genai.Client:
    """Create the Gemini client once and reuse it across reruns."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your "
            "key, or set the environment variable, then restart the app."
        )
        st.stop()
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_store() -> rag.VectorStore:
    """Load the on-disk vector store once; mutate in place during the session."""
    return rag.VectorStore.load()


@st.cache_resource
def get_event_loop() -> asyncio.AbstractEventLoop:
    """A single long-lived event loop in a background thread.

    All async work (the Gemini async client + MCP subprocess) runs on this one
    loop. Using asyncio.run() per call would close the loop each time, breaking
    the cached client's transport ("Event loop is closed").
    """
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def run_async(coro):
    """Submit a coroutine to the shared loop and block for its result."""
    return asyncio.run_coroutine_threadsafe(coro, get_event_loop()).result()


def friendly_error(exc: BaseException) -> str:
    """Unwrap nested ExceptionGroups (anyio/AFC) and return a readable message."""
    root = exc
    while isinstance(root, BaseExceptionGroup) and root.exceptions:
        root = root.exceptions[0]
    text = str(root)
    if "RESOURCE_EXHAUSTED" in text or "429" in text:
        return (
            "⚠️ Hit Gemini's free-tier rate limit. Wait ~30 seconds and try again, "
            "or ask about fewer emails at once. If it keeps happening you've reached "
            "the daily free-tier cap — enable billing on your Google AI Studio "
            "project, switch model, or try again later."
        )
    return f"⚠️ Error: {root}"


def history_to_contents(history: list[dict]) -> list[types.Content]:
    """Convert stored chat turns into Gemini Content objects."""
    return [
        types.Content(role=m["role"], parts=[types.Part(text=m["content"])])
        for m in history
    ]


def stream_reply(client, model, contents, system_instruction):
    """Yield text chunks from a Gemini streaming generation."""
    config = types.GenerateContentConfig(system_instruction=system_instruction)
    for chunk in client.models.generate_content_stream(
        model=model, contents=contents, config=config
    ):
        if chunk.text:
            yield chunk.text


async def reply_with_gmail(client, model, contents, system_instruction, allow_send):
    """Run one Gemini turn with the Gmail MCP server connected as tools.

    MCP sessions require the async client; AFC executes the email tools and loops
    automatically until Gemini produces a final answer.
    """
    env = {**os.environ, "GMAIL_ALLOW_SEND": "1" if allow_send else "0"}
    params = StdioServerParameters(command=sys.executable, args=[GMAIL_SERVER], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            # Pass config as a dict (not GenerateContentConfig): the async SDK
            # deep-copies a config *object*, which fails on the live MCP session.
            config = {
                "system_instruction": system_instruction,
                "tools": [session],
                "automatic_function_calling": {"maximum_remote_calls": 20},
            }
            resp = await client.aio.models.generate_content(
                model=model, contents=contents, config=config
            )
            return resp.text


st.set_page_config(page_title="Gemini Chatbot", page_icon="💬")
st.title("💬 Gemini Chatbot")

client = get_client()
store = get_store()

# Stored as Gemini roles: "user" and "model".
if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------------------------------- #
# Sidebar: settings + document indexing
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Settings")
    model = st.selectbox(
        "Model", MODELS, index=MODELS.index(DEFAULT_MODEL) if DEFAULT_MODEL in MODELS else 0
    )

    st.divider()
    st.header("📚 Your documents (RAG)")

    use_rag = st.toggle("Answer from my documents", value=len(store) > 0)
    top_k = st.slider("Chunks to retrieve", 1, 10, 5)

    if len(store):
        srcs = store.sources()
        st.caption(f"Indexed: {len(store)} chunks from {len(srcs)} file(s)")
        for name, count in srcs.items():
            st.caption(f"• {name} — {count} chunks")
    else:
        st.caption("No documents indexed yet.")

    uploads = st.file_uploader(
        "Add PDFs", type="pdf", accept_multiple_files=True
    )
    if st.button("➕ Index uploaded PDFs", disabled=not uploads):
        existing = set(store.sources())
        with st.spinner("Reading, chunking and embedding..."):
            added, skipped = 0, []
            for f in uploads:
                if f.name in existing:
                    skipped.append(f.name)
                    continue
                n = rag.index_pdf(client, store, f, f.name)
                added += n
                existing.add(f.name)
            store.save()
        if added:
            st.success(f"Indexed {added} chunks.")
        if skipped:
            st.info("Already indexed (skipped): " + ", ".join(skipped))
        st.rerun()

    if len(store) and st.button("🗑️ Clear document index"):
        store.clear()
        st.rerun()

    st.divider()
    st.header("📧 Gmail (MCP)")
    gmail_ready = GMAIL_TOKEN.exists()
    if gmail_ready:
        use_gmail = st.toggle("Read & write my email", value=False)
        allow_send = st.toggle(
            "Allow sending (otherwise saves drafts)", value=False, disabled=not use_gmail
        )
        if use_gmail:
            st.caption(
                "🟢 Sending ENABLED" if allow_send else "📝 Drafts only (safe mode)"
            )
    else:
        use_gmail = False
        allow_send = False
        st.caption("Not connected. Run `py gmail_auth.py` once to sign in. See README.")

    st.divider()
    if st.button("🧹 Clear conversation"):
        st.session_state.history = []
        st.rerun()

# --------------------------------------------------------------------------- #
# Conversation
# --------------------------------------------------------------------------- #
role_label = {"user": "user", "model": "assistant"}
for message in st.session_state.history:
    with st.chat_message(role_label[message["role"]]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me anything..."):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve context if RAG is enabled and we have documents.
    system_instruction = BASE_INSTRUCTION
    results = []
    if use_rag and len(store):
        try:
            qvec = rag.embed_query(client, prompt)
            results = store.search(qvec, k=top_k)
            if results:
                system_instruction = RAG_INSTRUCTION.format(
                    context=rag.build_context(results)
                )
        except Exception as exc:
            st.warning(f"Retrieval failed, answering without documents: {exc}")

    if use_gmail:
        system_instruction += GMAIL_NOTE

    contents = history_to_contents(st.session_state.history)

    with st.chat_message("assistant"):
        try:
            if use_gmail:
                # MCP tools require the async client; stream isn't used here.
                with st.spinner("Working with Gmail..."):
                    reply = run_async(
                        reply_with_gmail(
                            client, model, contents, system_instruction, allow_send
                        )
                    )
                st.markdown(reply)
            else:
                reply = st.write_stream(
                    stream_reply(client, model, contents, system_instruction)
                )
        except Exception as exc:
            reply = friendly_error(exc)
            st.error(reply)

        if results:
            with st.expander(f"📎 Sources ({len(results)})"):
                for r in results:
                    st.markdown(
                        f"**{r['source']}** · chunk {r['chunk']} · "
                        f"score {r['score']:.3f}"
                    )
                    st.caption(
                        r["text"][:400] + ("…" if len(r["text"]) > 400 else "")
                    )

    st.session_state.history.append({"role": "model", "content": reply})
