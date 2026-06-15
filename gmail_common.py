"""Shared Gmail helpers: OAuth credentials, the API service, and message parsing.

Auth model:
  * `gmail_auth.py` runs the *interactive* OAuth flow once and writes token.json.
  * Everything else (the MCP server) calls `load_service()`, which only uses the
    cached token (refreshing silently). It never opens a browser.

Files (kept next to this module, so the working directory doesn't matter):
  * credentials.json  - OAuth client you download from Google Cloud (Desktop app)
  * token.json        - cached user token, created by gmail_auth.py
"""

from __future__ import annotations

import base64
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

# Read/list/search + create drafts (modify) and send.
SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
]

_HERE = Path(__file__).resolve().parent
CREDENTIALS_PATH = _HERE / "credentials.json"
TOKEN_PATH = _HERE / "token.json"


class GmailAuthError(RuntimeError):
    """Raised when credentials are missing or can't be refreshed."""


def load_service():
    """Return an authorized Gmail API service using the cached token only."""
    from google.auth.transport.requests import Request

    if not TOKEN_PATH.exists():
        raise GmailAuthError(
            "Gmail is not authorized yet. Run `py gmail_auth.py` once to sign in."
        )
    creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
        else:
            raise GmailAuthError(
                "Gmail token is invalid. Re-run `py gmail_auth.py` to sign in again."
            )
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


# --------------------------------------------------------------------------- #
# Message parsing helpers
# --------------------------------------------------------------------------- #
def header(payload: dict, name: str) -> str:
    for h in payload.get("headers", []):
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data.encode("utf-8")).decode("utf-8", "replace")


def extract_body(payload: dict) -> str:
    """Walk the MIME tree and return the best plain-text body we can find."""
    # Prefer text/plain; fall back to a naive strip of text/html.
    plain, html = [], []

    def walk(part):
        mime = part.get("mimeType", "")
        body = part.get("body", {})
        data = body.get("data")
        if mime == "text/plain" and data:
            plain.append(_decode(data))
        elif mime == "text/html" and data:
            html.append(_decode(data))
        for sub in part.get("parts", []) or []:
            walk(sub)

    walk(payload)
    if plain:
        return "\n".join(plain).strip()
    if html:
        import re

        text = re.sub(r"<[^>]+>", " ", "\n".join(html))
        return re.sub(r"[ \t]+", " ", text).strip()
    return ""
