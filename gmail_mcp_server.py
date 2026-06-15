"""A local Gmail MCP server exposing read/search/send tools over stdio.

Launched as a subprocess by the chatbot (app.py). Uses the cached token created
by gmail_auth.py — it never opens a browser.

Safety: send_email creates a DRAFT by default. It only sends for real when the
environment variable GMAIL_ALLOW_SEND=1 (the app sets this from a sidebar toggle).
"""

from __future__ import annotations

import base64
import os
from email.message import EmailMessage

from mcp.server.fastmcp import FastMCP

import gmail_common as gc

mcp = FastMCP("gmail")


def _format_list(service, ids: list[str], include_body: bool = False) -> str:
    if not ids:
        return "No matching emails found."
    lines = []
    for mid in ids:
        if include_body:
            msg = (
                service.users()
                .messages()
                .get(userId="me", id=mid, format="full")
                .execute()
            )
        else:
            msg = (
                service.users()
                .messages()
                .get(userId="me", id=mid, format="metadata",
                     metadataHeaders=["From", "Subject", "Date"])
                .execute()
            )
        p = msg.get("payload", {})
        block = (
            f"- id={mid}\n"
            f"  From: {gc.header(p, 'From')}\n"
            f"  Date: {gc.header(p, 'Date')}\n"
            f"  Subject: {gc.header(p, 'Subject')}\n"
        )
        if include_body:
            body = gc.extract_body(p)
            if len(body) > 2500:
                body = body[:2500] + "…[truncated]"
            block += f"  Body: {body}"
        else:
            block += f"  Snippet: {msg.get('snippet', '')}"
        lines.append(block)
    return "\n".join(lines)


@mcp.tool()
def list_recent_emails(max_results: int = 10, include_body: bool = False) -> str:
    """List the most recent emails in the inbox.

    To summarize several emails, set include_body=True so you get their full
    content in ONE call (avoids many separate read_email calls and rate limits).

    Args:
        max_results: How many emails to return (1-25).
        include_body: If True, include each email's full body, not just a snippet.
    """
    service = gc.load_service()
    max_results = max(1, min(max_results, 25))
    resp = (
        service.users()
        .messages()
        .list(userId="me", labelIds=["INBOX"], maxResults=max_results)
        .execute()
    )
    ids = [m["id"] for m in resp.get("messages", [])]
    return _format_list(service, ids, include_body)


@mcp.tool()
def search_emails(query: str, max_results: int = 10, include_body: bool = False) -> str:
    """Search emails using Gmail search syntax (e.g. 'from:bob is:unread newer_than:7d').

    To summarize several results, set include_body=True so you get their full
    content in ONE call (avoids many separate read_email calls and rate limits).

    Args:
        query: A Gmail search query.
        max_results: How many results to return (1-25).
        include_body: If True, include each email's full body, not just a snippet.
    """
    service = gc.load_service()
    max_results = max(1, min(max_results, 25))
    resp = (
        service.users()
        .messages()
        .list(userId="me", q=query, maxResults=max_results)
        .execute()
    )
    ids = [m["id"] for m in resp.get("messages", [])]
    return _format_list(service, ids, include_body)


@mcp.tool()
def read_email(message_id: str) -> str:
    """Read the full content of one email by its id.

    Args:
        message_id: The Gmail message id (from list/search results).
    """
    service = gc.load_service()
    msg = (
        service.users()
        .messages()
        .get(userId="me", id=message_id, format="full")
        .execute()
    )
    p = msg.get("payload", {})
    body = gc.extract_body(p)
    if len(body) > 8000:
        body = body[:8000] + "\n[...truncated...]"
    return (
        f"From: {gc.header(p, 'From')}\n"
        f"To: {gc.header(p, 'To')}\n"
        f"Date: {gc.header(p, 'Date')}\n"
        f"Subject: {gc.header(p, 'Subject')}\n\n"
        f"{body}"
    )


@mcp.tool()
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email, or save it as a draft.

    By default this creates a DRAFT (safe). It only sends for real when the app
    has enabled sending. Always confirm the recipient, subject and body with the
    user before calling this.

    Args:
        to: Recipient email address.
        subject: Email subject line.
        body: Plain-text email body.
    """
    service = gc.load_service()
    message = EmailMessage()
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body)
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

    if os.environ.get("GMAIL_ALLOW_SEND") == "1":
        sent = (
            service.users()
            .messages()
            .send(userId="me", body={"raw": raw})
            .execute()
        )
        return f"Email SENT to {to} (id={sent.get('id')})."
    draft = (
        service.users()
        .drafts()
        .create(userId="me", body={"message": {"raw": raw}})
        .execute()
    )
    return (
        f"Sending is disabled, so I saved a DRAFT to {to} "
        f"(draft id={draft.get('id')}). Enable 'Allow sending' in the sidebar to send."
    )


if __name__ == "__main__":
    mcp.run()
