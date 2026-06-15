"""One-time interactive Gmail sign-in.

Run this ONCE (and again only if you revoke access or change scopes):

    py gmail_auth.py

It opens your browser, asks you to grant access, and writes token.json next to
this script. After that, the chatbot's MCP server uses the cached token silently.

Prerequisite: download an OAuth "Desktop app" client from Google Cloud Console
and save it as credentials.json in this folder. See README.md for the steps.
"""

from google_auth_oauthlib.flow import InstalledAppFlow

from gmail_common import CREDENTIALS_PATH, SCOPES, TOKEN_PATH


def main() -> None:
    if not CREDENTIALS_PATH.exists():
        raise SystemExit(
            f"Missing {CREDENTIALS_PATH.name}. Download an OAuth 'Desktop app' "
            "client from Google Cloud Console and save it as credentials.json "
            "in this folder (see README.md)."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
    creds = flow.run_local_server(port=0)
    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    print(f"\nSuccess. Saved token to {TOKEN_PATH}. You can now use Gmail in the app.")


if __name__ == "__main__":
    main()
