import os
import base64
import logging
from typing import List, Dict
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from app.config import Config

logger = logging.getLogger(__name__)

# Read-only permission: safest possible scope for Gmail
SCOPES = ["https://www." + "googleapis.com" + "/auth/gmail.readonly"]


def get_gmail_service():
    """Authenticates via OAuth2 and returns a Gmail API service client."""
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists("credentials.json"):
                raise FileNotFoundError("credentials.json not found in project root!")
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token_file:
            token_file.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)

def _extract_body(payload: dict) -> str:
    """Recursively extracts plain text body from Gmail message payload."""
    if "parts" in payload:
        for part in payload["parts"]:
            if part.get("mimeType") == "text/plain" and "data" in part.get("body", {}):
                return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="ignore")
            nested = _extract_body(part)
            if nested:
                return nested
    elif "data" in payload.get("body", {}):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="ignore")
    return ""

def fetch_candidate_emails(max_results: int = 20) -> List[Dict[str, str]]:
    """Fetches all recent emails (last 2 days) so the AI assistant can evaluate everything."""
    try:
        service = get_gmail_service()
        gmail_query = "newer_than:2d"

        results = service.users().messages().list(
            userId="me", q=gmail_query, maxResults=max_results
        ).execute()
        messages = results.get("messages", [])

        emails = []
        for msg in messages:
            msg_data = service.users().messages().get(
                userId="me", id=msg["id"], format="full"
            ).execute()
            headers = msg_data.get("payload", {}).get("headers", [])
            subject = next((h["value"] for h in headers if h["name"].lower() == "subject"), "No Subject")
            sender = next((h["value"] for h in headers if h["name"].lower() == "from"), "Unknown Sender")
            snippet = msg_data.get("snippet", "")
            body = _extract_body(msg_data.get("payload", {})) or snippet

            emails.append({
                "id": msg["id"],
                "subject": subject,
                "sender": sender,
                "content": f"From: {sender}\nSubject: {subject}\n\n{body[:3000]}",
            })
        logger.info(f"Fetched {len(emails)} recent emails from Gmail.")
        return emails
    except Exception as e:
        logger.error(f"Error fetching emails from Gmail: {e}")
        return []
if __name__ == "__main__":
    fetched = fetch_candidate_emails(max_results=5)
    for item in fetched:
        print(f"- [{item['id']}] {item['subject']} (from {item['sender']})")

