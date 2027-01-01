import logging
from datetime import datetime
import requests
from app.config import Config
from app.ai_extractor import EventExtractionSchema

logger = logging.getLogger(__name__)

def parse_deadline(deadline_iso: str | None) -> datetime | None:
    """Parses ISO deadline string into a naive local datetime object."""
    if not deadline_iso:
        return None
    try:
        clean_iso = deadline_iso.split("+")[0].replace("Z", "")
        return datetime.fromisoformat(clean_iso)
    except ValueError:
        logger.warning(f"Could not parse deadline format: {deadline_iso}")
        return None

def format_12h_ist(deadline_dt: datetime | None) -> str:
    """Formats datetime into clean 12-hour AM/PM IST string (e.g., 26 Jan 2027, 05:00 PM IST)."""
    if not deadline_dt:
        return "No strict deadline mentioned"
    return deadline_dt.strftime("%d %b %Y, %I:%M %p IST")

def send_telegram_alert(event: EventExtractionSchema) -> bool:
    """Sends an executive-assistant Telegram brief for important, non-expired emails."""
    if not event.is_event_email:
        logger.info("Non-important email; skipping Telegram alert.")
        return False

    deadline_dt = parse_deadline(event.deadline_iso)
    if deadline_dt and deadline_dt < datetime.now():
        logger.info(f"Skipping expired item '{event.event_name}' (Deadline: {event.deadline_iso})")
        return False

    urgency_badge = "🔥 URGENT BRIEF" if event.urgency == "HIGH" else "🤖 ASSISTANT BRIEF"
    formatted_time = format_12h_ist(deadline_dt)

    message_lines = [
        f"*{urgency_badge}* | `{event.category or 'IMPORTANT'}`",
        f"*Topic:* {event.event_name or 'Important Update'}",
    ]
    if event.assistant_summary:
        message_lines.append(f"*Summary:* {event.assistant_summary}")
    if event.required_action:
        message_lines.append(f"*Next Step:* {event.required_action}")
    message_lines.append(f"*Deadline:* `{formatted_time}`")

    if event.action_url:
        message_lines.append(f"*Link:* {event.action_url}")

    payload = {
        "chat_id": Config.TELEGRAM_CHAT_ID,
        "text": "\n".join(message_lines),
        "parse_mode": "Markdown",
    }

    url = "https://" + "api.telegram.org/bot" + str(Config.TELEGRAM_BOT_TOKEN) + "/sendMessage"

    try:
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        logger.info(f"Assistant brief delivered for: {event.event_name}")
        return True
    except Exception as e:
        logger.error(f"Failed to send Telegram alert: {e}")
        return False

def send_discovered_event_alert(
    title: str,
    organizer: str,
    motive: str,
    registration_deadline: str,
    event_date: str,
    url: str,
) -> bool:
    """Sends a rich Telegram card for newly discovered events with open pre-registration."""
    message_lines = [
        f"🔭 *EARLY REGISTRATION OPEN* | `{organizer}`",
        f"*Event:* {title}",
        f"*Main Motive:* {motive}",
        f"*Register By:* `{registration_deadline}`",
        f"*Event Date:* `{event_date}`",
        f"*Register Here:* {url}",
    ]
    payload = {
        "chat_id": Config.TELEGRAM_CHAT_ID,
        "text": "\n".join(message_lines),
        "parse_mode": "Markdown",
    }
    api_url = "https://" + "api.telegram.org/bot" + str(Config.TELEGRAM_BOT_TOKEN) + "/sendMessage"

    try:
        response = requests.post(api_url, json=payload, timeout=10)
        response.raise_for_status()
        logger.info(f"Discovery alert sent for: {title}")
        return True
    except Exception as e:
        logger.error(f"Failed to send discovery alert: {e}")
        return False
