import argparse
import logging
from app.config import Config
from app.database import EventDatabase
from app.gmail_client import fetch_candidate_emails
from app.ai_extractor import extract_event_details
from app.notifier import send_telegram_alert
from app.scraper import run_event_scout

logger = logging.getLogger(__name__)

def run_inbox_pipeline() -> None:
    """Runs the complete end-to-end Gmail -> Gemini -> Telegram -> SQLite pipeline."""
    logger.info("Starting EventPulse AI Inbox Pipeline...")
    Config.validate()
    db = EventDatabase()

    emails = fetch_candidate_emails(max_results=20)
    if not emails:
        logger.info("No recent emails found.")
        return

    new_alerts_sent = 0

    for mail in emails:
        msg_id = mail["id"]

        if db.is_email_processed(msg_id):
            logger.info(f"Skipping already processed email: {mail['subject']}")
            continue

        logger.info(f"Analyzing new email with Gemini: '{mail['subject']}'")
        extracted = extract_event_details(mail["content"])

        if extracted is None:
            logger.warning(f"Skipping email '{msg_id}' due to AI error (will retry next run).")
            continue

        if extracted.is_event_email:
            delivered = send_telegram_alert(extracted)
            if delivered:
                new_alerts_sent += 1
            db.mark_email_processed(msg_id, extracted.event_name)
        else:
            logger.info(f"Ignored non-important email: '{mail['subject']}'")
            db.mark_email_processed(msg_id, "Non-Important / Ignored")

    logger.info(f"Inbox pipeline finished. New alerts delivered: {new_alerts_sent}")

def main() -> None:
    parser = argparse.ArgumentParser(description="EventPulse AI Autonomous Assistant")
    parser.add_argument(
        "--mode",
        choices=["inbox", "scout", "all"],
        default="all",
        help="Choose which pipeline to run: inbox, scout, or all",
    )
    args = parser.parse_args()

    if args.mode in ("inbox", "all"):
        run_inbox_pipeline()
    if args.mode in ("scout", "all"):
        run_event_scout()

if __name__ == "__main__":
    main()
