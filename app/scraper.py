"""
EventPulse AI - Intelligent Event Scout
----------------------------------------
Discovers upcoming Hyderabad tech events using:
1. Gemini + Google Search Grounding
2. Gemini + Pydantic structured extraction
3. SQLite deduplication
4. Telegram notifications

Python 3.12+
"""

import json
import logging
import sqlite3
import inspect

from datetime import datetime, date, timezone, timedelta
from typing import Optional
from google import genai
from google.genai import types

from pydantic import BaseModel, Field, ConfigDict

from app.config import Config

from app.database import EventDatabase

from app.notifier import send_discovered_event_alert


# ============================================================
# CONFIGURATION
# ============================================================

IST = timezone(timedelta(hours=5, minutes=30))

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

client = genai.Client(api_key=Config.GEMINI_API_KEY)

database = EventDatabase()


# ============================================================
# PYDANTIC SCHEMAS
# ============================================================

class DiscoveredEvent(BaseModel):
    """Structured information about a discovered tech event."""

    model_config = ConfigDict(extra="ignore")


    title: str = Field(
        description="Official name of the event or hackathon."
    )

    organizer: str = Field(
        description="Organization hosting the event."
    )

    motive: str = Field(
        description="Short explanation of what the event is about."
    )

    registration_deadline: Optional[str] = Field(
        default=None,
        description="Registration deadline in YYYY-MM-DD format."
    )

    event_date: Optional[str] = Field(
        default=None,
        description="Event start date in YYYY-MM-DD format."
    )

    registration_url: Optional[str] = Field(
        default=None,
        description="Direct event registration or official event URL."
    )

    is_registration_still_open: bool = Field(
        description="Whether registration is currently open."
    )


class EventExtractionResult(BaseModel):
    """Collection of extracted events."""

    events: list[DiscoveredEvent] = Field(
        default_factory=list
    )


# ============================================================
# DATE UTILITIES
# ============================================================

def get_current_ist() -> datetime:
    """Return current Indian Standard Time."""

    return datetime.now(IST)


def parse_event_date(value: Optional[str]) -> Optional[date]:
    """
    Convert a date string into a Python date.

    Supports:
    YYYY-MM-DD
    DD-MM-YYYY
    DD/MM/YYYY
    """

    if not value:
        return None

    value = value.strip()

    formats = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue

    logger.warning("Invalid date received: %s", value)

    return None


# ============================================================
# STEP 1: GOOGLE SEARCH GROUNDING
# ============================================================
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

def search_upcoming_events() -> Optional[str]:
    """Searches live Google News RSS feeds for upcoming Hyderabad tech events & hackathons (100% Free, Zero Dependencies)."""
    now = get_current_ist()
    current_date = now.strftime("%d %B %Y")

    queries = [
        "GDG Hyderabad event OR workshop registration 2027",
        "Microsoft Reactor Hyderabad developer event OR meetup 2027",
        "T-Hub Hyderabad startup summit OR AI event registration 2027",
        "Hyderabad hackathon 2027 Devfolio OR Unstop OR HackerEarth registration",
        "Hyderabad AI ML conference OR coding competition 2027 registration",
        "Knowledge City OR HITEC City Hyderabad tech event 2027",
        "Bosch OR SAP Labs OR Deutsche Borse Hyderabad tech event 2027",
    ]

    logger.info("Starting free live Google News RSS search for Hyderabad events...")
    collected_results = [f"CURRENT DATE: {current_date}\nLOCATION: Hyderabad, Telangana, India\n"]
    seen_links = set()

    for q in queries:
        logger.info("Searching: %s", q)
        params = urllib.parse.urlencode({"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
        rss_url = urllib.parse.urlunparse(("https", "news." + "google.com", "/rss/search", "", params, ""))

        try:
            req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                xml_data = resp.read()

            root = ET.fromstring(xml_data)
            items = root.findall(".//item")[:5]
            logger.info("Found %d live search hits.", len(items))

            for item in items:
                title = item.findtext("title", default="").strip()
                link = item.findtext("link", default="").strip()
                pub_date = item.findtext("pubDate", default="").strip()
                if link and link not in seen_links:
                    seen_links.add(link)
                    collected_results.append(
                        f"Title: {title}\n"
                        f"Published: {pub_date}\n"
                        f"URL: {link}\n"
                    )
            time.sleep(0.5)
        except Exception as e:
            logger.warning("Query failed (%s): %s", q, e)

    if len(collected_results) <= 1:
        logger.warning("No search results found.")
        return None

    return "\n---\n".join(collected_results)



# ============================================================
# STEP 2: PYDANTIC STRUCTURED EXTRACTION
# ============================================================

def extract_events(search_results: str) -> list[DiscoveredEvent]:
    """
    Extract structured event information from grounded
    Google Search results using Gemini and Pydantic.
    """

    now = get_current_ist()

    current_date = now.strftime("%Y-%m-%d")

    extraction_prompt = f"""
You are an expert event information extraction system.

CURRENT DATE:
{current_date}

TIMEZONE:
Asia/Kolkata (IST).

Your task is to extract real technology events from
the supplied Google Search research.

RESEARCH DATA:

{search_results}

EXTRACTION RULES:

1. Extract only events supported by the research.

2. Focus on Hyderabad technology events and relevant
   online events.

3. Extract hackathons, coding competitions, developer
   meetups, workshops, conferences and startup programs.

4. Include events happening in future months.

5. Do not ignore February, March or later events simply
   because registration closes earlier.

6. registration_deadline must represent the last date
   to register, NOT the event date.

7. event_date must represent when the actual event happens.

8. Convert dates into YYYY-MM-DD format.

9. If a date is unknown, use null.

10. If the registration status cannot be established,
    do not assume registration is open.

11. is_registration_still_open must be false if the
    registration deadline has already passed.

12. If the official registration page explicitly says
    registration is open and no deadline is published,
    registration may be considered open.

13. Always populate registration_url with the exact URL provided in the research item (even if it is a news article or announcement link). Never return null for registration_url when a URL is present in the research item.

14. Do not invent URLs, event titles or dates.

15. Avoid duplicate events with slightly different names.

16. Do not include events that have already finished.

17. Do not include expired registrations.

18. Do not include generic organization announcements
    unless they describe an actual event or program.

19. Include only events with sufficient evidence.

Return the extracted events using the requested
structured schema.
"""

    logger.info("Starting structured event extraction...")

    try:

        response = client.models.generate_content(
            model=Config.GEMINI_MODEL,

            contents=extraction_prompt,

            config=types.GenerateContentConfig(
                response_mime_type="application/json",

                response_schema=EventExtractionResult,

                temperature=0.1,
            ),
        )

        # Prefer the SDK's parsed Pydantic response.

        if response.parsed:

            result = response.parsed

            if isinstance(result, EventExtractionResult):

                events = result.events

            else:

                events = EventExtractionResult.model_validate(
                    result
                ).events

        else:

            if not response.text:

                logger.warning(
                    "Gemini returned an empty extraction response."
                )

                return []

            result = EventExtractionResult.model_validate_json(
                response.text
            )

            events = result.events

        logger.info(
            "Extracted %d events.",
            len(events)
        )

        return events

    except Exception:

        logger.exception(
            "Structured event extraction failed."
        )

        return []


# ============================================================
# EVENT VALIDATION
# ============================================================

def validate_event(event: DiscoveredEvent) -> bool:
    """
    Validate an event before sending notifications.

    Rejects:
    - Missing event titles
    - Missing registration URLs
    - Closed registrations
    - Expired registration deadlines
    - Events that already happened
    """

    now = get_current_ist().date()

    # Event title validation.

    if not event.title or not event.title.strip():

        logger.warning("Rejected event: Missing title.")

        return False

    # Registration URL validation.

    if not event.registration_url:

        logger.warning(
            "Rejected %s: Missing registration URL.",
            event.title
        )

        return False

    event_url = event.registration_url.strip()

    if not event_url.startswith(("https://", "http://")):

        logger.warning(
            "Rejected %s: Invalid registration URL.",
            event.title
        )

        return False

    # Registration status validation.

    if not event.is_registration_still_open:

        logger.info(
            "Skipping closed registration: %s",
            event.title
        )

        return False

    # Registration deadline validation.

    deadline = parse_event_date(
        event.registration_deadline
    )

    if deadline and deadline < now:

        logger.info(
            "Skipping expired registration: %s",
            event.title
        )

        return False

    # Event date validation.

    event_date = parse_event_date(
        event.event_date
    )

    if event_date and event_date < now:

        logger.info(
            "Skipping past event: %s",
            event.title
        )

        return False

    return True


# ============================================================
# SQLITE DEDUPLICATION
# ============================================================

def is_event_duplicate(event: DiscoveredEvent) -> bool:
    """
    Check whether an event has already been discovered.
    """

    try:

        return database.is_event_seen(
            event.registration_url
        )

    except Exception:

        logger.exception(
            "Database duplicate check failed."
        )

        # Fail closed to avoid sending duplicate alerts
        # when the database cannot be checked.

        return True


def mark_event_as_seen(event: DiscoveredEvent) -> None:
    """
    Save the discovered event in SQLite.

    Uses the existing seen_events table.
    """

    try:

        with sqlite3.connect(Config.DB_PATH) as connection:

            connection.execute(
                """
                INSERT OR IGNORE INTO seen_events
                (
                    event_url,
                    event_name,
                    discovered_at
                )
                VALUES (?, ?, ?)
                """,

                (
                    event.registration_url,
                    event.title,
                    get_current_ist().isoformat(),
                )
            )

            connection.commit()

        logger.info(
            "Saved event to database: %s",
            event.title
        )

    except Exception:

        logger.exception(
            "Failed to save event: %s",
            event.title
        )

        raise


# ============================================================
# TELEGRAM NOTIFICATION
# ============================================================

def notify_event(event: DiscoveredEvent) -> bool:
    """
    Send a discovered event through the existing notifier.

    Supports notifier functions accepting either:
    - A single event dictionary.
    - Individual named event fields.
    """

    event_data = event.model_dump()

    try:

        signature = inspect.signature(
            send_discovered_event_alert
        )

        parameters = signature.parameters

        # Standard dictionary-based notifier.

        if len(parameters) == 1:

            send_discovered_event_alert(event_data)

        else:

            # Adapt to the existing notifier's argument names.

            aliases = {
                "title": event.title,
                "event_name": event.title,

                "organizer": event.organizer,

                "motive": event.motive,
                "description": event.motive,

                "registration_deadline": event.registration_deadline,
                "deadline": event.registration_deadline,

                "event_date": event.event_date,

                "registration_url": event.registration_url,
                "event_url": event.registration_url,
                "url": event.registration_url,

                "is_registration_still_open": (
                    event.is_registration_still_open
                ),
            }

            kwargs = {}

            for name, parameter in parameters.items():

                if name in aliases:

                    kwargs[name] = aliases[name]

                elif parameter.default is inspect.Parameter.empty:

                    raise TypeError(
                        f"Unsupported required notifier argument: {name}"
                    )

            send_discovered_event_alert(**kwargs)

        logger.info(
            "Telegram notification sent: %s",
            event.title
        )

        return True

    except Exception:

        logger.exception(
            "Failed to notify event: %s",
            event.title
        )

        return False


# ============================================================
# MAIN EVENT SCOUT
# ============================================================

def run_scout() -> int:
    """
    Main EventPulse AI event discovery pipeline.

    Workflow:
    1. Google Search Grounding
    2. Gemini structured extraction
    3. Event validation
    4. SQLite deduplication
    5. Telegram notification
    6. Database insertion

    Returns:
        Number of successfully notified new events.
    """

    logger.info("=" * 55)

    logger.info(
        "EVENTPULSE AI - EVENT SCOUT STARTED"
    )

    logger.info(
        "Current IST: %s",
        get_current_ist().strftime(
            "%d %B %Y, %I:%M %p"
        )
    )

    logger.info("=" * 55)

    notified_count = 0

    # STEP 1: Search Google.

    search_results = search_upcoming_events()

    if not search_results:

        logger.warning(
            "No search results. Scout stopping."
        )

        return 0

    # STEP 2: Extract events.

    events = extract_events(search_results)

    if not events:

        logger.info(
            "No events discovered during this scan."
        )

        return 0

    logger.info(
        "Processing %d discovered events...",
        len(events)
    )

    # STEP 3: Process every event.

    for event in events:

        logger.info(
            "Checking event: %s",
            event.title
        )

        try:

            # Validate event.

            if not validate_event(event):

                continue

            # Check duplicates.

            if is_event_duplicate(event):

                logger.info(
                    "Duplicate event skipped: %s",
                    event.title
                )

                continue

            # Send Telegram notification.

            notification_sent = notify_event(event)

            if not notification_sent:

                continue

            # Save only after successful notification.

            mark_event_as_seen(event)

            notified_count += 1

        except Exception:

            logger.exception(
                "Unexpected error processing: %s",
                event.title
            )

            continue

    # FINAL SUMMARY.

    logger.info("=" * 55)

    logger.info(
        "EVENTPULSE AI SCOUT COMPLETED"
    )

    logger.info(
        "Total discovered: %d",
        len(events)
    )

    logger.info(
        "Successfully notified: %d",
        notified_count
    )

    logger.info("=" * 55)

    return notified_count


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================

def run_event_scout() -> int:
    """Primary entrypoint called by app.main."""
    return run_scout()


def scout_events() -> int:
    """Alternative entrypoint for the event scout."""
    return run_scout()


def main() -> None:
    """Standalone execution entrypoint."""
    run_scout()


if __name__ == "__main__":
    main()