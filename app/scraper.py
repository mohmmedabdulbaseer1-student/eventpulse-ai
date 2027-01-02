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

def search_upcoming_events() -> Optional[str]:
    """
    Search Google for upcoming Hyderabad technology events.

    Uses Gemini Google Search Grounding.

    Returns:
        Grounded search results as text.
    """

    now = get_current_ist()

    current_date = now.strftime("%d %B %Y")

    watched_organizations = ", ".join(Config.WATCHED_ENTITIES)

    search_prompt = f"""
You are an expert technology event discovery research assistant.

CURRENT DATE:
{current_date}

LOCATION:
Hyderabad, Telangana, India.

YOUR TASK:
Find upcoming technology events, hackathons, developer
conferences, workshops, startup events, coding competitions,
AI/ML events, and innovation programs.

IMPORTANT ORGANIZATIONS AND PLATFORMS:

{watched_organizations}

SPECIFIC PLATFORMS TO INVESTIGATE:

1. GDG Hyderabad
2. Microsoft Reactor
3. T-Hub Hyderabad
4. Devfolio
5. Unstop
6. HackerEarth

SEARCH REQUIREMENTS:

1. Find events happening in Hyderabad.
2. Include online events accessible to Hyderabad students.
3. Include hackathons and coding competitions.
4. Include workshops, conferences and developer meetups.
5. Include startup and innovation programs.
6. Include events whose registration is already open.
7. Include events with early registrations.
8. Include events happening in February, March, April
   and later months of 2027.
9. Include events happening in the future even if their
   registration deadline is approaching.
10. Search official event websites and registration pages.

VERY IMPORTANT:

Do NOT restrict your search to events happening this week.

An event happening in February 2027 with registration
closing in January 2027 is extremely important.

An event happening in March 2027 with registration
currently open must also be discovered.

DO NOT:

- Invent events.
- Invent registration deadlines.
- Invent registration links.
- Include events that have already finished.
- Treat an event date as a registration deadline.
- Assume registration is open without evidence.

For every discovered event, find:

- Event title
- Organizer
- Location
- Event date
- Registration deadline
- Registration status
- Official registration URL
- Official source supporting the information

Prioritize official sources over third-party listings.

Return detailed research findings that can be processed
by a second AI extraction stage.
"""

    logger.info("Starting Google Search Grounding...")

    try:

        response = client.models.generate_content(
            model=Config.GEMINI_MODEL,

            contents=search_prompt,

            config=types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        google_search=types.GoogleSearch()
                    )
                ],

                temperature=0.2,
            ),
        )

        if not response.text:

            logger.warning("Google Search returned empty results.")

            return None

        logger.info("Google Search Grounding completed.")

        # Extract grounding metadata for additional evidence.

        grounding_context = []

        if response.candidates:

            metadata = response.candidates[0].grounding_metadata

            if metadata:

                if metadata.web_search_queries:

                    logger.info(
                        "Search queries: %s",
                        metadata.web_search_queries
                    )

                if metadata.grounding_chunks:

                    for chunk in metadata.grounding_chunks:

                        if chunk.web:

                            grounding_context.append(
                                f"Source: {chunk.web.title}\n"
                                f"URL: {chunk.web.uri}"
                            )

        grounded_sources = "\n\n".join(grounding_context)

        complete_research = f"""
GOOGLE SEARCH RESEARCH RESULTS:

{response.text}

ADDITIONAL GROUNDED SOURCES:

{grounded_sources}
"""

        return complete_research

    except Exception:

        logger.exception(
            "Google Search Grounding failed."
        )

        return None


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

13. Prefer official registration URLs.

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

if __name__ == "__main__":

    main()
