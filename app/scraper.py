import logging
from typing import List, Optional
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from app.config import Config
from app.database import EventDatabase
from app.notifier import send_discovered_event_alert

logger = logging.getLogger(__name__)

# Target event hubs to scan daily
EVENT_SOURCES = [
    {"name": "T-Hub Events", "url": "https://" + "t-hub.co/events/"},
    {"name": "Luma Hyderabad", "url": "https://" + "lu.ma/hyderabad"},
    {"name": "Devfolio Hackathons", "url": "https://" + "devfolio.co/hackathons"},
    {"name": "Unstop Hackathons", "url": "https://" + "unstop.com"},
]

class DiscoveredEvent(BaseModel):
    title: str = Field(description="Official name of the event, meetup, or hackathon.")
    event_date: Optional[str] = Field(default=None, description="Event date or deadline if visible on the page.")
    event_url: str = Field(description="Direct URL to the event or registration page.")
    is_relevant_to_baseer: bool = Field(
        description="True ONLY if relevant to AI, software engineering, startups, hackathons, or tech students in Hyderabad or online."
    )

class DiscoveredEventsList(BaseModel):
    events: List[DiscoveredEvent] = Field(default_factory=list)

def _fetch_clean_page_text(url: str) -> str:
    """Fetches webpage HTML and extracts readable text + links cleanly."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "footer"]):
        tag.decompose()

    # Keep anchor text paired with href so Gemini sees exact registration URLs
    lines = []
    for a in soup.find_all("a", href=True):
        text = a.get_text(" ", strip=True)
        href = a["href"]
        if text and len(text) > 5 and href.startswith("http"):
            lines.append(f"{text} -> {href}")

    page_text = soup.get_text("\n", strip=True)[:6000]
    links_text = "\n".join(lines[:60])
    return f"PAGE TEXT:\n{page_text}\n\nEXTRACTED LINKS:\n{links_text}"

def run_event_scout() -> int:
    """Scans target event portals, filters with Gemini, deduplicates in SQLite, and alerts via Telegram."""
    logger.info("Starting EventPulse AI Daily Event Scout...")
    Config.validate()
    db = EventDatabase()
    client = genai.Client(api_key=Config.GEMINI_API_KEY, http_options={"timeout": 20000})

    new_discoveries = 0

    for source in EVENT_SOURCES:
        name = source["name"]
        url = source["url"]
        logger.info(f"Scanning {name} ({url})...")

        try:
            raw_content = _fetch_clean_page_text(url)
            prompt = (
                f"You are EventPulse AI scouting opportunities from {name} for a BCA student in Hyderabad "
                "interested in AI, Python backend, startups, and hackathons.\n"
                "Extract up to 5 real, upcoming events or hackathons from the content below. "
                "Only include valid http/https event URLs present in the text.\n\n"
                f"{raw_content}"
            )

            response = client.models.generate_content(
                model=Config.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DiscoveredEventsList,
                    temperature=0.1,
                ),
            )
            parsed: DiscoveredEventsList | None = response.parsed
            if not parsed or not parsed.events:
                logger.info(f"No structured events extracted from {name}.")
                continue

            for ev in parsed.events:
                if not ev.is_relevant_to_baseer:
                    continue
                if db.is_event_seen(ev.event_url):
                    logger.info(f"Skipping already seen event: {ev.title}")
                    continue

                delivered = send_discovered_event_alert(
                    title=ev.title,
                    source=name,
                    event_date=ev.event_date,
                    url=ev.event_url,
                )
                if delivered:
                    db.mark_event_seen(ev.event_url, ev.title)
                    new_discoveries += 1

        except Exception as e:
            logger.warning(f"Could not scan {name}: {e}")

    logger.info(f"Event Scout finished. New events discovered: {new_discoveries}")
    return new_discoveries

if __name__ == "__main__":
    run_event_scout()
