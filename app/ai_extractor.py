import logging
from datetime import datetime
from typing import Optional, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from app.config import Config

logger = logging.getLogger(__name__)

class EventExtractionSchema(BaseModel):
    is_event_email: bool = Field(
        description=(
            "True ONLY if this email is genuinely important for Baseer—such as a tech event, "
            "hackathon, startup summit, volunteer confirmation, internship/job update, or urgent "
            "college/academic deadline requiring action. False for ads, newsletters, OTPs, or routine receipts."
        )
    )
    category: Optional[Literal["CONFIRMATION", "HACKATHON", "SUMMIT_MEETUP", "INTERNSHIP_CAREER", "COLLEGE_ACADEMIC", "OTHER"]] = Field(
        default=None,
        description="Category of the important email."
    )
    urgency: Optional[Literal["HIGH", "MEDIUM", "LOW"]] = Field(
        default=None,
        description="HIGH if deadline is within 48 hours or marked urgent/mandatory; MEDIUM if within a week; LOW otherwise."
    )
    event_name: Optional[str] = Field(
        default=None,
        description="Short title of the event, company, or opportunity."
    )
    assistant_summary: Optional[str] = Field(
        default=None,
        description="A crisp, friendly 1-2 sentence executive assistant summary explaining why this email matters."
    )
    required_action: Optional[str] = Field(
        default=None,
        description="Clear 1-line action item Baseer needs to take."
    )
    deadline_iso: Optional[str] = Field(
        default=None,
        description="Exact deadline in ISO format YYYY-MM-DDTHH:MM:SS (IST +05:30). Resolve relative words like 'tomorrow' using the current IST timestamp."
    )
    action_url: Optional[str] = Field(
        default=None,
        description="Direct URL link to complete the form, RSVP, or portal action, if present."
    )

def extract_event_details(email_text: str) -> Optional[EventExtractionSchema]:
    """Acts as Baseer's personal AI assistant to triage, summarize, and extract deadlines from any email."""
    try:
        client = genai.Client(
            api_key=Config.GEMINI_API_KEY,
            http_options={"timeout": 15000}
        )
        current_ist = datetime.now().strftime("%Y-%m-%d %H:%M:%S (IST)")
        watched_list = ", ".join(Config.WATCHED_ENTITIES)
        prompt = (
            f"Current Date & Time: {current_ist}\n"
            "You are EventPulse AI, the personal executive assistant for Baseer (a 1st-year BCA student "
            "in Hyderabad aiming for AI/Backend engineering internships, T-Hub events, hackathons, and German tech GCCs).\n"
            f"Priority Organizations & Companies: {watched_list}\n\n"
            "Read the email below and decide if it is important enough to notify Baseer:\n"
            "- Set is_event_email=True for: event/volunteer confirmations, hackathons, startup meetups, "
            "internship/coding assessments, or important college exam/academic notices.\n"
            "- Set is_event_email=False for: promotional spam, generic newsletters, social media notifications, "
            "OTPs, or automated security/login alerts.\n"
            "- Write assistant_summary in a helpful, concise executive-assistant tone.\n\n"
            f"EMAIL CONTENT:\n{email_text}"
        )

        response = client.models.generate_content(
            model=Config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=EventExtractionSchema,
                temperature=0.1,
            ),
        )
        return response.parsed

    except Exception as e:
        logger.error(f"Gemini extraction failed: {e}")
        return None
