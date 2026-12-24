# EventPulse AI — Autonomous Inbox Executive Assistant & Event Scout

An automated Python & LLM backend system that monitors Gmail for time-sensitive event confirmations, hackathons, and academic/internship updates, extracts deadlines using **Gemini Structured Outputs (`Pydantic`)**, deduplicates state via **SQLite**, and delivers real-time 12-hour IST alerts via **Telegram**.

## System Architecture

```mermaid
flowchart LR
    A[Gmail API OAuth2] --> B{SQLite Idempotency Gate}
    C[Daily Event Scout<br/>T-Hub / Luma / Devfolio / HackerEarth] --> B
    B -- Unseen ID / URL --> D[Gemini 3.5 Flash Lite<br/>Pydantic JSON Guardrail]
    D -- is_event_email=True & Not Expired --> E[Telegram Bot Notifier<br/>12h IST Brief]
    E -- Delivery Confirmed --> F[(SQLite State Commit)]
