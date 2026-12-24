import os
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

class Config:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
    GEMINI_MODEL = "gemini-3.5-flash-lite"
    DB_PATH = "eventpulse.db"

    @classmethod
    def validate(cls):
        if not cls.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing in .env")
        if not cls.TELEGRAM_BOT_TOKEN:
            raise ValueError("TELEGRAM_BOT_TOKEN is missing in .env")
        if not cls.TELEGRAM_CHAT_ID:
            raise ValueError("TELEGRAM_CHAT_ID is missing in .env")
import os
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

class Config:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
    GEMINI_MODEL = "gemini-3.5-flash-lite"
    DB_PATH = "eventpulse.db"

    # Organizations, Hackathon Platforms & Target Tech Companies
    WATCHED_ENTITIES = [
        # Hyderabad Startup & Innovation Hubs
        "T-Hub", "T-Works", "WE Hub", "MATH", "Telangana", "IIIT-H", "ISB",
        # Hackathon & Event Platforms
        "Devfolio", "Unstop", "Luma", "lu.ma", "Eventbrite", "HackerEarth", "Kaggle",
        # Target Tech & German GCC Companies
        "Google", "Microsoft", "Amazon", "SAP", "Bosch", "Siemens", "NVIDIA", "Qualcomm"
    ]

    @classmethod
    def validate(cls):
        if not cls.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing in .env")
        if not cls.TELEGRAM_BOT_TOKEN:
            raise ValueError("TELEGRAM_BOT_TOKEN is missing in .env")
        if not cls.TELEGRAM_CHAT_ID:
            raise ValueError("TELEGRAM_CHAT_ID is missing in .env")
