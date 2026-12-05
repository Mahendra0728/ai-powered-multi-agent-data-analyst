from google import genai
from google.genai import errors
from dotenv import load_dotenv
import os

load_dotenv()

# 1. Get API key from local environment (.env)
api_key = os.getenv("GEMINI_API_KEY")

# 2. If unavailable, get API key from Streamlit Cloud Secrets
if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

# 3. Stop if API key is unavailable
if not api_key:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"
CACHE_VERSION = "gemini-rule-cache-v2-private"


def generate_response(prompt, cache_key=None):
    """Send one privacy-minimized prompt without a shared on-disk cache."""

    try:
        response = client.interactions.create(
            model=MODEL_NAME,
            input=prompt
        )

        output_text = response.output_text

        if not isinstance(output_text, str) or not output_text.strip():
            raise RuntimeError("Gemini returned an empty response.")

        # Do not persist provider responses. A process-global disk cache can
        # leak one Streamlit user's outputs to another session.
        return output_text

    except errors.APIError as e:
        raise RuntimeError(f"Gemini API error: {e}")
