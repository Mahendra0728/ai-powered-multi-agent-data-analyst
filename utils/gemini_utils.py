from google import genai
from google.genai import errors
from dotenv import load_dotenv
import hashlib
import json
import os
from pathlib import Path
import tempfile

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
CACHE_VERSION = "gemini-rule-cache-v1"
CACHE_DIR = Path(__file__).resolve().parents[1] / ".agent_cache" / "gemini_responses"


def _cache_path(prompt, cache_key=None):
    material = json.dumps(
        {
            "version": CACHE_VERSION,
            "model": MODEL_NAME,
            "cache_key": cache_key,
            "prompt": prompt,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )

    key = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{key}.json"


def generate_response(prompt, cache_key=None):
    """Return Gemini output, reusing the first successful response for the
    exact same dataset fingerprint, prompt and model. The calling agent still
    executes and parses/validates the response on every workflow run.
    """

    path = _cache_path(prompt, cache_key)

    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))

            if (
                payload.get("version") == CACHE_VERSION
                and isinstance(payload.get("response"), str)
            ):
                print(f"Gemini rule cache hit: {path.stem[:12]}")
                return payload["response"]

        except (OSError, json.JSONDecodeError):
            # Ignore corrupt cache entries and regenerate.
            pass

    try:
        response = client.interactions.create(
            model=MODEL_NAME,
            input=prompt
        )

        output_text = response.output_text

        if not isinstance(output_text, str) or not output_text.strip():
            raise RuntimeError("Gemini returned an empty response.")

        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": CACHE_VERSION,
            "model": MODEL_NAME,
            "response": output_text
        }

        # Atomic write prevents partially-written cache files.
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=CACHE_DIR,
            delete=False,
            suffix=".tmp"
        ) as temp_file:
            json.dump(payload, temp_file, ensure_ascii=False, indent=2)
            temp_name = temp_file.name

        os.replace(temp_name, path)

        print(f"Gemini rule cache saved: {path.stem[:12]}")
        return output_text

    except errors.APIError as e:
        raise RuntimeError(f"Gemini API error: {e}")
