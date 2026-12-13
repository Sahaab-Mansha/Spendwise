"""Optional natural-language summary of insights via the Groq API.

Privacy: only *aggregated* figures (KPIs and the already-computed insight
sentences) are sent – never raw transactions, descriptions or account data.
The feature is disabled unless ``GROQ_API_KEY`` is configured.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env_file(path: Path = ENV_FILE) -> bool:
    """Load KEY=value pairs from the project's .env file into the environment.

    Variables already set in the real environment win (override=False), so a
    deployment can always override the file. Returns True if a file was read.
    """
    if not path.is_file():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv missing: fall back to a minimal parser
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.removeprefix("export ").strip()
            os.environ.setdefault(k, v.strip().strip("\"'"))
        return True
    return load_dotenv(path, override=False)


load_env_file()

DEFAULT_MODEL = "openai/gpt-oss-120b"
# Model used for web lookups of unknown merchants (needs Groq's built-in browser_search tool).
DEFAULT_SEARCH_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = (
    "You are a careful personal-finance assistant for a user in Pakistan. You receive "
    "pre-computed spending statistics and observations. Write a short, friendly summary "
    "(120-180 words) followed by 3 concrete, practical suggestions as a bulleted list. "
    "Use ONLY the numbers provided – never invent figures. Amounts are in {currency}. "
    "Unusual transactions are statistical outliers, never call them fraud. "
    "Do not give investment, legal or tax advice."
)


def _secret(name: str) -> str | None:
    """Look up a setting: environment / .env first, then Streamlit secrets."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        v = st.secrets.get(name)
        return str(v).strip() or None if v else None
    except Exception:
        return None


def is_configured() -> bool:
    return bool(_secret("GROQ_API_KEY"))


def model_name() -> str:
    return _secret("GROQ_MODEL") or DEFAULT_MODEL


def build_prompt(kpis: dict, insights: list[dict], currency: str) -> str:
    lines = ["Key figures for the selected period:"]
    lines += [f"- {k}: {v}" for k, v in kpis.items()]
    lines.append("\nObservations computed from the data:")
    lines += [f"- [{i['severity']}] {i['title']}: {i['detail']}" for i in insights]
    return "\n".join(lines)


def explain(kpis: dict, insights: list[dict], currency: str = "PKR") -> str:
    """Return an LLM-written summary. Raises RuntimeError with a user-facing message."""
    key = _secret("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Groq is not configured. Set GROQ_API_KEY to enable AI summaries.")
    try:
        from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError
    except ImportError as exc:
        raise RuntimeError("The 'groq' package is not installed (pip install groq).") from exc

    client = Groq(api_key=key, timeout=30.0, max_retries=2)
    try:
        resp = client.chat.completions.create(
            model=model_name(),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(currency=currency)},
                {"role": "user", "content": build_prompt(kpis, insights, currency)},
            ],
            temperature=0.3,
            max_tokens=700,
        )
    except AuthenticationError as exc:
        raise RuntimeError("Groq rejected the API key. Check GROQ_API_KEY.") from exc
    except RateLimitError as exc:
        raise RuntimeError("Groq rate limit reached. Try again in a minute.") from exc
    except APIStatusError as exc:
        raise RuntimeError(f"Groq API error ({exc.status_code}). If the model was retired, "
                           f"set GROQ_MODEL to a current Groq model.") from exc
    except APIConnectionError as exc:
        raise RuntimeError("Could not reach the Groq API. Check your internet connection.") from exc
    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    if not text:
        raise RuntimeError("Groq returned an empty response.")
    return text


def search_model_name() -> str:
    return _secret("GROQ_SEARCH_MODEL") or DEFAULT_SEARCH_MODEL
