"""Model, secret, and rate-limit-resilient invocation helpers for CareBridge."""

from __future__ import annotations

import os
from pathlib import Path
import random
import re
import time
from typing import Callable, TypeVar

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel

GROQ_MODEL = "openai/gpt-oss-120b"

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

_RETRY_AFTER_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _load_local_env() -> None:
    """Load .env from project root or parent folder if present (local dev)."""
    project_dir = Path(__file__).resolve().parent.parent
    for candidate in (project_dir / ".env", project_dir.parent / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


def get_groq_api_key() -> str:
    """Read GROQ_API_KEY from Streamlit secrets first, then environment/.env."""
    try:
        import streamlit as st

        secret_val = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    _load_local_env()
    return os.getenv("GROQ_API_KEY", "").strip()


def get_groq_model(
    temperature: float = 0.0,
    max_tokens: int = 500,
    reasoning_effort: str = "low",
    reasoning_pad: int = 350,
) -> ChatGroq:
    """Return a configured ChatGroq client for openai/gpt-oss-120b."""
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml (local) "
            "or Streamlit Cloud App Settings -> Secrets."
        )

    # openai/gpt-oss-120b counts reasoning tokens toward max_tokens; pad cleanly
    # without over-reserving against Groq's tokens-per-minute (TPM) bucket.
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens + reasoning_pad,
        reasoning_effort=reasoning_effort,
        max_retries=2,
    )


def structured_model(model: ChatGroq, schema: type[T]):
    """Bind a Pydantic schema using Groq's strict json_schema constrained decoding."""
    return model.with_structured_output(schema, method="json_schema", strict=True)


def invoke_with_backoff(fn: Callable[..., R], *args, max_attempts: int = 6, **kwargs) -> R:
    """Execute a model/agent call, honoring Groq TPM retry-after hints on 429."""
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = "429" in msg or "rate_limit_exceeded" in msg.lower()
            if not is_rate_limit or attempt == max_attempts - 1:
                raise
            match = _RETRY_AFTER_RE.search(msg)
            base_wait = float(match.group(1)) if match else (2.5 * (attempt + 1))
            time.sleep(min(base_wait + random.uniform(0.4, 1.2), 25.0))
    raise RuntimeError("Unreachable retry state")
