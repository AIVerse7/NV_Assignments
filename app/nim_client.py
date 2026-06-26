"""NVIDIA NIM client — OpenAI-compatible chat/completions endpoint.

Configure via environment variables or Streamlit sidebar:

    NVIDIA_API_KEY   = "nvapi-"
    NVIDIA_MODEL     = "meta/llama-3.1-70b-instruct"   # optional
    NVIDIA_BASE_URL  = "https://integrate.api.nvidia.com/v1"  # optional

NIM is used only for the business-facing ExecutiveSummaryAgent so the demo
remains reliable even when API quota or network access is unavailable.
"""

from __future__ import annotations

import os
from typing import Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "meta/llama-3.1-70b-instruct"


class NvidiaNIMClient:
    """Minimal wrapper around the NVIDIA NIM OpenAI-compatible API."""

    def __init__(self) -> None:
        self.api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        self.base_url = os.getenv("NVIDIA_BASE_URL", DEFAULT_NVIDIA_BASE_URL).strip()
        self.model = os.getenv("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL).strip()
        self.enabled = bool(self.api_key and OpenAI is not None)
        self.last_error: Optional[str] = None

        print(f"NVIDIA NIM client key: {self.api_key}, model: {self.model}, base_url: {self.base_url}")

        self._client = None
        if self.enabled:
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 700) -> Optional[str]:
        """Return generated text, or None if NIM is unavailable or fails."""
        if not self.enabled or self._client is None:
            self.last_error = "NVIDIA_API_KEY not configured or openai package unavailable."
            return None
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                top_p=0.7,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:  # pragma: no cover
            self.last_error = str(exc)
            return None
