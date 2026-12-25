"""Venice.ai adapter implementing GenerativeBackend protocol.

Venice.ai is OpenAI-compatible -- uses the same /chat/completions
request/response format with a different base URL. Venice's base URL
already includes /api/v1, so _completions_path and _models_path omit
the version prefix to avoid constructing a double-prefixed URL like
/api/v1/v1/chat/completions (same concern as the Groq adapter).

Venice hosts open-weight models (Llama, Qwen, DeepSeek, GLM) plus
guardrail-stripped "uncensored" variants, under a documented no-log/
no-train privacy architecture. See docs/providers.md for sovereignty
rationale.
"""

from __future__ import annotations

from dragonlight_router.adapters._openai_compat import OpenAICompatibleBackend

_VENICE_BASE_URL = "https://api.venice.ai/api/v1"


class VeniceBackend(OpenAICompatibleBackend):
    """Venice.ai backend adapter using the OpenAI-compatible chat completions API."""

    _provider_name = "Venice"
    _default_base_url = _VENICE_BASE_URL
    _completions_path = "/chat/completions"
    _models_path = "/models"
