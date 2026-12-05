"""Gnani Evon on Hermes's native Chat Completions transport."""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

MODEL = "evon-v3.5"
CONTEXT_WINDOW = 65_536
EFFORTS = ("none", "minimal", "low", "medium", "high")


def classify_error(error: Exception, *, body: Any, error_code: str, **context: Any) -> dict | None:
    """Distinguish a spent allowance or missing entitlement from transient throttling."""
    detail = body.get("detail", body.get("error", body)) if isinstance(body, dict) else {}
    code = (
        str(detail.get("error_code") or detail.get("code") or error_code).lower()
        if isinstance(detail, dict)
        else ""
    )
    reason = {
        "daily_token_quota_exceeded": "rate_limit",
        "web_search_limit_exceeded": "rate_limit",
        "tool_call_limit_exceeded": "format_error",
        "scope_not_allowed": "model_entitlement",
        "content_filter": "content_policy_blocked",
    }.get(code)
    return {"reason": reason, "retryable": False} if reason else None


class EvonProfile(ProviderProfile):
    def get_model_context_length(self, model: str) -> int | None:
        return CONTEXT_WINDOW if model == MODEL else None

    def prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Hermes retains reasoning for the local transcript. Evon needs only the chat and tool history.
        fields = {"role", "content", "name", "tool_calls", "tool_call_id"}
        return [{key: value for key, value in message.items() if key in fields} for message in messages]

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...]:
        return EFFORTS

    def default_reasoning_config(self, model: str | None = None) -> dict:
        return {"enabled": False, "effort": "none"}

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        config = reasoning_config or {}
        effort = str(config.get("effort") or ("medium" if config.get("enabled") else "none")).lower()
        level = "high" if effort in ("xhigh", "max", "ultra") else effort
        if config.get("enabled") is False or level not in EFFORTS:
            level = "none"
        return ({} if level == "none" else {"reasoning_budget": 2048}), {"reasoning_effort": level}


register_provider(
    EvonProfile(
        name="gnani-evon",
        aliases=("gnani",),
        display_name="Gnani AI",
        description="Evon v3.5 text generation and tool calling",
        signup_url="https://app.gnani.ai",
        base_url="https://api.vachana.ai/v1",
        env_vars=("GNANI_API_KEY",),
        fallback_models=(MODEL,),
        default_aux_model=MODEL,
        supports_model_listing=False,
        supports_health_check=False,
        supports_streaming=True,
        supports_vision_tool_messages=False,
        default_max_tokens=16384,
        forwards_max_tokens=True,
        setup_reasoning_efforts=lambda model: EFFORTS,
        classify_api_error=classify_error,
        model_capabilities={
            MODEL: {
                "context_window": CONTEXT_WINDOW,
                "supports_reasoning": True,
                "supports_tools": True,
                "supports_vision": False,
            }
        },
    )
)
