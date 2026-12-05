"""Exercise the installed model-provider through Hermes v0.23.2's actual transport and tool loop."""

import json
import os
import shutil
import wave
from pathlib import Path

import httpx
import pytest

pytestmark = [
    pytest.mark.hermes,
    pytest.mark.skipif(
        os.getenv("GNANI_TEST_HERMES") != "1", reason="Requires a disposable Hermes profile"
    ),
]

MODEL = "evon-v3.5"
PROVIDER = "gnani-evon"


@pytest.fixture
def profile():
    from providers import get_provider_profile

    result = get_provider_profile(PROVIDER)
    assert result is not None, "Install the wheel's gnani-evon folder in the test profile"
    return result


def test_catalog_auth_and_picker(profile, monkeypatch):
    from agent.models_dev import get_model_capabilities
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from hermes_cli.inventory import build_model_options_payload, load_picker_context
    from hermes_cli.model_switch import parse_model_switch_args, switch_model
    from providers import get_provider_profile

    monkeypatch.setenv("GNANI_API_KEY", "fake-evon-test-key")
    creds = resolve_api_key_provider_credentials(PROVIDER)
    assert creds["api_key"] == "fake-evon-test-key" and creds["base_url"] == "https://api.vachana.ai/v1"
    assert get_provider_profile("gnani") is profile
    assert profile.fetch_models() is None and not profile.supports_health_check
    caps = get_model_capabilities(PROVIDER, MODEL)
    assert caps.context_window == 65536 and caps.supports_reasoning and caps.supports_tools
    assert caps.supports_vision is False
    command = parse_model_switch_args("evon-v3.5 --provider gnani-evon")
    switched = switch_model(
        command.target,
        current_provider="openai",
        current_model="old",
        explicit_provider=command.explicit_provider,
    )
    assert switched.success and switched.target_provider == PROVIDER and switched.new_model == MODEL
    payload = build_model_options_payload(load_picker_context(), include_unconfigured=True)
    row = next(row for row in payload["providers"] if row["slug"] == PROVIDER)
    assert MODEL in row["models"]


@pytest.mark.parametrize(
    ("config", "effort"),
    [
        (None, "none"),
        ({"enabled": False, "effort": "high"}, "none"),
        ({"enabled": True}, "medium"),
        ({"effort": "minimal"}, "minimal"),
        ({"effort": "xhigh"}, "high"),
        ({"effort": "unexpected"}, "none"),
    ],
)
def test_reasoning_wire(profile, config, effort):
    from agent.transports.chat_completions import ChatCompletionsTransport

    request = ChatCompletionsTransport().build_kwargs(
        MODEL,
        [{"role": "user", "content": "नमस्ते"}],
        reasoning_config=config,
        provider_profile=profile,
        temperature=0.2,
        session_id="private",
        max_tokens_param_fn=lambda n: {"max_tokens": n},
    )
    assert request["reasoning_effort"] == effort and request["max_tokens"] == 16384
    assert request.get("extra_body", {}) == ({} if effort == "none" else {"reasoning_budget": 2048})
    assert "private" not in json.dumps(request)


@pytest.mark.parametrize(
    ("status", "body", "reason", "retryable"),
    [
        (401, {"detail": {"error_code": "INVALID_API_KEY"}}, "auth", None),
        (403, {"detail": {"error_code": "SCOPE_NOT_ALLOWED"}}, "model_entitlement", False),
        (429, {"detail": {"error_code": "RATE_LIMITED"}}, "rate_limit", True),
        (429, {"error": {"code": "daily_token_quota_exceeded"}}, "rate_limit", False),
        (400, {"error": {"code": "content_filter"}}, "content_policy_blocked", False),
    ],
)
def test_response_errors(profile, status, body, reason, retryable):
    from agent.error_classifier import classify_api_error
    from agent.retry_utils import provider_retry_after_seconds
    from openai import APIStatusError

    resp = httpx.Response(
        status, json=body, headers={"Retry-After": "2"}, request=httpx.Request("POST", profile.base_url)
    )
    exc = APIStatusError("failure", response=resp, body=body)
    error = classify_api_error(exc, provider=PROVIDER, model=MODEL)
    if status == 429:
        assert provider_retry_after_seconds(exc) == 2
    assert error.reason.value == reason
    if retryable is not None:
        assert error.retryable is retryable


@pytest.fixture
def voice_home(tmp_path, monkeypatch):
    from hermes_cli.config import save_config

    previous = Path(os.environ["HERMES_HOME"])
    for name in ("gnani", PROVIDER):
        shutil.copytree(previous / "plugins" / name, tmp_path / "plugins" / name)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    save_config(
        {
            "plugins": {"enabled": ["gnani", PROVIDER]},
            "tools": {"tool_search": False},
            "agent": {"api_max_retries": 1, "auto_recovery_cycles": 0},
            "stt": {"provider": "gnani", "gnani": {"model": "prisma-v3.0"}},
            "tts": {
                "provider": "gnani",
                "model": "timbre-v3.0",
                "voice": "Shivani",
                "output_format": "wav",
            },
        },
        strip_defaults=False,
    )
    return tmp_path


def make_agent(profile, api_key, **kwargs):
    from run_agent import AIAgent

    return AIAgent(
        provider=PROVIDER,
        model=MODEL,
        api_key=api_key,
        base_url=profile.base_url,
        api_mode=profile.api_mode,
        enabled_toolsets=["todo"],
        max_iterations=5,
        skip_context_files=True,
        skip_memory=True,
        skip_background_review=True,
        ephemeral_system_prompt="Use the requested tool and reply briefly in the user's language.",
        quiet_mode=True,
        **kwargs,
    )


def _sse(deltas, finish):
    frames = []
    common = {"id": "chat-evon", "object": "chat.completion.chunk", "model": MODEL, "created": 1}
    for delta in deltas:
        frames.append({**common, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
    frames.append({**common, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    frames.append(
        {
            **common,
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
        }
    )
    return (
        "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames) + "data: [DONE]\n\n"
    ).encode()


@pytest.fixture
def mock_evon_wire(monkeypatch):
    from openai import OpenAI

    # The optional NeMo Relay starts a network service. Exercise the native direct route offline.
    def no_relay():
        raise ImportError("NeMo Relay disabled for offline test")

    monkeypatch.setattr("agent.relay_runtime._load_nemo_relay", no_relay)

    def attach(agent, profile, handler):
        def client_for_request(**kwargs):
            return OpenAI(
                base_url=profile.base_url,
                api_key="fake-evon-test-key",
                max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            )

        monkeypatch.setattr(agent, "_create_request_openai_client", client_for_request)

    return attach


def test_streamed_tool_rounds(voice_home, profile, mock_evon_wire):

    requests = []
    spoken = []
    reasoning = []

    def handle(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fake-evon-test-key"
        body = json.loads(request.content)
        requests.append(body)
        assert body["stream"] and body["stream_options"]["include_usage"]
        assert "todo_list" in [t["function"]["name"] for t in body["tools"]]
        assert all("reasoning" not in msg and "reasoning_content" not in msg for msg in body["messages"])
        if len(requests) == 1:
            calls = [
                {
                    "index": i,
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": "todo_list", "arguments": "{"},
                }
                for i in range(2)
            ]
            deltas = [
                {"role": "assistant", "reasoning": "private thought"},
                {"tool_calls": calls},
                {
                    "tool_calls": [
                        {"index": i, "function": {"arguments": ['"merge":false}', '"merge":true}'][i]}}
                        for i in range(2)
                    ]
                },
            ]
            finish = "tool_calls"
        elif len(requests) == 2:
            deltas = [
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_next",
                            "type": "function",
                            "function": {"name": "todo_list", "arguments": "{}"},
                        }
                    ]
                }
            ]
            finish = "stop"  # A forced call may report stop even with tool_calls.
        else:
            deltas = [{"content": "सूची खाली है।"}]
            finish = "stop"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(deltas, finish)
        )

    agent = make_agent(
        profile,
        "fake-evon-test-key",
        stream_delta_callback=spoken.append,
        reasoning_callback=reasoning.append,
    )

    mock_evon_wire(agent, profile, handle)
    try:
        result = agent.run_conversation("मेरी सूची पढ़ें।")
    finally:
        agent.close()
    assert result["final_response"] == "सूची खाली है।", result.get("error")
    assert len(requests) == 3
    results = [m for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["call_0", "call_1", "call_next"]
    assert all("error" not in json.loads(m["content"]) for m in results)
    assert "private thought" in "".join(filter(None, reasoning))
    assert "".join(filter(None, spoken)).strip() == result["final_response"]


@pytest.mark.live
@pytest.mark.skipif(os.getenv("GNANI_RUN_LIVE_EVON") != "1", reason="Requires explicit Evon live opt-in")
@pytest.mark.parametrize(
    ("language", "question"),
    [
        (
            "en-IN",
            "Please read my task list using the tool, then tell me briefly in English if it is empty.",
        ),
        ("hi-IN", "कृपया टूल से मेरी कार्य सूची पढ़ें और हिंदी में बताएं कि सूची खाली है या नहीं।"),
    ],
)
def test_live_voice_tool_conversation(voice_home, profile, language, question):
    from agent import tts_registry
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from hermes_cli.plugins import discover_plugins
    from tools.transcription_tools import transcribe_audio

    discover_plugins(force=True)
    tts = tts_registry.get_provider("gnani")
    source = tts.synthesize(question, str(voice_home / "prompt.wav"), format="wav")
    transcript = transcribe_audio(source, source="gateway")
    assert transcript["success"] and transcript["provider"] == "gnani"
    agent = make_agent(
        profile, resolve_api_key_provider_credentials(PROVIDER)["api_key"], max_tokens=512
    )
    try:
        result = agent.run_conversation(transcript["transcript"])
    finally:
        agent.close()
    assert any(m["role"] == "tool" for m in result["messages"])
    answer = result["final_response"]
    assert answer and not result.get("error")
    assert (any("\u0900" <= c <= "\u097f" for c in answer)) == (language == "hi-IN")
    with wave.open(tts.synthesize(answer, str(voice_home / "answer.wav"), format="wav")) as audio:
        assert audio.getnframes() > 0 and audio.getframerate() == 24000


def test_reasoning_only_at_output_limit(voice_home, profile, mock_evon_wire):
    attempts = []

    def reply(request):
        body = json.loads(request.content)
        attempts.append(body["reasoning_effort"])
        exhausted = len(attempts) == 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(
                [{"reasoning": "Thinking"}] if exhausted else [{"content": "Four."}],
                "length" if exhausted else "stop",
            ),
        )

    agent = make_agent(
        profile,
        "fake-evon-test-key",
        reasoning_config={"effort": "high"},
        max_tokens=32,
        stream_delta_callback=lambda _: None,
    )
    mock_evon_wire(agent, profile, reply)
    try:
        result = agent.run_conversation("What is two plus two?")
    finally:
        agent.close()
    assert attempts == ["high", "none"]
    assert result["final_response"] == "Four."


@pytest.mark.parametrize("format_type", ["json_object", "json_schema"])
def test_structured_response(profile, format_type):
    from openai import OpenAI
    from agent.transports.chat_completions import ChatCompletionsTransport

    response_format = {"type": format_type}
    if format_type == "json_schema":
        response_format["json_schema"] = {
            "name": "answer",
            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        }
    messages = [
        {"role": "system", "content": "Answer in JSON."},
        {"role": "developer", "content": "Use the ok key."},
        {"role": "user", "content": "Are you ready?"},
    ]
    wire = ChatCompletionsTransport()
    request = wire.build_kwargs(
        MODEL, messages, provider_profile=profile, request_overrides={"response_format": response_format}
    )

    def handle(req):
        payload = json.loads(req.content)
        assert payload["messages"] == messages and payload["response_format"] == response_format
        return httpx.Response(
            200,
            json={
                "id": "c",
                "created": 1,
                "model": MODEL,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"ok":true}',
                            "reasoning": "separate",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 8, "total_tokens": 12},
            },
        )

    with OpenAI(
        base_url=profile.base_url,
        api_key="fake",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        result = wire.normalize_response(client.chat.completions.create(**request))
    assert json.loads(result.content) == {"ok": True} and result.reasoning == "separate"
    assert result.usage.completion_tokens == 8 and result.finish_reason == "stop"


def test_profile_credentials_are_isolated(voice_home, monkeypatch, tmp_path_factory):
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from providers import get_provider_profile

    (voice_home / ".env").write_text("GNANI_API_KEY=first-profile-key\n")
    assert resolve_api_key_provider_credentials(PROVIDER)["api_key"] == "first-profile-key"
    other = tmp_path_factory.mktemp("other-profile")
    monkeypatch.setenv("HERMES_HOME", str(other))
    assert get_provider_profile(PROVIDER) is None
    shutil.copytree(voice_home / "plugins" / PROVIDER, other / "plugins" / PROVIDER)
    (other / ".env").write_text("GNANI_API_KEY=second-profile-key\n")
    assert get_provider_profile(PROVIDER) is not None
    assert resolve_api_key_provider_credentials(PROVIDER)["api_key"] == "second-profile-key"


def test_registration_is_declarative(monkeypatch):
    import runpy
    import providers

    registered = []
    monkeypatch.setattr(providers, "register_provider", registered.append)
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "gnani-evon" / "__init__.py"))
    (profile,) = registered
    assert profile.fallback_models == (MODEL,) and profile.aliases == ("gnani",)
    assert profile.default_reasoning_config() == {"enabled": False, "effort": "none"}
    assert (
        profile.get_model_context_length(MODEL) == 65536
        and profile.get_model_context_length("other") is None
    )
    assert profile.setup_reasoning_efforts(MODEL) == profile.supported_reasoning_efforts(MODEL)
    history = [{"role": "assistant", "content": "yes", "reasoning": "private"}]
    assert (
        profile.prepare_messages(history) == [{"role": "assistant", "content": "yes"}]
        and "reasoning" in history[0]
    )
    assert profile.build_api_kwargs_extras(reasoning_config={"effort": "high"}) == (
        {"reasoning_budget": 2048},
        {"reasoning_effort": "high"},
    )
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": False}) == (
        {},
        {"reasoning_effort": "none"},
    )
    assert (
        profile.classify_api_error(
            Exception(), body={"detail": {"error_code": "SCOPE_NOT_ALLOWED"}}, error_code=""
        )["reason"]
        == "model_entitlement"
    )
    assert profile.classify_api_error(Exception(), body=None, error_code="") is None


@pytest.mark.live
@pytest.mark.skipif(os.getenv("GNANI_RUN_LIVE_EVON") != "1", reason="Requires explicit Evon live opt-in")
@pytest.mark.parametrize("stream", [False, True])
def test_live_evon_structured_thinking(profile, stream):
    from agent.transports.chat_completions import ChatCompletionsTransport
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from openai import OpenAI

    wire = ChatCompletionsTransport()
    schema = {
        "name": "sum",
        "schema": {
            "type": "object",
            "properties": {"sum": {"type": "integer"}},
            "required": ["sum"],
            "additionalProperties": False,
        },
    }
    kw = wire.build_kwargs(
        MODEL,
        [{"role": "user", "content": "Return 7 plus 9 as JSON with the key sum."}],
        provider_profile=profile,
        reasoning_config={"enabled": True, "effort": "low"},
        request_overrides={
            "max_tokens": 512,
            "extra_body": {"reasoning_budget": 128},
            "response_format": (
                {"type": "json_schema", "json_schema": schema} if stream else {"type": "json_object"}
            ),
        },
    )
    with OpenAI(
        base_url=profile.base_url,
        api_key=resolve_api_key_provider_credentials(PROVIDER)["api_key"],
        max_retries=1,
        timeout=45,
    ) as client:
        if stream:
            content = []
            reasoning = []
            usage = None
            with client.chat.completions.create(
                **kw, stream=True, stream_options={"include_usage": True}
            ) as chunks:
                for chunk in chunks:
                    if chunk.choices:
                        delta = chunk.choices[0].delta
                        content.append(delta.content or "")
                        reasoning.append(getattr(delta, "reasoning", None) or "")
                    if chunk.usage:
                        usage = chunk.usage
            answer = "".join(content)
            thoughts = "".join(reasoning)
        else:
            result = wire.normalize_response(client.chat.completions.create(**kw))
            answer, thoughts, usage = result.content, result.reasoning, result.usage
    assert json.loads(answer) == {"sum": 16} and thoughts and usage.completion_tokens > 0


def test_cancelled_stream_closes_response(voice_home, profile, mock_evon_wire):
    from threading import Event
    from agent.chat_completion_helpers import interruptible_streaming_api_call

    closed = Event()
    agent = make_agent(profile, "fake-evon-test-key")

    class CancelledBody(httpx.SyncByteStream):
        def __iter__(self):
            agent.interrupt(hard_cancel=True)
            yield _sse([{"content": "partial"}], "stop")

        def close(self):
            closed.set()

    def handle(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=CancelledBody())

    mock_evon_wire(agent, profile, handle)
    try:
        with pytest.raises(InterruptedError):
            interruptible_streaming_api_call(
                agent, {"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}
            )
        assert closed.wait(3)
    finally:
        agent.close()


def test_model_setup_selects_evon_independently(voice_home, profile, monkeypatch):
    from hermes_cli import model_setup_flows as flows
    from hermes_cli.config import load_config
    from agent.model_metadata import get_model_context_length
    from hermes_cli.config import save_config

    monkeypatch.setenv("GNANI_API_KEY", "fake-setup-key")
    monkeypatch.setattr(
        "hermes_cli.main_provider_setup._prompt_api_key", lambda config, key, **kwargs: (key, False)
    )
    monkeypatch.setattr(flows, "_prompt_base_url_override", lambda url, *args, **kwargs: url)

    def pick(models, *args, **kwargs):
        assert MODEL in models and kwargs["confirm_provider"] == PROVIDER
        return MODEL

    monkeypatch.setattr(flows, "_pick_model_or_prompt", pick)
    flows._model_flow_api_key_provider(load_config(), PROVIDER)
    config = load_config()
    assert config["model"]["provider"] == PROVIDER and config["model"]["default"] == MODEL
    assert config["tts"]["provider"] == config["stt"]["provider"] == "gnani"
    assert get_model_context_length(MODEL, base_url=profile.base_url, provider=PROVIDER) == 65536
    config["model_overrides"] = {PROVIDER: {MODEL: {"context_window": 131072}}}
    save_config(config)
    assert get_model_context_length(MODEL, base_url=profile.base_url, provider=PROVIDER) == 131072
