"""사용자 키(X-User-LLM-Key) 흐름 테스트. 실제 AI는 부르지 않고 가짜 LLM을 끼워 넣는다.

키는 가짜 값이다. 응답, 저장소, 로그 어디에도 그 값이 나오지 않는지 확인한다.
"""
import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.llm import KEY_HEADER, ProviderRejected, provider_call

client = TestClient(main.app)
KEY = "sk-test-not-a-real-key-WXYZ"


class StubLLM:
    """키를 받아 두기만 하는 가짜 LLM. fail 에 거부 이유를 주면 그 이유로 거부한다."""

    can_reason = False
    model = "stub"

    def __init__(self, fail=None):
        self.fail = fail

    def chat_stream(self, messages):
        if self.fail:
            raise ProviderRejected(self.fail)
        yield "반가워!"

    def complete_text(self, messages):
        if self.fail:
            raise ProviderRejected(self.fail)
        return "안녕, 먼저 말 걸게"


@pytest.fixture
def real_provider(monkeypatch):
    """제공사를 openai 로 두고, make_llm 이 받은 키를 기록하는 가짜 LLM을 돌려주게 한다."""
    created = []
    state = {"fail": None}

    def fake_make_llm(settings, api_key):
        created.append(api_key)
        return StubLLM(state["fail"])

    monkeypatch.setattr(main.settings, "provider", "openai")
    monkeypatch.setattr(main, "make_llm", fake_make_llm)
    return created, state


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def message_count():
    return len(client.get("/api/messages").json())


def test_chat_without_key_asks_for_key_and_calls_no_llm(real_provider):
    created, _ = real_provider
    before = message_count()

    r = client.post("/api/chat", json={"message": "안녕"})

    assert r.status_code == 200
    assert events(r) == [{"type": "error", "code": "key_missing", "message": main.KEY_MISSING}]
    assert created == []                 # 운영자 키로 대신하지 않는다
    assert message_count() == before     # 메시지도 저장하지 않는다


def test_malformed_key_header_counts_as_missing(real_provider):
    created, _ = real_provider

    r = client.post("/api/chat", json={"message": "안녕"}, headers={KEY_HEADER: "has space"})

    assert events(r)[0]["code"] == "key_missing"
    assert created == []


def test_chat_uses_header_key_and_never_leaks_it(real_provider, capsys):
    created, _ = real_provider

    r = client.post("/api/chat", json={"message": "안녕"}, headers={KEY_HEADER: KEY})

    got = events(r)
    assert created == [KEY]
    assert "".join(e["text"] for e in got if e["type"] == "delta") == "반가워!"
    assert got[-1]["type"] == "done"
    assert KEY not in r.text                                   # 이번 턴 패널 이벤트 포함 응답 전체
    assert KEY not in client.get("/api/messages").text        # 저장된 대화와 meta
    assert KEY not in client.get("/api/memories").text
    assert KEY not in capsys.readouterr().out                  # 로그


@pytest.mark.parametrize("reason", ["key_invalid", "quota"])
def test_rejected_key_is_explained_without_echoing_key(real_provider, capsys, reason):
    _, state = real_provider
    state["fail"] = reason

    r = client.post("/api/chat", json={"message": "안녕"}, headers={KEY_HEADER: KEY})

    last = events(r)[-1]
    assert last == {"type": "error", "code": reason, "message": ProviderRejected.MESSAGES[reason]}
    assert KEY not in r.text
    out = capsys.readouterr().out
    assert KEY not in out
    assert f'"reason": "{reason}"' in out


def test_greeting_follows_the_same_key_rules(real_provider):
    created, state = real_provider

    r = client.post("/api/greeting")
    assert r.json() == {"greeting": None, "error": {"type": "error", "code": "key_missing", "message": main.KEY_MISSING}}
    assert created == []

    client.delete("/api/data")   # 대화 기록이 없어야 먼저 말 걸기가 LLM을 부른다
    state["fail"] = "key_invalid"
    r = client.post("/api/greeting", headers={KEY_HEADER: KEY})
    assert r.json()["error"]["code"] == "key_invalid"
    assert KEY not in r.text


def test_config_tells_screen_a_user_key_is_needed(real_provider):
    data = client.get("/api/config").json()
    assert data["needs_user_key"] is True
    assert data["llm_provider"] == "openai"


class SDKError(Exception):
    """SDK 오류처럼 status_code 를 가진 예외. 문구에 키 일부가 들어 있는 경우를 흉내 낸다."""

    def __init__(self, status_code, text):
        super().__init__(text)
        self.status_code = status_code


@pytest.mark.parametrize("status, text, reason", [
    (401, f"Incorrect API key provided: {KEY}", "key_invalid"),
    (403, "permission denied", "key_invalid"),
    (429, "You exceeded your current quota", "quota"),
    (400, "API key not valid. Please pass a valid API key.", "key_invalid"),
])
def test_provider_call_turns_rejections_into_reasons_and_drops_sdk_text(status, text, reason):
    with pytest.raises(ProviderRejected) as caught:
        with provider_call():
            raise SDKError(status, text)

    assert caught.value.reason == reason
    assert KEY not in str(caught.value)
    assert caught.value.__suppress_context__   # 원래 오류(키 일부가 든 문구)는 이어 붙지 않는다


def test_provider_call_keeps_other_errors_as_they_are():
    with pytest.raises(SDKError):
        with provider_call():
            raise SDKError(500, "server error")
