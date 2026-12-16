import logging

import pytest
import requests

from npgraph.llm_client import BudgetExceeded, GroqClient, LLMError, TokenBucket, cache_key, parse_duration, redact

MSG = [{"role": "user", "content": "hi"}]


class Response:
    def __init__(self, status=200, headers=None, text="error body"):
        self.status_code, self.headers, self.text = status, headers or {}, text

    def json(self):
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"total_tokens": 5}}


class Session:
    def __init__(self, *responses):
        self.responses, self.count = list(responses), 0

    def post(self, *args, **kwargs):
        self.count += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    monkeypatch.delenv("LLM_LEDGER_PATH", raising=False)

    def build(*responses, **kw):
        waits = []
        c = GroqClient(tmp_path, session=Session(*responses), sleep=waits.append, **kw)
        return c, waits
    return build


def test_cache_key_depends_on_every_input():
    base = cache_key("m", MSG, {"temperature": 0})
    assert base == cache_key("m", MSG, {"temperature": 0})
    assert len({base, cache_key("n", MSG, {"temperature": 0}), cache_key("m", MSG, {"temperature": 1}),
                cache_key("m", [{"role": "user", "content": "ho"}], {"temperature": 0})}) == 4


def test_identical_call_is_served_from_disk(make):
    c, _ = make(Response())
    assert c.chat("m", MSG, max_tokens=10)["cached"] is False
    assert c.chat("m", MSG, max_tokens=10)["cached"] is True
    assert c.session.count == 1 and round(c.requests_used("m")) == 1


def test_retry_honours_retry_after(make):
    c, waits = make(Response(429, {"retry-after": "7"}), Response(503), Response())
    assert c.chat("m", MSG, max_tokens=10)["content"] == "ok"
    assert waits[0] == 7 and round(c.requests_used("m")) == 3


def test_long_retry_after_stops(make):
    c, _ = make(Response(429, {"retry-after": "3600"}))
    with pytest.raises(BudgetExceeded):
        c.chat("m", MSG, max_tokens=10)


def test_client_errors_are_not_retried(make):
    c, _ = make(Response(400))
    with pytest.raises(LLMError):
        c.chat("m", MSG, max_tokens=10)
    assert c.session.count == 1


def test_budget_is_enforced(make):
    c, _ = make(Response(), daily_budget=1)
    c.chat("m", MSG, max_tokens=10)
    with pytest.raises(BudgetExceeded):
        c.chat("m", MSG, max_tokens=11)
    assert c.session.count == 1


def test_budget_refills_gradually(make):
    clock = [1000.0]
    c, _ = make(Response(), Response(), daily_budget=1, refill_s=864, now=lambda: clock[0])
    c.chat("m", MSG, max_tokens=10)
    clock[0] += 800
    with pytest.raises(BudgetExceeded):
        c.chat("m", MSG, max_tokens=11)
    clock[0] += 100
    assert c.chat("m", MSG, max_tokens=11)["content"] == "ok"


def test_token_bucket_waits_for_refill():
    now, waits = [0.0], []

    def sleep(s):
        waits.append(s)
        now[0] += s
    b = TokenBucket(6000, clock=lambda: now[0], sleep=sleep)
    b.take(5000)
    b.take(3000)
    assert waits and 20 <= waits[0] <= 21


def test_key_never_reaches_the_log(make, caplog):
    caplog.set_level(logging.DEBUG)
    c, _ = make(Response())
    c.chat("m", MSG, max_tokens=10)
    assert "secret-value" not in caplog.text and "[REDACTED]" in caplog.text
    assert redact({"authorization": "x"}) == {"authorization": "[REDACTED]"}


def test_parse_duration():
    assert parse_duration("14m24s") == 864
    assert parse_duration("727ms") == pytest.approx(0.727)
    assert parse_duration("3") == 3 and parse_duration(None) is None


def test_budget_wait_option_sleeps_until_a_request_returns(make, monkeypatch):
    clock = [1000.0]
    c, _ = make(Response(), Response(), daily_budget=1, refill_s=864, wait_for_budget=True, now=lambda: clock[0])
    monkeypatch.setattr(c, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    c.chat("m", MSG, max_tokens=10)
    assert c.chat("m", MSG, max_tokens=11)["content"] == "ok"
    assert 864 <= clock[0] - 1000 <= 870


def test_waiting_time_is_recorded(make):
    c, _ = make(Response(429, {"retry-after": "7"}), Response())
    c.chat("m", MSG, max_tokens=10)
    assert c.waited_s == 7


def test_oversized_request_is_not_retried(make):
    c, _ = make(Response(429, text="Request too large for model"))
    with pytest.raises(LLMError):
        c.chat("m", MSG, max_tokens=10)
    assert c.session.count == 1


def test_output_tokens_have_their_own_limit(make):
    c, waits = make(Response(), Response(), output_tpm={"m": 1000})
    c.chat("m", MSG, max_tokens=750)
    c.chat("m", MSG, max_tokens=751)
    assert len(waits) == 1 and 25 <= waits[0] <= 35


def test_lost_connection_is_retried_but_not_counted(make):
    c, waits = make(requests.ConnectionError(), requests.ReadTimeout(), Response())
    assert c.chat("m", MSG, max_tokens=10)["content"] == "ok"
    assert round(c.requests_used("m")) == 2 and len(waits) == 2
