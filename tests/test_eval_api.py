import types

import pytest

pytest.importorskip("openai")
from baselines import eval_api
from rocketland.config import EASY

REPLY = '{"predict": {"alt_m": 300, "vz_mps": -20, "confidence": 0.5}, "throttle": 0.0, "gimbal_deg": 0}'


class FakeCompletions:
    def __init__(self, fail_first: int = 0):
        self.calls = 0
        self.fail_first = fail_first

    def create(self, **kw):
        self.calls += 1
        if self.calls <= self.fail_first:
            err = RuntimeError("rate limited")
            err.status_code = 429
            raise err
        msg = types.SimpleNamespace(content="falling.\n" + REPLY)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
            usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )


def make_client(tmp_path, monkeypatch, fail_first=0):
    monkeypatch.setattr(eval_api, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(eval_api.time, "sleep", lambda s: None)
    usage = eval_api.Usage()
    c = eval_api.ChatClient(
        "http://fake/v1", "k", "fake-model", 0.7, 100, usage, eval_api.RateLimiter(None)
    )
    fake = FakeCompletions(fail_first)
    c.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    return c, fake, usage


def test_cache_makes_reruns_free(tmp_path, monkeypatch):
    c, fake, usage = make_client(tmp_path, monkeypatch)
    msgs = [{"role": "user", "content": "hi"}]
    assert c.complete(msgs, salt="a") == c.complete(msgs, salt="a")
    assert fake.calls == 1 and usage.cached == 1 and usage.prompt_tokens == 200
    c.complete(msgs, salt="b")
    assert fake.calls == 2


def test_retries_rate_limits(tmp_path, monkeypatch):
    c, fake, usage = make_client(tmp_path, monkeypatch, fail_first=2)
    assert "throttle" in c.complete([{"role": "user", "content": "x"}])
    assert fake.calls == 3 and usage.errors == 2


def test_full_episode_through_api_path(tmp_path, monkeypatch):
    c, fake, _ = make_client(tmp_path, monkeypatch)
    res = eval_api.run_one(c, EASY, 100_000, tmp_path / "run", 0)
    assert res.outcome.value == "crash"  # the fake model never lights the engine
    assert fake.calls == res.turns
    assert (tmp_path / "run" / "episodes" / "easy_100000.jsonl").exists()


def test_strip_thinking():
    assert eval_api.strip_thinking("<think>long\nstuff</think>\nok {}") == "ok {}"


class GarbledError(Exception):
    def __init__(self):
        super().__init__("Parsing failed")
        self.status_code = 400
        self.body = {
            "error": {"message": "Parsing failed", "failed_generation": "half a thought {"}
        }


def test_provider_parse_errors_become_format_errors(tmp_path, monkeypatch):
    c, fake, _ = make_client(tmp_path, monkeypatch)

    def always_garbled(**kw):
        fake.calls += 1
        raise GarbledError()

    fake.create = always_garbled
    assert c.complete([{"role": "user", "content": "x"}]) == "half a thought {"
    assert fake.calls == 3
