"""Tests for the Factory pull poller (src/remote_config.py)."""

from __future__ import annotations

import copy

import pytest

from src import remote_config
from src.remote_config import (
    RemoteConfigPuller,
    fetch_remote_config,
    translate_payload,
)
from src.gateway import apply_config, create_gateway_server
from src.models import GatewayConfig
from src.router import RequestContext, Router

PAYLOAD = {
    "default_provider": "anthropic",
    "providers": [
        {
            "name": "anthropic",
            "from_builtin": "anthropic",
            "models": ["claude-sonnet-5"],
            "default_model": "claude-sonnet-5",
        },
        {
            "name": "do_inference",
            "from_builtin": "do_inference",
            "models": ["alibaba-qwen3-32b"],
            "default_model": "alibaba-qwen3-32b",
        },
    ],
    "routing_rules": [
        {
            "pattern": "claude-sonnet-5",
            "provider": "anthropic",
            "rule_type": "model_pattern",
            "priority": 20,
        },
        {
            "pattern": "alibaba-qwen3-32b",
            "provider": "do_inference",
            "rule_type": "model_pattern",
            "priority": 20,
        },
    ],
}


class TestTranslatePayload:
    def test_providers_built_from_builtin_templates(self):
        config = translate_payload(copy.deepcopy(PAYLOAD))

        assert set(config.providers) == {"anthropic", "do_inference"}
        do = config.get_provider("do_inference")
        # api_base / auth env var come from the built-in template, not Factory.
        assert do.api_base == "https://inference.do-ai.run/v1"
        assert do.api_key_env_var == "DO_INFERENCE_API_KEY"
        assert do.default_model == "alibaba-qwen3-32b"
        assert "alibaba-qwen3-32b" in do.models

    def test_routing_rules_and_default_provider(self):
        config = translate_payload(copy.deepcopy(PAYLOAD))

        rules = config.extra["routing_rules"]
        assert len(rules) == 2
        assert rules[1]["pattern"] == "alibaba-qwen3-32b"
        assert rules[1]["provider"] == "do_inference"
        assert rules[1]["rule_type"] == "model_pattern"
        assert config.default_provider == "anthropic"

    def test_router_resolves_pulled_rules(self):
        config = translate_payload(copy.deepcopy(PAYLOAD))
        router = Router.from_config(config)

        match = router.resolve(RequestContext(model="alibaba-qwen3-32b"))
        assert match.provider_name == "do_inference"

    def test_unknown_builtin_skipped(self):
        payload = {
            "default_provider": "bogus",
            "providers": [
                {"name": "bogus", "from_builtin": "no-such-provider"},
                {"name": "anthropic", "from_builtin": "anthropic"},
            ],
            "routing_rules": [],
        }
        config = translate_payload(payload)

        assert set(config.providers) == {"anthropic"}
        # Requested default was skipped → falls back to first emitted provider.
        assert config.default_provider == "anthropic"

    def test_malformed_rules_and_entries_tolerated(self):
        payload = {
            "providers": [
                "not-a-dict",
                {"name": "anthropic", "from_builtin": "anthropic"},
            ],
            "routing_rules": [
                "not-a-dict",
                {"pattern": "x"},  # missing provider
                {"pattern": "y", "provider": "anthropic"},
            ],
        }
        config = translate_payload(payload)

        assert set(config.providers) == {"anthropic"}
        assert len(config.extra["routing_rules"]) == 1
        assert config.extra["routing_rules"][0]["pattern"] == "y"

    def test_empty_payload(self):
        config = translate_payload({})
        assert config.providers == {}
        assert config.extra["routing_rules"] == []


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class TestFetchFactoryConfig:
    def test_sends_bearer_token_to_config_endpoint(self, monkeypatch):
        calls = {}

        def fake_get(url, headers=None, timeout=None):
            calls["url"] = url
            calls["headers"] = headers
            return _FakeResponse({"providers": []})

        monkeypatch.setattr(remote_config.httpx, "get", fake_get)

        payload = fetch_remote_config("http://127.0.0.1:8080/", "secret-token")
        assert payload == {"providers": []}
        assert calls["url"] == "http://127.0.0.1:8080/api/gateway/config"
        assert calls["headers"]["Authorization"] == "Bearer secret-token"

    def test_full_url_with_path_used_as_is(self, monkeypatch):
        calls = {}

        def fake_get(url, headers=None, timeout=None):
            calls["url"] = url
            return _FakeResponse({"providers": []})

        monkeypatch.setattr(remote_config.httpx, "get", fake_get)

        fetch_remote_config("http://cfg.example.com/my/custom/config.json", "t")
        assert calls["url"] == "http://cfg.example.com/my/custom/config.json"

    def test_non_object_payload_rejected(self, monkeypatch):
        monkeypatch.setattr(
            remote_config.httpx, "get", lambda *a, **kw: _FakeResponse([1, 2])
        )
        with pytest.raises(ValueError):
            fetch_remote_config("http://127.0.0.1:8080", "t")


class TestRemoteConfigPuller:
    def test_check_now_applies_and_persists(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            remote_config,
            "fetch_remote_config",
            lambda url, token: copy.deepcopy(PAYLOAD),
        )
        applied = []
        config_path = tmp_path / "gateway.yaml"
        puller = RemoteConfigPuller(
            "http://factory",
            "t",
            config_path=config_path,
            on_apply=applied.append,
        )

        assert puller.check_now() is True
        assert len(applied) == 1
        assert set(applied[0].providers) == {"anthropic", "do_inference"}
        assert config_path.exists()

    def test_check_now_skips_unchanged_payload(self, monkeypatch):
        monkeypatch.setattr(
            remote_config,
            "fetch_remote_config",
            lambda url, token: copy.deepcopy(PAYLOAD),
        )
        applied = []
        puller = RemoteConfigPuller("http://factory", "t", on_apply=applied.append)

        assert puller.check_now() is True
        assert puller.check_now() is False
        assert len(applied) == 1

    def test_fetch_failure_keeps_last_good(self, monkeypatch):
        def failing(url, token):
            raise ConnectionError("factory down")

        monkeypatch.setattr(remote_config, "fetch_remote_config", failing)
        applied = []
        puller = RemoteConfigPuller("http://factory", "t", on_apply=applied.append)

        assert puller.check_now() is False
        assert applied == []

    def test_start_and_stop(self, monkeypatch):
        monkeypatch.setattr(
            remote_config,
            "fetch_remote_config",
            lambda url, token: copy.deepcopy(PAYLOAD),
        )
        puller = RemoteConfigPuller("http://factory", "t", interval=3600)
        puller.start()
        puller.start()  # idempotent
        assert puller._thread is not None and puller._thread.is_alive()
        puller.stop()
        assert puller._thread is None


class TestApplyConfig:
    def test_hot_swaps_handler_and_server_config(self):
        initial = translate_payload(
            {"providers": [{"name": "anthropic", "from_builtin": "anthropic"}]}
        )
        server = create_gateway_server(
            initial, host="127.0.0.1", port=0, require_auth=False
        )
        try:
            old_chain = server.interceptor_chain
            new_config = translate_payload(copy.deepcopy(PAYLOAD))

            apply_config(server, new_config, require_auth=False)

            assert server.gateway_config is new_config
            assert server.RequestHandlerClass.gateway_config is new_config
            assert server.interceptor_chain is not old_chain
            assert (
                server.RequestHandlerClass.interceptor_chain is server.interceptor_chain
            )
        finally:
            server.server_close()
