"""Remote config pull — centrally managed gateway routing.

Lets an external control plane own this gateway's model→provider routing: the
:class:`RemoteConfigPuller` periodically GETs a JSON config document from a URL
(bearer-token auth), translates it into a :class:`~src.models.GatewayConfig`
built from this gateway's built-in provider templates, optionally persists it
to the config file, and hands the new config to an ``on_apply`` callback so the
running server can hot-swap its interceptor chain (see
:func:`src.gateway.apply_config`).

Any producer can serve the document — a config service, a static file behind a
web server, or an orchestrator such as AI Project Factory (which renders it
from its admin model catalog at ``GET /api/gateway/config``).

Payload contract::

    {
      "default_provider": "anthropic",
      "providers": [
        {"name": "do_inference", "from_builtin": "do_inference",
         "models": ["alibaba-qwen3-32b"], "default_model": "alibaba-qwen3-32b"}
      ],
      "routing_rules": [
        {"pattern": "alibaba-qwen3-32b", "provider": "do_inference",
         "rule_type": "model_pattern", "priority": 20}
      ]
    }

The gateway fills api_base / auth / api-key env var from its own built-in
template keyed by ``from_builtin`` — the remote never ships credentials. The
upstream provider keys must still be present in this gateway's environment
(e.g. ``ANTHROPIC_API_KEY``, ``OPENROUTER_API_KEY``, ``DO_INFERENCE_API_KEY``).

Fetch or translation failures are logged and the last-good config is kept —
the poller never crashes the gateway.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import httpx

from src.config import save_config_file
from src.models import GatewayConfig, ModelConfig
from src.providers import get_builtin_provider
from src.router import RouteRule

logger = logging.getLogger(__name__)

#: Default seconds between remote config pulls.
DEFAULT_PULL_INTERVAL = 60.0

#: Floor for the pull interval so a misconfigured value can't hot-loop.
MIN_PULL_INTERVAL = 5.0

#: Path assumed when the config URL has no path component (Factory's endpoint).
DEFAULT_CONFIG_ENDPOINT_PATH = "/api/gateway/config"


def fetch_remote_config(
    url: str, token: str, *, timeout: float = 10.0
) -> dict[str, Any]:
    """Fetch the gateway config document from the remote.

    Args:
        url: URL of the config document. A bare base URL (no path, e.g.
            ``http://127.0.0.1:8080``) assumes ``/api/gateway/config``; any URL
            with a path is used as-is.
        token: Bearer token expected by the remote.
        timeout: HTTP timeout in seconds.

    Returns:
        The parsed JSON payload.

    Raises:
        httpx.HTTPError: On connection failures or non-2xx responses.
        ValueError: When the response body is not a JSON object.
    """
    endpoint = url
    if urlparse(url).path in ("", "/"):
        endpoint = url.rstrip("/") + DEFAULT_CONFIG_ENDPOINT_PATH
    response = httpx.get(
        endpoint,
        headers={"Authorization": f"Bearer {token}"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Remote config payload is not a JSON object")
    return payload


def translate_payload(payload: dict[str, Any]) -> GatewayConfig:
    """Translate a remote config payload into a :class:`GatewayConfig`.

    Each ``providers[]`` entry is instantiated from the gateway's built-in
    provider template named by ``from_builtin`` (api_base / auth / env var come
    from the template), renamed to ``name``, with ``default_model`` and
    ``models`` applied. Entries whose built-in is unknown and malformed routing
    rules are skipped with a warning rather than failing the whole payload.
    """
    config = GatewayConfig()

    for entry in payload.get("providers") or []:
        if not isinstance(entry, dict):
            logger.warning("Skipping malformed provider entry: %r", entry)
            continue
        builtin = entry.get("from_builtin") or entry.get("name") or ""
        template = get_builtin_provider(builtin, use_cache=False) if builtin else None
        if template is None:
            logger.warning("Skipping provider with unknown built-in %r", builtin)
            continue
        template.name = entry.get("name") or builtin
        if entry.get("default_model"):
            template.default_model = entry["default_model"]
        for model_id in entry.get("models") or []:
            if (
                isinstance(model_id, str)
                and model_id
                and model_id not in template.models
            ):
                template.models[model_id] = ModelConfig(name=model_id)
        config.add_provider(template)

    rules: list[dict[str, Any]] = []
    for raw in payload.get("routing_rules") or []:
        if not isinstance(raw, dict) or not raw.get("provider"):
            logger.warning("Skipping malformed routing rule: %r", raw)
            continue
        rules.append(RouteRule.from_dict(raw).to_dict())
    config.extra["routing_rules"] = rules

    default = payload.get("default_provider") or ""
    if default and config.get_provider(default) is not None:
        config.default_provider = default
    elif config.providers:
        config.default_provider = next(iter(config.providers))
    return config


class RemoteConfigPuller:
    """Background daemon thread that keeps the gateway in sync with the remote.

    Mirrors the :class:`~src.config.loader.ConfigWatcher` thread lifecycle
    (``start`` / ``stop`` / ``check_now``), but pulls over HTTP instead of
    watching a file. The first pull happens immediately on ``start()`` so a
    stock install (no providers/routes on disk) becomes routable as soon as
    the remote is reachable.

    Args:
        url: Config document URL (see :func:`fetch_remote_config`).
        token: Bearer token for the pull endpoint.
        interval: Seconds between pulls (clamped to ``MIN_PULL_INTERVAL``).
        config_path: When set, each applied config is persisted here so
            restarts and ``route resolve -c`` see the pulled state.
        on_apply: Called with the new :class:`GatewayConfig` after a payload
            change — wire to :func:`src.gateway.apply_config` for hot reload.
    """

    def __init__(
        self,
        url: str,
        token: str,
        *,
        interval: float = DEFAULT_PULL_INTERVAL,
        config_path: Optional[Path] = None,
        on_apply: Optional[Callable[[GatewayConfig], None]] = None,
    ) -> None:
        self.url = url
        self.token = token
        self.interval = max(MIN_PULL_INTERVAL, float(interval))
        self.config_path = config_path
        self.on_apply = on_apply
        self._last_payload: Optional[dict[str, Any]] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        """Start the pull loop in a daemon thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._pull_loop, name="remote-config-pull", daemon=True
        )
        self._thread.start()
        logger.info(
            "Remote config pull started: %s every %.0fs", self.url, self.interval
        )

    def stop(self) -> None:
        """Stop the pull loop and wait briefly for the thread to exit."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def check_now(self) -> bool:
        """Fetch and apply once.

        Returns:
            True when a changed payload was translated and applied; False on
            fetch/translate failure (last-good config kept) or when the
            payload is unchanged since the last apply.
        """
        try:
            payload = fetch_remote_config(self.url, self.token)
        except Exception as exc:
            logger.warning(
                "Remote config pull failed (keeping last-good config): %s", exc
            )
            return False
        if payload == self._last_payload:
            return False
        try:
            config = translate_payload(payload)
        except Exception as exc:
            logger.warning("Remote config payload rejected: %s", exc)
            return False
        self._last_payload = payload
        if self.config_path is not None:
            try:
                save_config_file(config, self.config_path)
            except Exception as exc:
                logger.warning(
                    "Failed to persist pulled config to %s: %s",
                    self.config_path,
                    exc,
                )
        if self.on_apply is not None:
            self.on_apply(config)
        logger.info(
            "Applied remote config: %d providers, %d routing rules, default=%s",
            len(config.providers),
            len(config.extra.get("routing_rules", [])),
            config.default_provider,
        )
        return True

    def _pull_loop(self) -> None:
        while not self._stop_event.is_set():
            self.check_now()
            self._stop_event.wait(self.interval)
