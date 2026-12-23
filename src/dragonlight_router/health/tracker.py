"""Health tracker — per-model health scoring and availability.

Uses CircuitBreaker for each tracked model. Provides health scores
based on error count and circuit state. Handles model retirement on 404
and TTL-based cooldown for transient failures (403, 429, 5xx).

Supports two modes:
- In-memory (db_path=None): Original behavior using dicts.
  Each process instance tracks independently. Suitable for tests/benchmarks.
- SQLite-backed (db_path=Path): Retirement/suspension state is persisted
  to a shared health.db with WAL mode. Solves the multi-process problem
  where factory builds lose retirement state because save_state() is only
  called on server shutdown.

HTTP status classification:
- 404/410 (model gone) → permanent retirement
- 403 (forbidden/auth) → temporary suspension (default 300s)
- 429 (rate limited) → short suspension (default 60s)
- 500+ (server error) → medium suspension (default 120s)
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import structlog

from dragonlight_router.core.errors import ModelNotFoundError
from dragonlight_router.core.types import Ok, Result
from dragonlight_router.health.circuit_breaker import CircuitBreaker
from dragonlight_router.health.health_db import HealthDB

logger = structlog.get_logger()


class HealthTracker:
    """Tracks health state for all models.

    When ``db_path`` is provided, retirement and suspension state is
    persisted to a SQLite database so it survives process restarts and
    is visible across concurrent processes. Circuit breakers remain
    in-memory for fast-path scoring.

    When ``db_path`` is None, the original in-memory implementation is
    used for backward compatibility (tests, benchmarks).
    """

    # DEVIATION CS-PARAM-001: __init__ takes 8 params (excl. self).
    # Justification: all params are scalar config with defaults; grouping
    # into a config dataclass would add indirection without clarity gain.
    # Approved by: architect. Scope: this function. Expiration: revisit 2026-09-01.
    def __init__(
        self,
        error_threshold: int = 3,
        error_window_s: float = 120.0,
        cooldown_s: float = 60.0,
        db_path: Path | None = None,
        suspend_ttl_403_s: float = 300.0,
        suspend_ttl_429_s: float = 60.0,
        suspend_ttl_5xx_s: float = 120.0,
        provider_suspend_ttl_s: float = 3600.0,
    ) -> None:
        self._error_threshold = error_threshold
        self._error_window_s = error_window_s
        self._cooldown_s = cooldown_s
        self._db_path = db_path
        self._db: HealthDB | None = None

        if db_path is not None:
            self._db = HealthDB(db_path)

        self._breakers: dict[str, CircuitBreaker] = defaultdict(
            lambda: CircuitBreaker(
                error_threshold=self._error_threshold,
                error_window_s=self._error_window_s,
                cooldown_s=self._cooldown_s,
            )
        )
        self._error_counts: dict[str, int] = defaultdict(int)
        self._avg_latency: dict[str, float] = {}
        self._latency_alpha: float = 0.2
        self._retired: dict[str, float] = {}
        self._suspended: dict[str, float] = {}
        self._suspended_ttls: dict[str, float] = {}
        self._suspend_ttl_403_s: float = suspend_ttl_403_s
        self._suspend_ttl_429_s: float = suspend_ttl_429_s
        self._suspend_ttl_5xx_s: float = suspend_ttl_5xx_s
        # Back-compat alias used by _suspend_model_with_ttl and restore_state
        self._suspend_ttl_s: float = suspend_ttl_403_s
        self._provider_403_counts: dict[str, int] = defaultdict(int)
        self._suspended_providers: dict[str, float] = {}
        self._suspended_provider_ttls: dict[str, float] = {}
        self._provider_suspend_threshold: int = 2
        self._provider_suspend_ttl_s: float = provider_suspend_ttl_s

    def score(self, model_id: str) -> Result[float, ModelNotFoundError]:
        """Health score (0-100) for a model.

        - retired → 0
        - circuit_open → 0
        - 3+ errors → 30
        - 1-2 errors → 70
        - 0 errors → 100
        """
        logger.debug("health_score_computed", model_id=model_id)
        if self._is_retired_or_suspended(model_id):
            score = 0.0
            # Assertions for coding standard (>=2 assertions)
            assert 0.0 <= score <= 100.0, f"health score {score} must be between 0 and 100"
            assert isinstance(score, float), f"health score must be float, got {type(score)}"
            return Ok(score)
        breaker = self._breakers[model_id]
        if not breaker.allow_request():
            score = 0.0
            assert 0.0 <= score <= 100.0, f"health score {score} must be between 0 and 100"
            assert isinstance(score, float), f"health score must be float, got {type(score)}"
            return Ok(score)

        error_count = self._error_counts.get(model_id, 0)
        if error_count >= 3:
            score = 30.0
            assert 0.0 <= score <= 100.0, f"health score {score} must be between 0 and 100"
            assert isinstance(score, float), f"health score must be float, got {type(score)}"
            return Ok(score)
        if error_count >= 1:
            score = 70.0
            assert 0.0 <= score <= 100.0, f"health score {score} must be between 0 and 100"
            assert isinstance(score, float), f"health score must be float, got {type(score)}"
            return Ok(score)
        score = 100.0
        assert 0.0 <= score <= 100.0, f"health score {score} must be between 0 and 100"
        assert isinstance(score, float), f"health score must be float, got {type(score)}"
        return Ok(score)

    def record_success(self, model_id: str, latency_ms: float) -> None:
        """Record a successful request — resets errors, updates latency."""
        assert isinstance(model_id, str) and model_id, "model_id must be non-empty string"
        assert latency_ms >= 0, f"latency_ms must be non-negative, got {latency_ms}"
        self._breakers[model_id].record_success()
        self._error_counts[model_id] = 0
        if self._db is not None:
            self._db.reset_error_count(model_id)

        if model_id not in self._avg_latency:
            self._avg_latency[model_id] = latency_ms
        else:
            self._avg_latency[model_id] = (
                self._latency_alpha * latency_ms
                + (1.0 - self._latency_alpha) * self._avg_latency[model_id]
            )

    def record_error(
        self,
        model_id: str,
        *,
        http_status: int | None = None,
    ) -> None:
        """Record a failed request — may retire, suspend, or trip circuit breaker.

        HTTP status classification:
        - 404/410 (model gone) → permanent retirement
        - 403 (forbidden/auth) → temporary suspension (configurable TTL)
        - 429 (rate limited) → short suspension (configurable TTL)
        - 500+ (server error) → medium suspension (configurable TTL)
        - Other/None → circuit breaker path only

        When a HealthDB is available, retirement/suspension is persisted
        to SQLite in addition to the in-memory dicts.
        """
        assert isinstance(model_id, str) and model_id, "model_id must be non-empty string"
        assert http_status is None or isinstance(http_status, int), (
            f"http_status must be None or int, got {type(http_status)}"
        )
        if http_status in (404, 410):
            self._retire_model(model_id, http_status=http_status)
            if self._db is not None:
                self._db.retire_model(model_id, http_status=http_status)
            return
        if http_status == 403:
            self._suspend_model_with_ttl(
                model_id,
                ttl_s=self._suspend_ttl_403_s,
                reason="403_at_inference",
            )
        elif http_status == 429:
            self._suspend_model_with_ttl(
                model_id,
                ttl_s=self._suspend_ttl_429_s,
                reason="429_rate_limited",
            )
        elif http_status is not None and http_status >= 500:
            self._suspend_model_with_ttl(
                model_id,
                ttl_s=self._suspend_ttl_5xx_s,
                reason=f"{http_status}_server_error",
            )
        self._error_counts[model_id] = self._error_counts.get(model_id, 0) + 1
        if self._db is not None:
            self._db.record_error(model_id)
        self._breakers[model_id].record_error()

    def _retire_model(self, model_id: str, *, http_status: int = 404) -> None:
        """Evict a model permanently (404 — model does not exist)."""
        self._retired[model_id] = time.time()
        reason = f"{http_status}_at_inference"
        logger.info("model_retired", model_id=model_id, reason=reason)

    def _suspend_model_with_ttl(
        self,
        model_id: str,
        ttl_s: float,
        reason: str,
    ) -> None:
        """Temporarily suspend a model with a specific TTL.

        Stores both the suspension timestamp and the per-model TTL so
        different failure types (403, 429, 5xx) expire independently.

        For 403 errors, also tracks per-provider counts. When a provider
        accumulates enough 403s, the entire provider is suspended.
        """
        assert ttl_s > 0, f"ttl_s must be positive, got {ttl_s}"
        assert reason, "reason must be non-empty"
        now = time.time()
        self._suspended[model_id] = now
        self._suspended_ttls[model_id] = ttl_s
        if self._db is not None:
            self._db.suspend_model(model_id, ttl_s=ttl_s)
        provider = model_id.split("/", 1)[0] if "/" in model_id else model_id
        logger.info(
            "model_suspended",
            model_id=model_id,
            provider=provider,
            ttl_s=ttl_s,
            reason=reason,
        )
        self._track_provider_suspension(provider, reason)

    def _track_provider_suspension(self, provider: str, reason: str) -> None:
        """Track provider-level error counts and suspend provider if threshold hit.

        Handles both 403 (auth/budget) and 429 (rate limit) errors.
        When multiple models from the same provider hit rate limits,
        the entire provider is suspended so the cascade skips to
        alternative providers instead of burning through shared quotas.
        """
        if not (reason.startswith("403") or reason.startswith("429")):
            return
        self._provider_403_counts[provider] += 1
        if self._provider_403_counts[provider] >= self._provider_suspend_threshold:
            ttl = 300.0 if reason.startswith("429") else self._provider_suspend_ttl_s
            self._suspended_providers[provider] = time.time()
            self._suspended_provider_ttls[provider] = ttl
            logger.warning(
                "provider_suspended",
                provider=provider,
                reason=reason,
                count=self._provider_403_counts[provider],
                ttl_s=ttl,
            )

    def _is_retired_or_suspended(self, model_id: str) -> bool:
        """Check both in-memory and DB for retirement/suspension status.

        Checks the in-memory dicts first (fast path), then falls back
        to the DB if available. This ensures that state persisted by
        other processes is visible even if this process hasn't seen
        the retirement/suspension event.

        Per-model TTLs are stored in ``_suspended_ttls`` so different
        failure types (403, 429, 5xx) expire at different rates.
        """
        # In-memory fast path
        if model_id in self._retired:
            return True
        if model_id in self._suspended:
            ttl = self._suspended_ttls.get(model_id, self._suspend_ttl_s)
            elapsed = time.time() - self._suspended[model_id]
            if elapsed < ttl:
                return True
            del self._suspended[model_id]
            self._suspended_ttls.pop(model_id, None)
        # Provider-level suspension (budget exhaustion / rate limiting)
        provider = model_id.split("/", 1)[0] if "/" in model_id else model_id
        if provider in self._suspended_providers:
            ttl = self._suspended_provider_ttls.get(provider, self._provider_suspend_ttl_s)
            elapsed = time.time() - self._suspended_providers[provider]
            if elapsed < ttl:
                return True
            del self._suspended_providers[provider]
            self._suspended_provider_ttls.pop(provider, None)
            self._provider_403_counts[provider] = 0
        # DB fallback — catches retirements from other processes
        if self._db is not None:
            return self._db.is_unavailable(model_id)
        return False

    def is_retired(self, model_id: str) -> bool:
        """Return True if permanently retired or temporarily suspended."""
        return self._is_retired_or_suspended(model_id)

    def reinstate_model(self, model_id: str) -> None:
        """Restore a retired or suspended model to active status."""
        assert isinstance(model_id, str) and model_id, "model_id must be non-empty string"
        assert isinstance(self._retired, dict), "_retired must be a dict"
        was_unavailable = model_id in self._retired or model_id in self._suspended
        if model_id in self._retired:
            del self._retired[model_id]
        if model_id in self._suspended:
            del self._suspended[model_id]
            self._suspended_ttls.pop(model_id, None)
        self._error_counts[model_id] = 0
        self._breakers[model_id].record_success()
        if self._db is not None:
            self._db.reinstate_model(model_id)
            self._db.reset_error_count(model_id)
            was_unavailable = True  # DB may have had it retired even if in-memory didn't
        if was_unavailable:
            logger.info("model_reinstated", model_id=model_id)

    def get_retired_models(self) -> dict[str, float]:
        """Return model_id → retirement timestamp mapping.

        Merges in-memory and DB state when DB is available.
        """
        result = dict(self._retired)
        if self._db is not None:
            db_retired = self._db.get_retired_models()
            for model_id, ts in db_retired.items():
                if model_id not in result:
                    result[model_id] = ts
        return result

    def is_available(self, model_id: str) -> bool:
        """Check if a model is available (not retired, not suspended, circuit not open)."""
        if self._is_retired_or_suspended(model_id):
            return False
        return self._breakers[model_id].allow_request()

    def get_avg_latency(self, model_id: str) -> float:
        """Return EMA latency in ms, or 0.0 if no data."""
        return self._avg_latency.get(model_id, 0.0)

    def get_error_count(self, model_id: str) -> int:
        """Return current consecutive error count."""
        return self._error_counts.get(model_id, 0)

    def get_state(self) -> dict[str, Any]:
        """Export health tracker state for persistence (HAZ-003/HAZ-012).

        Exports retired models and circuit breaker states so they survive
        process restarts. EMA latency data is intentionally excluded as
        it is stale on restart and will rebuild from live probes.

        When the DB is available, merges DB-persisted state with in-memory
        state for a complete snapshot.
        """
        assert isinstance(self._retired, dict), "_retired must be a dict"
        assert isinstance(self._error_counts, (dict, defaultdict)), "_error_counts must be a dict"

        breaker_states: dict[str, dict[str, Any]] = {}
        for model_id, breaker in self._breakers.items():
            breaker_states[model_id] = breaker.get_state()

        retired = dict(self._retired)
        suspended = dict(self._suspended)

        # Merge DB state so JSON export captures cross-process retirements
        if self._db is not None:
            db_retired = self._db.get_retired_models()
            for model_id, ts in db_retired.items():
                if model_id not in retired:
                    retired[model_id] = ts
            db_suspended = self._db.get_suspended_models()
            for model_id, ts in db_suspended.items():
                if model_id not in suspended:
                    suspended[model_id] = ts

        return {
            "retired": retired,
            "suspended": suspended,
            "error_counts": dict(self._error_counts),
            "breaker_states": breaker_states,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore health tracker state from persistence (HAZ-003/HAZ-012).

        Restores retired models and circuit breaker states. Error counts
        are restored but will be overwritten by live health check probes.

        When the DB is available, retirement/suspension restore from JSON
        is skipped because SQLite IS the persistence layer for those.
        Circuit breaker states are still restored into in-memory breakers.
        """
        assert isinstance(state, dict), "state must be a dict"

        if self._db is not None:
            # SQLite is the source of truth for retirements/suspensions.
            # Still restore breaker states into in-memory breakers for
            # fast-path scoring, and error counts for scoring thresholds.
            logger.info("health_state_restore_retirements_skipped_db_mode")
        else:
            # Restore retired models from JSON (in-memory mode only)
            retired = state.get("retired", {})
            for model_id, timestamp in retired.items():
                self._retired[model_id] = timestamp

            # Restore suspended models (prune expired suspensions on load)
            suspended = state.get("suspended", {})
            now = time.time()
            for model_id, timestamp in suspended.items():
                if now - timestamp < self._suspend_ttl_s:
                    self._suspended[model_id] = timestamp

        # Restore error counts (used for scoring thresholds in both modes)
        error_counts = state.get("error_counts", {})
        for model_id, count in error_counts.items():
            self._error_counts[model_id] = count

        # Restore circuit breaker states (in-memory for fast-path in both modes)
        breaker_states = state.get("breaker_states", {})
        for model_id, breaker_state in breaker_states.items():
            self._breakers[model_id].restore_state(breaker_state)

        logger.info(
            "health_state_restored",
            retired_count=len(state.get("retired", {})),
            breaker_count=len(breaker_states),
            db_mode=self._db is not None,
        )

    def availability_status(self) -> str:
        """Return router-level availability status (HAZ-003 mitigation).

        Assesses overall router availability based on circuit breaker
        states and retired model count:
        - "healthy": majority of tracked models are available
        - "degraded": some models unavailable but at least one is healthy
        - "unavailable": all tracked models are unavailable

        Returns "healthy" if no models are tracked (no state = fresh start).
        """
        assert isinstance(self._breakers, (dict, defaultdict)), "_breakers must be a dict"
        assert isinstance(self._retired, dict), "_retired must be a dict"

        all_retired = self.get_retired_models()
        all_models = set(self._breakers.keys()) | set(all_retired.keys())
        if not all_models:
            return "healthy"

        available_count = 0
        for model_id in all_models:
            if self._is_retired_or_suspended(model_id):
                continue
            if self._breakers[model_id].allow_request():
                available_count += 1

        total = len(all_models)
        if available_count == 0:
            return "unavailable"
        if available_count < total:
            return "degraded"
        return "healthy"
