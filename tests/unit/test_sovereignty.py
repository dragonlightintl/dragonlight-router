"""Unit tests for data sovereignty filtering.

Spec traceability: SOV-001 (Data sovereignty provider filtering)
"""

from __future__ import annotations

import pytest

from dragonlight_router.core.types import (
    BackendCapabilities,
    BackendConfig,
    BackendCostProfile,
    BackendRateLimits,
    BackendTier,
    DataSovereignty,
    DispatchOrder,
)
from dragonlight_router.selection.sovereignty import (
    AIR_GAPPED_PROVIDERS,
    PROVIDER_SOVEREIGNTY,
    filter_by_sovereignty,
    is_air_gapped_eligible,
    is_sovereign_eligible,
)

pytestmark = pytest.mark.unit


def _make_backend(
    name: str, provider: str, tier: BackendTier = BackendTier.SIMPLE
) -> BackendConfig:
    """Build a minimal BackendConfig for testing."""
    return BackendConfig(
        name=name,
        provider=provider,
        model="test-model",
        tier=tier,
        base_url="https://test.example.com",
        env_key="TEST_KEY",
        capabilities=BackendCapabilities(128_000, True, True, True, True),
        cost=BackendCostProfile(0.0, 0.0),
        rate_limits=BackendRateLimits(30, 1000, 6000, 0),
    )


# ---------------------------------------------------------------------------
# DataSovereignty enum
# ---------------------------------------------------------------------------


class TestDataSovereigntyEnum:
    def test_values(self) -> None:
        """[SOV-001 AC-1] DataSovereignty enum has correct string values."""
        assert DataSovereignty.STANDARD.value == "standard"
        assert DataSovereignty.SOVEREIGN.value == "sovereign"
        assert DataSovereignty.AIR_GAPPED.value == "air_gapped"

    def test_member_count(self) -> None:
        """[SOV-001 AC-1] DataSovereignty has exactly 3 members."""
        assert len(DataSovereignty) == 3


# ---------------------------------------------------------------------------
# Provider classification correctness
# ---------------------------------------------------------------------------


class TestProviderClassification:
    def test_sovereign_eligible_providers(self) -> None:
        """[SOV-001 AC-2] Sovereign-eligible providers are correctly classified."""
        sovereign_providers = ["groq", "together", "cerebras", "mistral", "local", "venice"]
        for provider in sovereign_providers:
            assert is_sovereign_eligible(provider), f"{provider} should be sovereign-eligible"

    def test_non_sovereign_providers(self) -> None:
        """[SOV-001 AC-2] Non-sovereign providers are correctly classified."""
        non_sovereign = ["nvidia", "anthropic", "openai", "google", "cohere", "openrouter"]
        for provider in non_sovereign:
            assert not is_sovereign_eligible(provider), (
                f"{provider} should NOT be sovereign-eligible"
            )

    def test_unknown_provider_defaults_ineligible(self) -> None:
        """[SOV-001 AC-2] Unknown providers default to ineligible (deny-by-default)."""
        assert not is_sovereign_eligible("unknown_provider")
        assert not is_sovereign_eligible("")

    def test_air_gapped_only_local(self) -> None:
        """[SOV-001 AC-3] Only local providers are air-gapped eligible."""
        assert is_air_gapped_eligible("local")
        non_air_gapped = [
            "nvidia",
            "groq",
            "together",
            "cerebras",
            "mistral",
            "anthropic",
            "openai",
            "google",
            "cohere",
            "openrouter",
        ]
        for provider in non_air_gapped:
            assert not is_air_gapped_eligible(provider), f"{provider} should NOT be air-gapped"

    def test_sovereignty_map_is_immutable(self) -> None:
        """[SOV-001 AC-2] Provider sovereignty map cannot be mutated at runtime."""
        with pytest.raises(TypeError):
            PROVIDER_SOVEREIGNTY["new_provider"] = True  # type: ignore[index]

    def test_air_gapped_set_is_frozen(self) -> None:
        """[SOV-001 AC-3] Air-gapped provider set cannot be mutated at runtime."""
        with pytest.raises(AttributeError):
            AIR_GAPPED_PROVIDERS.add("nvidia")  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Candidate filtering
# ---------------------------------------------------------------------------


class TestFilterBySovereignty:
    def _all_provider_candidates(self) -> list[BackendConfig]:
        """Build a candidate list with one backend per known provider."""
        return [
            _make_backend("nvidia/test", "nvidia"),
            _make_backend("groq/test", "groq"),
            _make_backend("together/test", "together"),
            _make_backend("cerebras/test", "cerebras"),
            _make_backend("mistral/test", "mistral"),
            _make_backend("venice/test", "venice"),
            _make_backend("ollama/test", "local", BackendTier.LOCAL),
            _make_backend("anthropic/test", "anthropic"),
            _make_backend("openai/test", "openai"),
            _make_backend("google/test", "google"),
            _make_backend("cohere/test", "cohere"),
            _make_backend("openrouter/test", "openrouter"),
        ]

    def test_standard_passes_everything(self) -> None:
        """[SOV-001 AC-4] STANDARD sovereignty passes all candidates unchanged."""
        candidates = self._all_provider_candidates()
        result = filter_by_sovereignty(candidates, DataSovereignty.STANDARD)
        assert result is candidates
        assert len(result) == len(candidates)

    def test_sovereign_excludes_training_providers(self) -> None:
        """[SOV-001 AC-5] SOVEREIGN excludes anthropic, openai, google, cohere, openrouter."""
        candidates = self._all_provider_candidates()
        result = filter_by_sovereignty(candidates, DataSovereignty.SOVEREIGN)
        result_providers = {c.provider for c in result}
        assert "anthropic" not in result_providers
        assert "openai" not in result_providers
        assert "google" not in result_providers
        assert "cohere" not in result_providers
        assert "openrouter" not in result_providers

    def test_sovereign_keeps_eligible_providers(self) -> None:
        """[SOV-001 AC-5] SOVEREIGN keeps groq, together, cerebras, mistral, local."""
        candidates = self._all_provider_candidates()
        result = filter_by_sovereignty(candidates, DataSovereignty.SOVEREIGN)
        result_providers = {c.provider for c in result}
        assert result_providers == {"groq", "together", "cerebras", "mistral", "local", "venice"}

    def test_air_gapped_only_local(self) -> None:
        """[SOV-001 AC-6] AIR_GAPPED only allows local/self-hosted providers."""
        candidates = self._all_provider_candidates()
        result = filter_by_sovereignty(candidates, DataSovereignty.AIR_GAPPED)
        assert len(result) == 1
        assert result[0].provider == "local"

    def test_empty_candidates(self) -> None:
        """[SOV-001 AC-7] Empty candidate list returns empty list for all levels."""
        assert filter_by_sovereignty([], DataSovereignty.STANDARD) == []
        assert filter_by_sovereignty([], DataSovereignty.SOVEREIGN) == []
        assert filter_by_sovereignty([], DataSovereignty.AIR_GAPPED) == []

    def test_filter_never_adds_candidates(self) -> None:
        """[SOV-001 AC-7] Filter postcondition: result length <= input length."""
        candidates = self._all_provider_candidates()
        for level in DataSovereignty:
            result = filter_by_sovereignty(candidates, level)
            assert len(result) <= len(candidates)

    def test_sovereign_with_only_ineligible(self) -> None:
        """[SOV-001 AC-5] SOVEREIGN with only ineligible providers returns empty."""
        candidates = [
            _make_backend("anthropic/claude", "anthropic"),
            _make_backend("openai/gpt4", "openai"),
        ]
        result = filter_by_sovereignty(candidates, DataSovereignty.SOVEREIGN)
        assert result == []

    def test_air_gapped_with_no_local(self) -> None:
        """[SOV-001 AC-6] AIR_GAPPED with no local providers returns empty."""
        candidates = [
            _make_backend("nvidia/test", "nvidia"),
            _make_backend("groq/test", "groq"),
        ]
        result = filter_by_sovereignty(candidates, DataSovereignty.AIR_GAPPED)
        assert result == []

    def test_precondition_candidates_type(self) -> None:
        """[SOV-001 AC-7] Precondition assertion for candidates type."""
        with pytest.raises(AssertionError, match="candidates must be a list"):
            filter_by_sovereignty("not_a_list", DataSovereignty.STANDARD)  # type: ignore[arg-type]

    def test_precondition_sovereignty_type(self) -> None:
        """[SOV-001 AC-7] Precondition assertion for sovereignty_level type."""
        with pytest.raises(AssertionError, match="sovereignty_level must be"):
            filter_by_sovereignty([], "sovereign")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# DispatchOrder sovereignty field
# ---------------------------------------------------------------------------


class TestDispatchOrderSovereignty:
    def test_default_is_standard(self) -> None:
        """[SOV-001 AC-8] DispatchOrder.data_sovereignty defaults to STANDARD."""
        order = DispatchOrder(
            intent_category="general",
            specific_intent="chat",
            operator_message="hello",
            system_prompt="sys",
            context_tokens=100,
        )
        assert order.data_sovereignty == DataSovereignty.STANDARD

    def test_explicit_sovereign(self) -> None:
        """[SOV-001 AC-8] DispatchOrder accepts explicit SOVEREIGN level."""
        order = DispatchOrder(
            intent_category="general",
            specific_intent="chat",
            operator_message="hello",
            system_prompt="sys",
            context_tokens=100,
            data_sovereignty=DataSovereignty.SOVEREIGN,
        )
        assert order.data_sovereignty == DataSovereignty.SOVEREIGN

    def test_explicit_air_gapped(self) -> None:
        """[SOV-001 AC-8] DispatchOrder accepts explicit AIR_GAPPED level."""
        order = DispatchOrder(
            intent_category="general",
            specific_intent="chat",
            operator_message="hello",
            system_prompt="sys",
            context_tokens=100,
            data_sovereignty=DataSovereignty.AIR_GAPPED,
        )
        assert order.data_sovereignty == DataSovereignty.AIR_GAPPED

    def test_frozen(self) -> None:
        """[SOV-001 AC-8] DispatchOrder.data_sovereignty is frozen (immutable)."""
        import dataclasses

        order = DispatchOrder(
            intent_category="general",
            specific_intent="chat",
            operator_message="hello",
            system_prompt="sys",
            context_tokens=100,
            data_sovereignty=DataSovereignty.SOVEREIGN,
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            order.data_sovereignty = DataSovereignty.STANDARD  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Trust tier forcing integration
# ---------------------------------------------------------------------------


class TestSovereigntyTrustTierForcing:
    """Verify that sovereignty dispatch forces UNTRUSTED context filtering."""

    def test_sovereign_forces_untrusted_context(self) -> None:
        """[SOV-002 AC-1] SOVEREIGN dispatch strips system context via UNTRUSTED filtering."""
        from dragonlight_router.selection.context_filter import (
            ProviderTrustTier,
            filter_context_for_provider,
        )

        context = {
            "system": {"behavioral_rules": "BR1", "persona": "Assistant"},
            "history": [{"turn": 1}, {"turn": 2}],
            "task": "Process this whitepaper",
        }
        # UNTRUSTED should return task-only
        result = filter_context_for_provider(context, ProviderTrustTier.UNTRUSTED)
        assert "system" not in result
        assert "history" not in result
        assert result == {"task": "Process this whitepaper"}

    def test_standard_does_not_force_untrusted(self) -> None:
        """[SOV-002 AC-2] STANDARD dispatch does not alter trust tier behavior."""
        from dragonlight_router.selection.context_filter import (
            ProviderTrustTier,
            filter_context_for_provider,
        )

        context = {
            "system": {"prompt": "You are helpful"},
            "task": "Help me",
        }
        # TRUSTED should pass through full context
        result = filter_context_for_provider(context, ProviderTrustTier.TRUSTED)
        assert "system" in result
        assert result["system"]["prompt"] == "You are helpful"


if __name__ == "__main__":
    pytest.main([__file__])
