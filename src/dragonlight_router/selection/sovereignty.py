"""Data sovereignty filtering for provider selection.

Maps providers to sovereignty eligibility based on their data training
policies. Sovereign-eligible providers have explicit no-training-on-API-data
policies and run open-source models. Air-gapped providers are local/self-hosted
only (zero network egress to third parties).
"""

from __future__ import annotations

import types

import structlog

from dragonlight_router.core.types import BackendConfig, DataSovereignty

logger = structlog.get_logger(__name__)

# Provider sovereignty classification.
# True = eligible for SOVEREIGN dispatch (no training on API data, open-source models).
# False = NOT sovereign-eligible (trains on data, retains prompts, or routes to unknown backends).
# New providers: add an entry here. No code changes required.
PROVIDER_SOVEREIGNTY: types.MappingProxyType[str, bool] = types.MappingProxyType(
    {
        # Sovereign-eligible: explicit no-training policies, open-source models
        "nvidia": False,  # trains on hosted endpoint data by default
        "groq": True,
        "together": True,
        "cerebras": True,
        "mistral": True,
        "venice": True,  # documented no-log/no-train policy, open-weight models
        "local": True,  # ollama — self-hosted, no egress
        # NOT sovereign-eligible
        "anthropic": False,
        "openai": False,
        "google": False,  # gemini
        "cohere": False,
        "openrouter": False,  # routes to unknown backends
    }
)

# Providers eligible for AIR_GAPPED dispatch (local/self-hosted only).
AIR_GAPPED_PROVIDERS: frozenset[str] = frozenset({"local"})


def is_sovereign_eligible(provider: str) -> bool:
    """Check whether a provider is eligible for SOVEREIGN dispatch.

    Unknown providers default to ineligible (deny-by-default).
    """
    assert isinstance(provider, str), "provider must be a string"
    return PROVIDER_SOVEREIGNTY.get(provider, False)


def is_air_gapped_eligible(provider: str) -> bool:
    """Check whether a provider is eligible for AIR_GAPPED dispatch."""
    assert isinstance(provider, str), "provider must be a string"
    return provider in AIR_GAPPED_PROVIDERS


def filter_by_sovereignty(
    candidates: list[BackendConfig],
    sovereignty_level: DataSovereignty,
) -> list[BackendConfig]:
    """Filter candidates by data sovereignty level.

    STANDARD: all candidates pass through (no filtering).
    SOVEREIGN: only providers with no-training policies and open-source models.
    AIR_GAPPED: only local/self-hosted providers.

    Preconditions:
        - candidates is a list of BackendConfig
        - sovereignty_level is a DataSovereignty enum value
    Postconditions:
        - returned list length <= input list length
        - STANDARD returns input unchanged
    """
    assert isinstance(candidates, list), "candidates must be a list"
    assert isinstance(sovereignty_level, DataSovereignty), (
        "sovereignty_level must be a DataSovereignty enum value"
    )

    if sovereignty_level == DataSovereignty.STANDARD:
        return candidates

    if sovereignty_level == DataSovereignty.AIR_GAPPED:
        eligibility_fn = is_air_gapped_eligible
    else:
        eligibility_fn = is_sovereign_eligible

    filtered = [c for c in candidates if eligibility_fn(c.provider)]

    logger.info(
        "sovereignty_filter_applied",
        sovereignty_level=sovereignty_level.value,
        original_count=len(candidates),
        filtered_count=len(filtered),
        excluded=[c.name for c in candidates if not eligibility_fn(c.provider)],
    )

    assert len(filtered) <= len(candidates), "sovereignty filter must not add candidates"
    return filtered
