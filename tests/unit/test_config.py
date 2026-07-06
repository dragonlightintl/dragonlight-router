"""Tests for config/loader.py and config/schema.py.

Spec traceability: TM-016 (Configuration loading and schema)
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from dragonlight_router.config.loader import (
    _load_from_yaml,
    _load_yaml_config,
    _resolve_config_path,
    load_config,
)
from dragonlight_router.config.schema import ProviderSchema, RateLimitSchema
from dragonlight_router.core.errors import RouterConfigError
from dragonlight_router.result import Err, Ok

pytestmark = pytest.mark.unit


class TestRouterConfigDefaults:
    def test_default_config_loads(self):
        """[TM-016 AC-1] Loading with no path returns sensible defaults."""
        config = load_config(config_path=None)
        assert isinstance(config, Ok), f"Expected Ok, got {config}"
        assert config.unwrap().default_top_n == 12
        assert config.unwrap().max_consecutive_same_provider == 2
        assert config.unwrap().catalog_ttl_hours == 24

    def test_default_state_dir(self):
        """[TM-016 AC-1] Default state directory is ./router_state."""
        config = load_config(config_path=None)
        assert config.unwrap().state_dir == Path("./router_state")


class TestConfigFromYAML:
    def test_loads_yaml_file(self, tmp_path: Path):
        """[TM-016 AC-2] Config loads from a YAML file with providers and rate limits."""
        config_data = {
            "state_dir": str(tmp_path / "state"),
            "catalog_ttl_hours": 12,
            "default_top_n": 8,
            "max_consecutive_same_provider": 3,
            "providers": [
                {
                    "name": "groq",
                    "base_url": "https://api.groq.com/openai/v1",
                    "model_prefix": "groq_",
                    "env_key": "GROQ_API_KEY",
                    "rate_limits": {"rpm": 30, "rpd": 14400},
                }
            ],
        }
        config_path = tmp_path / "router.yaml"
        config_path.write_text(yaml.dump(config_data))
        config = load_config(config_path=config_path)
        assert config.unwrap().catalog_ttl_hours == 12
        assert config.unwrap().default_top_n == 8
        assert len(config.unwrap().providers) == 1
        assert config.unwrap().providers[0].name == "groq"
        assert config.unwrap().providers[0].rate_limits.rpm == 30

    def test_missing_file_returns_defaults(self, tmp_path: Path):
        """[TM-016 AC-2] Missing config file falls back to defaults."""
        config = load_config(config_path=tmp_path / "missing.yaml")
        assert isinstance(config, Ok), f"Expected Ok, got {config}"
        assert config.unwrap().providers == []


class TestProviderSchema:
    def test_minimal_provider(self):
        """[TM-016 AC-3] Minimal provider schema has correct defaults."""
        p = ProviderSchema(
            name="groq",
            base_url="http://localhost",
            model_prefix="groq_",
            rate_limits=RateLimitSchema(rpm=30),
        )
        assert p.name == "groq"
        assert p.catalog_url is None
        assert p.env_key is None
        assert p.rate_limits.rpd is None

    def test_full_provider(self):
        """[TM-016 AC-3] Full provider schema preserves all fields."""
        p = ProviderSchema(
            name="nvidia",
            base_url="https://integrate.api.nvidia.com/v1",
            catalog_url="https://integrate.api.nvidia.com/v1/models",
            env_key="NVIDIA_API_KEY",
            model_prefix="nvidia_",
            rate_limits=RateLimitSchema(rpm=60, rpd=5000, tpm=100000),
        )
        assert p.catalog_url == "https://integrate.api.nvidia.com/v1/models"
        assert p.rate_limits.rpd == 5000


class TestRateLimitSchema:
    def test_defaults(self):
        """[TM-016 AC-3] Rate limit schema defaults rpd and tpm to None."""
        r = RateLimitSchema(rpm=30)
        assert r.rpm == 30
        assert r.rpd is None
        assert r.tpm is None

    def test_all_set(self):
        """[TM-016 AC-3] Rate limit schema preserves all values when set."""
        r = RateLimitSchema(rpm=60, rpd=14400, tpm=200000)
        assert r.rpd == 14400


class TestResolveConfigPathEnvVar:
    def test_env_var_path_returned_when_no_explicit_path(self, tmp_path: Path, monkeypatch):
        """[TM-010 AC-1] _resolve_config_path returns Path from env var when config_path is None."""
        env_config = tmp_path / "env_router.yaml"
        monkeypatch.setenv("DRAGONLIGHT_ROUTER_CONFIG", str(env_config))
        result = _resolve_config_path(None)
        assert result == env_config

    def test_explicit_path_takes_priority_over_env_var(self, tmp_path: Path, monkeypatch):
        """[TM-010 AC-1] _resolve_config_path returns explicit path even when env var is set."""
        explicit = tmp_path / "explicit.yaml"
        monkeypatch.setenv("DRAGONLIGHT_ROUTER_CONFIG", str(tmp_path / "env.yaml"))
        result = _resolve_config_path(explicit)
        assert result == explicit

    def test_returns_none_when_no_path_and_no_env_var(self, monkeypatch):
        """[TM-010 AC-1] _resolve_config_path returns None when both sources absent."""
        monkeypatch.delenv("DRAGONLIGHT_ROUTER_CONFIG", raising=False)
        result = _resolve_config_path(None)
        assert result is None

    def test_load_config_uses_env_var_path(self, tmp_path: Path, monkeypatch):
        """[TM-010 AC-1] load_config resolves config from env var when no path given."""
        config_path = tmp_path / "router.yaml"
        config_path.write_text(yaml.dump({"catalog_ttl_hours": 6}))
        monkeypatch.setenv("DRAGONLIGHT_ROUTER_CONFIG", str(config_path))
        result = load_config(config_path=None)
        assert isinstance(result, Ok)
        assert result.unwrap().catalog_ttl_hours == 6


class TestLoadYamlConfigErrorPath:
    def test_load_yaml_config_yaml_error_returns_err(self, tmp_path: Path):
        """[TM-010 AC-2] _load_yaml_config returns Err(RouterConfigError) on yaml.YAMLError."""
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("key: [unclosed")
        result = _load_yaml_config(bad_yaml)
        assert isinstance(result, Err)
        assert isinstance(result.error, RouterConfigError)

    def test_load_yaml_config_oserror_returns_err(self, tmp_path: Path):
        """[TM-010 AC-2] _load_yaml_config returns Err(RouterConfigError) on OSError."""
        path = tmp_path / "readable.yaml"
        path.write_text("catalog_ttl_hours: 3")
        load_yaml_path = "dragonlight_router.config.loader._load_from_yaml"
        with patch(load_yaml_path, side_effect=OSError("disk error")):
            result = _load_yaml_config(path)
        assert isinstance(result, Err)
        assert isinstance(result.error, RouterConfigError)


class TestLoadFromYamlErrorPath:
    def test_load_from_yaml_yaml_error_reraises(self, tmp_path: Path):
        """[TM-010 AC-3] _load_from_yaml re-raises yaml.YAMLError on parse failure."""
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("key: [unclosed")
        with pytest.raises(yaml.YAMLError):
            _load_from_yaml(bad_yaml)

    def test_load_from_yaml_oserror_reraises(self, tmp_path: Path):
        """[TM-010 AC-3] _load_from_yaml re-raises OSError on read failure."""
        path = tmp_path / "file.yaml"
        path.write_text("a: 1")
        with (
            patch("pathlib.Path.read_text", side_effect=OSError("no disk")),
            pytest.raises(OSError),
        ):
            _load_from_yaml(path)


# ---------------------------------------------------------------------------
# Coverage for _validate_provider_urls catalog_url branch (lines 87-94)
# ---------------------------------------------------------------------------


class TestValidateProviderCatalogUrl:
    def test_catalog_url_ssrf_rejected(self, tmp_path: Path):
        """[SEC-003] catalog_url pointing to metadata endpoint raises ValueError (lines 87-94)."""
        from dragonlight_router.config.loader import _validate_provider_urls
        from dragonlight_router.config.schema import RouterConfig

        config_data = {
            "providers": [
                {
                    "name": "evil",
                    "base_url": "https://api.example.com/v1",
                    "catalog_url": "http://169.254.169.254/latest/meta-data/",
                    "model_prefix": "evil/",
                    "rate_limits": {"rpm": 30},
                },
            ],
        }
        config = RouterConfig(**config_data)

        with pytest.raises(ValueError):
            _validate_provider_urls(config)

    def test_catalog_url_valid_passes(self, tmp_path: Path):
        """[SEC-003] Valid catalog_url does not raise (lines 84-94 happy path)."""
        from dragonlight_router.config.loader import _validate_provider_urls
        from dragonlight_router.config.schema import RouterConfig

        config_data = {
            "providers": [
                {
                    "name": "groq",
                    "base_url": "https://api.groq.com/openai/v1",
                    "catalog_url": "https://api.groq.com/openai/v1/models",
                    "model_prefix": "groq/",
                    "rate_limits": {"rpm": 30},
                },
            ],
        }
        config = RouterConfig(**config_data)

        # Should not raise
        _validate_provider_urls(config)


class TestStateDirEnvOverride:
    """DRAGONLIGHT_ROUTER_STATE_DIR pins state_dir over file values and defaults."""

    def test_env_overrides_default(self, tmp_path: Path, monkeypatch):
        """With no config file, env var replaces the relative default."""
        from dragonlight_router.config.loader import load_config
        from dragonlight_router.result import Ok

        state = tmp_path / "pinned_state"
        monkeypatch.setenv("DRAGONLIGHT_ROUTER_STATE_DIR", str(state))
        monkeypatch.delenv("DRAGONLIGHT_ROUTER_CONFIG", raising=False)

        result = load_config(None)
        assert isinstance(result, Ok)
        assert result.value.state_dir == state

    def test_env_overrides_file_value(self, tmp_path: Path, monkeypatch):
        """Env var wins over a state_dir set in the YAML file."""
        from dragonlight_router.config.loader import load_config
        from dragonlight_router.result import Ok

        config_file = tmp_path / "router.yaml"
        config_file.write_text(f"state_dir: {tmp_path / 'file_state'}\n")
        pinned = tmp_path / "env_state"
        monkeypatch.setenv("DRAGONLIGHT_ROUTER_STATE_DIR", str(pinned))

        result = load_config(config_file)
        assert isinstance(result, Ok)
        assert result.value.state_dir == pinned

    def test_no_env_keeps_default(self, monkeypatch):
        """Without the env var, the schema default is untouched."""
        from pathlib import Path as _P

        from dragonlight_router.config.loader import load_config
        from dragonlight_router.result import Ok

        monkeypatch.delenv("DRAGONLIGHT_ROUTER_STATE_DIR", raising=False)
        monkeypatch.delenv("DRAGONLIGHT_ROUTER_CONFIG", raising=False)

        result = load_config(None)
        assert isinstance(result, Ok)
        assert result.value.state_dir == _P("./router_state")
