# SPDX-License-Identifier: Apache-2.0

"""Tests for configuration, credentials parsing, and secret redaction."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from amd_gpu_lease.config import (
    ConfigError,
    LeaseConfig,
    load_config,
    load_token,
    redact_proxy_url,
    redact_secret,
)


def test_load_token_from_env_overrides_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cred = tmp_path / "credentials.env"
    cred.write_text('AMD_DEVCLOUD_TOKEN="from_file"\n', encoding="utf-8")
    os.chmod(cred, 0o600)
    monkeypatch.setenv("AMD_DEVCLOUD_TOKEN", "from_env")

    token, warnings = load_token(cred)
    assert token == "from_env"
    assert warnings == []


def test_load_token_parses_export_and_warns_on_loose_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AMD_DEVCLOUD_TOKEN", raising=False)
    cred = tmp_path / "credentials.env"
    cred.write_text("export AMD_DEVCLOUD_TOKEN='secret_tok_123'\n", encoding="utf-8")
    os.chmod(cred, 0o644)

    token, warnings = load_token(cred)
    assert token == "secret_tok_123"
    assert len(warnings) == 1
    assert "0600" in warnings[0]


def test_load_token_missing_raises_without_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AMD_DEVCLOUD_TOKEN", raising=False)
    missing = tmp_path / "missing.env"
    with pytest.raises(ConfigError):
        load_token(missing)


def test_load_config_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "AMD_DEVCLOUD_API_URL",
        "AMD_GPU_LEASE_PROXY",
        "AMD_GPU_LEASE_SSH_PROXY",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg_path = tmp_path / "config.json"
    cred_path = tmp_path / "credentials.env"
    cfg_path.write_text(
        json.dumps(
            {
                "http_proxy": "http://127.0.0.1:8080",
                "ssh_proxy": "socks5://127.0.0.1:1080",
                "default_ttl_minutes": 45,
            }
        ),
        encoding="utf-8",
    )
    cred_path.write_text(
        'AMD_GPU_LEASE_PROXY="http://127.0.0.1:9999"\n', encoding="utf-8"
    )

    cfg = load_config(config_path=cfg_path, credentials_path=cred_path)
    assert cfg.http_proxy == "http://127.0.0.1:8080"
    assert cfg.ssh_proxy == "socks5://127.0.0.1:1080"
    assert cfg.default_ttl_minutes == 45

    monkeypatch.setenv("AMD_GPU_LEASE_PROXY", "http://127.0.0.1:8888")
    cfg_env = load_config(config_path=cfg_path, credentials_path=cred_path)
    assert cfg_env.http_proxy == "http://127.0.0.1:8888"


def test_redact_secret_and_proxy_url() -> None:
    assert (
        redact_secret("Bearer tok_abc failed on tok_abc", "tok_abc")
        == "Bearer ***REDACTED*** failed on ***REDACTED***"
    )
    assert (
        redact_proxy_url("http://user:s3cret@127.0.0.1:8080") == "http://127.0.0.1:8080"
    )
    assert redact_proxy_url("socks5://127.0.0.1:1080") == "socks5://127.0.0.1:1080"
    assert redact_proxy_url(None) is None


def test_lease_config_defaults_track_env_after_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "xdg_state"
    cfg_root = tmp_path / "xdg_config"
    monkeypatch.setenv("XDG_STATE_HOME", str(state_root))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_root))
    cfg = LeaseConfig()
    assert cfg.state_dir == state_root / "amd-gpu-lease"
    assert cfg.config_path == cfg_root / "amd-gpu-lease" / "config.json"


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {"http_proxy": 1234},
        {"alt_ssh_port": True},
        {"alt_ssh_port": 22},
        {"default_ttl_minutes": 0},
        {"default_ttl_minutes": 100, "max_ttl_minutes": 60},
        {"max_concurrent_instances": 0},
        {"request_timeout_s": -1},
    ],
    ids=[
        "non_str_proxy",
        "bool_alt_port",
        "port_22_alt",
        "zero_ttl",
        "max_lt_default_ttl",
        "zero_concurrency",
        "negative_timeout",
    ],
)
def test_load_config_validation_rejects_invalid_values(
    tmp_path: Path, bad_cfg: dict[str, object]
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(config_path=cfg_path, credentials_path=tmp_path / "cred.env")


def test_load_config_alt_ssh_port_zero_or_null_disables(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"alt_ssh_port": 0}), encoding="utf-8")
    cfg = load_config(config_path=cfg_path, credentials_path=tmp_path / "cred.env")
    assert cfg.alt_ssh_port is None


def test_load_config_ignores_ambient_socks5_https_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("AMD_GPU_LEASE_PROXY", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "socks5://127.0.0.1:1080")
    cfg = load_config(
        config_path=tmp_path / "missing.json",
        credentials_path=tmp_path / "missing.env",
    )
    assert cfg.http_proxy is None

    monkeypatch.setenv("AMD_GPU_LEASE_PROXY", "socks5://127.0.0.1:1080")
    cfg_explicit = load_config(
        config_path=tmp_path / "missing.json",
        credentials_path=tmp_path / "missing.env",
    )
    assert cfg_explicit.http_proxy == "socks5://127.0.0.1:1080"
