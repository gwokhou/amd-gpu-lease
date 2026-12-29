# SPDX-License-Identifier: Apache-2.0

"""Multi-provider configuration and credentials loading with secret redaction."""

from __future__ import annotations

import json
import os
import tempfile
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from amd_gpu_lease.connectivity import redact_proxy_url
from amd_gpu_lease.http_client import redact_secret
from amd_gpu_lease.models import DEFAULT_PROVIDER
from amd_gpu_lease.providers import PROVIDER_CAPABILITIES, get_provider_capability

APP_NAME = "amd-gpu-lease"

_PROVIDER_API_URL_ENVS: dict[str, tuple[str, ...]] = {
    "devcloud": ("AMD_DEVCLOUD_API_URL",),
    "digitalocean": ("DIGITALOCEAN_API_URL",),
    "hotaisle": ("HOTAISLE_API_URL",),
    "runpod": ("RUNPOD_API_URL",),
    "vultr": ("VULTR_API_URL",),
}


class ConfigError(RuntimeError):
    """Raised when configuration or credentials are missing or invalid."""


def default_config_dir() -> Path:
    """Return XDG config directory for amd-gpu-lease."""
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".config"
    return root / APP_NAME


def default_state_dir() -> Path:
    """Return XDG state directory for amd-gpu-lease."""
    base = os.environ.get("XDG_STATE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "state"
    return root / APP_NAME


def _default_ssh_key_path() -> Path:
    return Path.home() / ".ssh" / "id_ed25519"


def _default_config_path() -> Path:
    return default_config_dir() / "config.json"


def _default_credentials_path() -> Path:
    return default_config_dir() / "credentials.env"


@dataclass(frozen=True, slots=True)
class LeaseConfig:
    """Resolved runtime configuration without embedding secret tokens."""

    provider: str = DEFAULT_PROVIDER
    api_base_url: str = PROVIDER_CAPABILITIES[DEFAULT_PROVIDER].api_base_url
    http_proxy: str | None = None
    ssh_proxy: str | None = None
    default_region: str = PROVIDER_CAPABILITIES[DEFAULT_PROVIDER].default_region
    default_size: str = PROVIDER_CAPABILITIES[DEFAULT_PROVIDER].default_size
    default_image: str = PROVIDER_CAPABILITIES[DEFAULT_PROVIDER].default_image
    default_ssh_key_path: Path = field(default_factory=_default_ssh_key_path)
    default_ttl_minutes: int = 30
    max_ttl_minutes: int = 240
    max_concurrent_instances: int = 1
    alt_ssh_port: int | None = 2222
    request_timeout_s: float = 20.0
    state_dir: Path = field(default_factory=default_state_dir)
    config_path: Path = field(default_factory=_default_config_path)
    credentials_path: Path = field(default_factory=_default_credentials_path)
    provider_team: str | None = None
    ssh_user: str | None = None


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from an env file."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def _read_json_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Invalid config JSON at {path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"Config JSON at {path} must be an object")
    return loaded


def _first_non_empty(*candidates: str | None) -> str | None:
    for value in candidates:
        if value is not None and value.strip():
            return value.strip()
    return None


def _env_ci(name: str) -> str | None:
    return os.environ.get(name.upper()) or os.environ.get(name.lower())


def _ambient_http_proxy(name: str) -> str | None:
    """Read an ambient proxy env var only when its scheme is http:// or https://.

    Linux desktops often export HTTPS_PROXY=socks5://...; stdlib urllib cannot
    speak SOCKS5, so ambient SOCKS URLs are ignored rather than crashing CLI
    startup (explicit AMD_GPU_LEASE_PROXY or config.json still validates strictly).
    """
    raw = _env_ci(name)
    if not raw or not raw.strip():
        return None
    scheme = urllib.parse.urlparse(raw.strip()).scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    return raw.strip()


def _opt_str(cfg: Mapping[str, Any], key: str) -> str | None:
    if key not in cfg or cfg[key] is None:
        return None
    val = cfg[key]
    if not isinstance(val, str):
        raise ConfigError(f"Config field {key!r} must be a string")
    return val


def _req_int(cfg: Mapping[str, Any], key: str, default: int, *, min_value: int) -> int:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise ConfigError(f"Config field {key!r} must be an integer >= {min_value}")
    return val


def _req_pos_float(cfg: Mapping[str, Any], key: str, default: float) -> float:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) <= 0:
        raise ConfigError(f"Config field {key!r} must be a number > 0")
    return float(val)


def _parse_alt_ssh_port(cfg: Mapping[str, Any], *, default: int | None) -> int | None:
    if "alt_ssh_port" not in cfg:
        return default
    raw = cfg["alt_ssh_port"]
    if raw is None or (not isinstance(raw, bool) and raw == 0):
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError("Config field 'alt_ssh_port' must be an integer or null")
    if raw != 443 and not (1024 <= raw <= 65535):
        raise ConfigError(
            "Config field 'alt_ssh_port' must be 0, null, 443, or 1024..65535"
        )
    return raw


def _provider_section(file_cfg: Mapping[str, Any], provider: str) -> Mapping[str, Any]:
    raw_providers = file_cfg.get("providers")
    if raw_providers is None:
        return {}
    if not isinstance(raw_providers, Mapping):
        raise ConfigError("Config field 'providers' must be an object")
    section = raw_providers.get(provider)
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise ConfigError(f"Config field 'providers.{provider}' must be an object")
    return section


def load_config(
    config_path: Path | None = None,
    credentials_path: Path | None = None,
    state_dir: Path | None = None,
    *,
    provider: str | None = None,
) -> LeaseConfig:
    """Load LeaseConfig using env > provider config > config.json > defaults."""
    cfg_dir = default_config_dir()
    resolved_cfg_path = (config_path or (cfg_dir / "config.json")).expanduser()
    resolved_cred_path = (
        credentials_path or (cfg_dir / "credentials.env")
    ).expanduser()
    resolved_state_dir = (state_dir or default_state_dir()).expanduser()

    file_cfg = _read_json_config(resolved_cfg_path)
    env_file = parse_env_file(resolved_cred_path)

    resolved_provider = (
        _first_non_empty(
            provider,
            os.environ.get("AMD_GPU_LEASE_PROVIDER"),
            _opt_str(file_cfg, "default_provider"),
            _opt_str(file_cfg, "provider"),
            DEFAULT_PROVIDER,
        )
        or DEFAULT_PROVIDER
    ).lower()
    cap = get_provider_capability(resolved_provider)
    p_cfg = _provider_section(file_cfg, resolved_provider)
    is_default_provider = resolved_provider == DEFAULT_PROVIDER

    url_env_candidates = [
        os.environ.get(name)
        for name in _PROVIDER_API_URL_ENVS.get(resolved_provider, ())
    ]
    url_file_env_candidates = [
        env_file.get(name) for name in _PROVIDER_API_URL_ENVS.get(resolved_provider, ())
    ]
    api_base_url = (
        _first_non_empty(
            *url_env_candidates,
            _opt_str(p_cfg, "api_base_url"),
            _opt_str(file_cfg, "api_base_url") if is_default_provider else None,
            *url_file_env_candidates,
            cap.api_base_url,
        )
        or cap.api_base_url
    ).rstrip("/")

    http_proxy = _first_non_empty(
        os.environ.get("AMD_GPU_LEASE_PROXY"),
        _ambient_http_proxy("HTTPS_PROXY"),
        _opt_str(p_cfg, "http_proxy"),
        _opt_str(file_cfg, "http_proxy"),
        env_file.get("AMD_GPU_LEASE_PROXY"),
    )
    ssh_proxy = _first_non_empty(
        os.environ.get("AMD_GPU_LEASE_SSH_PROXY"),
        _env_ci("ALL_PROXY"),
        _opt_str(p_cfg, "ssh_proxy"),
        _opt_str(file_cfg, "ssh_proxy"),
        env_file.get("AMD_GPU_LEASE_SSH_PROXY"),
    )

    ssh_key_raw = (
        _opt_str(p_cfg, "default_ssh_key_path")
        or _opt_str(file_cfg, "default_ssh_key_path")
        or str(_default_ssh_key_path())
    )
    state_raw = _opt_str(file_cfg, "state_dir")
    if state_dir is None and state_raw:
        resolved_state_dir = Path(state_raw).expanduser()

    default_ttl = _req_int(file_cfg, "default_ttl_minutes", 30, min_value=1)
    max_ttl = _req_int(file_cfg, "max_ttl_minutes", 240, min_value=1)
    if max_ttl < default_ttl:
        raise ConfigError(
            "Config field 'max_ttl_minutes' must be >= 'default_ttl_minutes'"
        )

    default_alt = 2222 if cap.supports_alt_ssh_port else None
    alt_port = (
        _parse_alt_ssh_port(p_cfg, default=default_alt)
        if "alt_ssh_port" in p_cfg
        else _parse_alt_ssh_port(file_cfg, default=default_alt)
    )
    if not cap.supports_alt_ssh_port:
        alt_port = None

    default_region = (
        _opt_str(p_cfg, "default_region")
        or (_opt_str(file_cfg, "default_region") if is_default_provider else None)
        or cap.default_region
    )
    default_size = (
        _opt_str(p_cfg, "default_size")
        or (_opt_str(file_cfg, "default_size") if is_default_provider else None)
        or cap.default_size
    )
    default_image = (
        _opt_str(p_cfg, "default_image")
        or (_opt_str(file_cfg, "default_image") if is_default_provider else None)
        or cap.default_image
    )
    provider_team = _first_non_empty(
        os.environ.get("HOTAISLE_TEAM") if resolved_provider == "hotaisle" else None,
        _opt_str(p_cfg, "team"),
        env_file.get("HOTAISLE_TEAM") if resolved_provider == "hotaisle" else None,
    )
    ssh_user = _first_non_empty(_opt_str(p_cfg, "ssh_user"), cap.default_ssh_user)

    return LeaseConfig(
        provider=resolved_provider,
        api_base_url=api_base_url,
        http_proxy=http_proxy,
        ssh_proxy=ssh_proxy,
        default_region=default_region,
        default_size=default_size,
        default_image=default_image,
        default_ssh_key_path=Path(ssh_key_raw).expanduser(),
        default_ttl_minutes=default_ttl,
        max_ttl_minutes=max_ttl,
        max_concurrent_instances=_req_int(
            file_cfg, "max_concurrent_instances", 1, min_value=1
        ),
        alt_ssh_port=alt_port,
        request_timeout_s=_req_pos_float(file_cfg, "request_timeout_s", 20.0),
        state_dir=resolved_state_dir,
        config_path=resolved_cfg_path,
        credentials_path=resolved_cred_path,
        provider_team=provider_team,
        ssh_user=ssh_user,
    )


def inspect_token_source(
    credentials_path: Path | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
) -> tuple[str | None, list[str]]:
    """Return non-secret provenance of a provider's token without exposing it."""
    cap = get_provider_capability(provider)
    resolved_cred = (
        credentials_path or (default_config_dir() / "credentials.env")
    ).expanduser()
    warnings: list[str] = []

    if resolved_cred.is_file() and (resolved_cred.stat().st_mode & 0o077) != 0:
        warnings.append(
            f"credentials file permissions at {resolved_cred} are looser than 0600"
        )

    for env_name in cap.auth_env_vars:
        if os.environ.get(env_name, "").strip():
            return f"env:{env_name}", warnings

    if not resolved_cred.is_file():
        return None, warnings

    file_vars = parse_env_file(resolved_cred)
    home_str = str(Path.home())
    display_path = (
        f"~{str(resolved_cred)[len(home_str) :]}"
        if str(resolved_cred).startswith(home_str + "/")
        else str(resolved_cred)
    )
    for env_name in cap.auth_env_vars:
        if file_vars.get(env_name, "").strip():
            return f"file:{display_path}({env_name})", warnings
    return None, warnings


def try_load_token(
    credentials_path: Path | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
) -> tuple[str | None, list[str]]:
    """Attempt to resolve a provider API token without raising if missing."""
    cap = get_provider_capability(provider)
    resolved_cred = (
        credentials_path or (default_config_dir() / "credentials.env")
    ).expanduser()
    warnings: list[str] = []

    if resolved_cred.is_file() and (resolved_cred.stat().st_mode & 0o077) != 0:
        warnings.append(
            f"credentials file permissions at {resolved_cred} are looser than 0600"
        )

    for env_name in cap.auth_env_vars:
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            return env_val, warnings

    if not resolved_cred.is_file():
        return None, warnings

    file_vars = parse_env_file(resolved_cred)
    for env_name in cap.auth_env_vars:
        file_val = file_vars.get(env_name, "").strip()
        if file_val:
            return file_val, warnings
    return None, warnings


def load_token(
    credentials_path: Path | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
) -> tuple[str, list[str]]:
    """Load provider API token from env or credentials.env with mode checks."""
    cap = get_provider_capability(provider)
    resolved_cred = (
        credentials_path or (default_config_dir() / "credentials.env")
    ).expanduser()
    token, warnings = try_load_token(resolved_cred, provider=provider)
    if not token:
        names = " / ".join(cap.auth_env_vars)
        raise ConfigError(
            f"Missing {names} for provider {provider!r} in environment and "
            f"{resolved_cred}; run 'amd-gpu-lease init --provider {provider}' "
            "to configure credentials"
        )
    return token, warnings


def _format_env_value(val: str) -> str:
    if any(ch in val for ch in ("\n", "\r", "\x00")):
        raise ConfigError("Credential values must not contain newlines or NUL bytes")
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def upsert_credentials_env(
    updates: Mapping[str, str],
    *,
    credentials_path: Path | None = None,
) -> Path:
    """Atomically upsert KEY=VALUE entries into a 0600 credentials.env file.

    Preserves existing comments and other provider keys.
    """
    if not updates:
        raise ConfigError("No credential entries provided")
    cleaned: dict[str, str] = {}
    for key, val in updates.items():
        k = key.strip()
        v = val.strip()
        if not k or "=" in k or any(ch in k for ch in ("\n", "\r", " ", "\t")):
            raise ConfigError(f"Invalid credential key: {key!r}")
        if not v:
            raise ConfigError(f"Credential value for {k!r} must not be empty")
        cleaned[k] = _format_env_value(v)

    target = (
        credentials_path.expanduser()
        if credentials_path is not None
        else default_config_dir() / "credentials.env"
    )
    existing_lines = (
        target.read_text(encoding="utf-8").splitlines() if target.is_file() else []
    )
    remaining = dict(cleaned)
    out_lines: list[str] = []
    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#"):
            probe = stripped[7:].strip() if stripped.startswith("export ") else stripped
            if "=" in probe:
                line_key = probe.split("=", 1)[0].strip()
                if line_key in remaining:
                    out_lines.append(f"{line_key}={remaining.pop(line_key)}")
                    continue
        out_lines.append(raw_line)
    for key, formatted_val in remaining.items():
        out_lines.append(f"{key}={formatted_val}")

    target.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(target.parent, 0o700)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(out_lines) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


__all__ = [
    "APP_NAME",
    "ConfigError",
    "LeaseConfig",
    "default_config_dir",
    "default_state_dir",
    "inspect_token_source",
    "load_config",
    "load_token",
    "parse_env_file",
    "redact_proxy_url",
    "redact_secret",
    "try_load_token",
    "upsert_credentials_env",
]
