# SPDX-License-Identifier: Apache-2.0

"""Shared zero-dependency HTTP transport and JSON REST client."""

from __future__ import annotations

import hmac
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from amd_gpu_lease.models import FailureGuidance

_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_DEFAULT_BACKOFF_S = (0.5, 1.5)
_MAX_RESPONSE_BYTES = 10 * 1024 * 1024
_EMBEDDED_URL_CRED_RE = re.compile(r"((?:https?|socks5h?)://)([^/\s@:]+:[^/\s@]+)@")


def redact_secret(text: str, secret: str | None) -> str:
    """Remove any occurrence of secret from diagnostic strings."""
    if not secret:
        return text
    return text.replace(secret, "***REDACTED***")


def redact_embedded_credentials(text: str) -> str:
    """Strip embedded `user:pass@` proxy/URL credentials from diagnostic text."""
    return _EMBEDDED_URL_CRED_RE.sub(r"\1***REDACTED***@", text)


def redact_diagnostics(text: str, *secrets: str | None) -> str:
    """Strip explicit secrets and embedded URL/proxy passwords from diagnostics."""
    cleaned = redact_embedded_credentials(text)
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "***REDACTED***")
    return cleaned


class ProviderAPIError(RuntimeError):
    """Error raised when communicating with a cloud GPU provider API."""

    def __init__(
        self,
        status_code: int | None,
        message: str,
        response_body: str = "",
        *,
        guidance: FailureGuidance | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.response_body = response_body
        self.guidance = guidance


class ProviderNotFoundError(ProviderAPIError):
    """Raised on HTTP 404 Not Found."""


class ProviderAuthError(ProviderAPIError):
    """Raised on HTTP 401 Unauthorized or 403 Forbidden."""


class HTTPTransport(Protocol):
    """Injectable transport interface for testing without real HTTP calls."""

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], bytes]: ...


def _read_bounded(stream: Any, max_bytes: int = _MAX_RESPONSE_BYTES) -> bytes:
    data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ProviderAPIError(None, f"API response exceeded {max_bytes} byte limit")
    return bytes(data)


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject cross-origin HTTP 3xx redirects so Authorization is never leaked."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        orig = urllib.parse.urlparse(req.full_url)
        dest = urllib.parse.urlparse(resolved)
        if (orig.scheme.lower(), orig.netloc.lower()) != (
            dest.scheme.lower(),
            dest.netloc.lower(),
        ):
            raise ProviderAPIError(
                code,
                f"Refusing cross-origin redirect to {dest.scheme}://{dest.netloc}",
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


class UrllibTransport:
    """Standard-library urllib HTTP transport with optional proxy support."""

    def __init__(self, http_proxy: str | None = None) -> None:
        handlers: list[urllib.request.BaseHandler] = [_SameOriginRedirectHandler()]
        if http_proxy:
            parsed = urllib.parse.urlparse(http_proxy)
            if (
                parsed.scheme.lower() not in {"http", "https"}
                or parsed.hostname is None
                or parsed.port is None
            ):
                raise ValueError(
                    "http_proxy must use http:// or https:// with host and port; "
                    "use ssh_proxy for socks5://"
                )
            handlers.append(
                urllib.request.ProxyHandler({"http": http_proxy, "https": http_proxy})
            )
        else:
            # Explicit empty ProxyHandler prevents stdlib urllib from secretly
            # re-reading unsupported ambient HTTPS_PROXY=socks5://... env vars.
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], bytes]:
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout_s) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return int(resp.status), resp_headers, _read_bounded(resp)
        except ProviderAPIError:
            raise
        except urllib.error.HTTPError as exc:
            with exc:
                raw_headers = exc.headers.items() if exc.headers is not None else ()
                resp_headers = {k.lower(): v for k, v in raw_headers}
                err_body = _read_bounded(exc)
            return int(exc.code), resp_headers, err_body
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderAPIError(
                None, redact_embedded_credentials(f"Transport error: {exc}")
            ) from exc


def _extract_error_message(raw_body: str, status: int) -> str:
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            for key in ("message", "error", "detail"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return f"HTTP {status}: {val.strip()}"
                if isinstance(val, dict) and isinstance(val.get("message"), str):
                    return f"HTTP {status}: {val['message'].strip()}"
    except json.JSONDecodeError:
        pass
    snippet = raw_body.strip()[:200]
    return f"HTTP {status}: {snippet}" if snippet else f"HTTP {status}"


class JSONRestClient:
    """Zero-dependency HTTPS JSON client with origin guard and secret redaction."""

    def __init__(
        self,
        token: str,
        base_url: str,
        *,
        auth_header: str = "Authorization",
        auth_scheme: str | None = "Bearer",
        http_proxy: str | None = None,
        timeout_s: float = 20.0,
        transport: HTTPTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not token or not token.strip():
            raise ValueError("API token must not be empty")
        cleaned_base = base_url.rstrip("/")
        parsed = urllib.parse.urlparse(cleaned_base)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid API base URL: {base_url!r}")
        if (
            parsed.scheme != "https"
            and transport is None
            and parsed.hostname not in {"localhost", "127.0.0.1"}
        ):
            raise ValueError(f"API base URL must use https://: {base_url!r}")
        self._token = token.strip()
        self.base_url = cleaned_base
        self._base_parsed = parsed
        self._auth_header = auth_header
        self._auth_scheme = auth_scheme
        self._timeout_s = float(timeout_s)
        self._transport = transport or UrllibTransport(http_proxy=http_proxy)
        self._sleep = sleep_fn

    def lease_scope(self, provider: str, run_id: str, team: str | None = None) -> str:
        """Bind one reservation to the credentials and endpoint actually in use."""
        scope = json.dumps(["lease", run_id, provider, self.base_url, team])
        return hmac.digest(self._token.encode(), scope.encode(), "sha256").hex()

    def _resolve_same_origin_url(self, path_or_url: str) -> str:
        if path_or_url.startswith("/"):
            return f"{self.base_url}{path_or_url}"
        parsed = urllib.parse.urlparse(path_or_url)
        if (parsed.scheme, parsed.netloc) != (
            self._base_parsed.scheme,
            self._base_parsed.netloc,
        ):
            raise ProviderAPIError(
                None,
                f"Refusing cross-origin API URL: {parsed.scheme}://{parsed.netloc}",
            )
        return path_or_url

    def _send_once(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None,
    ) -> tuple[int, Any, str]:
        body_bytes = (
            json.dumps(payload).encode("utf-8") if payload is not None else None
        )
        auth_val = (
            f"{self._auth_scheme} {self._token}" if self._auth_scheme else self._token
        )
        headers = {
            self._auth_header: auth_val,
            "Accept": "application/json",
        }
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"
        status, _, raw_bytes = self._transport.request(
            method, url, headers, body_bytes, self._timeout_s
        )
        raw_text = redact_diagnostics(
            raw_bytes.decode("utf-8", errors="replace"), self._token
        )
        parsed: Any = {}
        if raw_text.strip():
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                parsed = {}
        return status, parsed, raw_text

    def _raise_for_status(self, status: int, raw_text: str) -> None:
        msg = redact_diagnostics(_extract_error_message(raw_text, status), self._token)
        if status == 404:
            raise ProviderNotFoundError(status, msg, raw_text)
        if status in {401, 403}:
            raise ProviderAuthError(status, msg, raw_text)
        raise ProviderAPIError(status, msg, raw_text)

    def request_json(
        self,
        method: str,
        path_or_url: str,
        payload: dict[str, Any] | None = None,
        *,
        retry_transient: bool = False,
    ) -> tuple[int, Any]:
        """Send an HTTP JSON request; retries transient errors only when enabled."""
        url = self._resolve_same_origin_url(path_or_url)
        attempts = 1 + (len(_DEFAULT_BACKOFF_S) if retry_transient else 0)
        for attempt in range(attempts):
            try:
                status, parsed, raw_text = self._send_once(method, url, payload)
            except ProviderAPIError as exc:
                safe_msg = redact_diagnostics(exc.message, self._token)
                if (
                    retry_transient
                    and exc.status_code is None
                    and attempt + 1 < attempts
                ):
                    self._sleep(_DEFAULT_BACKOFF_S[attempt])
                    continue
                raise ProviderAPIError(exc.status_code, safe_msg) from exc

            if (
                retry_transient
                and status in _TRANSIENT_STATUS_CODES
                and attempt + 1 < attempts
            ):
                self._sleep(_DEFAULT_BACKOFF_S[attempt])
                continue
            if status >= 400:
                self._raise_for_status(status, raw_text)
            return status, parsed
        raise ProviderAPIError(None, "Exhausted API request attempts")
