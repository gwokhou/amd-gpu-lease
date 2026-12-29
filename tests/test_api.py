# SPDX-License-Identifier: Apache-2.0

"""Unit tests for DigitalOceanV2Provider REST client and error/retry invariants."""

from __future__ import annotations

import pytest

from amd_gpu_lease.http_client import (
    ProviderAPIError,
    ProviderAuthError,
    ProviderNotFoundError,
    UrllibTransport,
    _read_bounded,
)
from amd_gpu_lease.models import USER_DATA_MAX_BYTES
from amd_gpu_lease.providers.digitalocean import DigitalOceanV2Provider
from tests.fakes import FakeDevCloudTransport


def test_client_paginates_all_images() -> None:
    transport = FakeDevCloudTransport(image_page_size=1)
    client = DigitalOceanV2Provider(
        "tok_test_123", transport=transport, sleep_fn=lambda _: None
    )
    images = client.list_images()
    assert len(images) == 3
    assert [img.slug for img in images] == [
        "amddeveloperclou-pytorch2100rocm7",
        "amddevelopercloud-rocm72software",
        "ubuntu-24-04-x64",
    ]


def test_client_paginates_safely_when_next_link_points_to_digitalocean() -> None:
    transport = FakeDevCloudTransport(
        image_page_size=1,
        custom_images_next_link="https://api.digitalocean.com/v2/images?per_page=200&page=2",
    )
    client = DigitalOceanV2Provider(
        "tok_test_123", transport=transport, sleep_fn=lambda _: None
    )
    images = client.list_images()
    assert len(images) == 3
    assert all(
        url.startswith("https://api.devcloud.amd.com/")
        for url in transport.requested_urls
    )


def test_client_rejects_cross_origin_request_url() -> None:
    transport = FakeDevCloudTransport()
    client = DigitalOceanV2Provider(
        "tok_test_123", transport=transport, sleep_fn=lambda _: None
    )
    with pytest.raises(ProviderAPIError, match="cross-origin"):
        client._request_json("GET", "https://evil.example.com/v2/account")


def test_client_retries_get_and_delete_but_never_retries_post() -> None:
    transport = FakeDevCloudTransport(
        transient_errors={
            ("GET", "/v2/account"): [503, 429],
            ("DELETE", "/v2/droplets/1001"): [502],
            ("POST", "/v2/droplets"): [503],
        }
    )
    client = DigitalOceanV2Provider(
        "tok_secret_xyz", transport=transport, sleep_fn=lambda _: None
    )

    acc = client.get_account()
    assert acc.status == "active"

    with pytest.raises(ProviderAPIError, match="HTTP 503"):
        client.create_instance(
            name="test",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            ssh_keys=[100001],
            tags=["managed-by:amd-gpu-lease"],
        )
    post_calls = [c for c in transport.requests_log if c[0] == "POST"]
    assert len(post_calls) == 1

    transport.droplets[1001] = {
        "id": 1001,
        "name": "x",
        "status": "active",
        "size_slug": "s",
        "tags": [],
    }
    assert client.delete_instance(1001) is True
    assert 1001 not in transport.droplets


def test_client_error_mapping_and_secret_redaction() -> None:
    transport = FakeDevCloudTransport(
        balance_forbidden=True,
        transient_errors={("GET", "/v2/account"): [401]},
    )
    client = DigitalOceanV2Provider(
        "tok_never_leak", transport=transport, sleep_fn=lambda _: None
    )
    assert client.get_balance() is None
    with pytest.raises(ProviderAuthError):
        client.get_account()
    with pytest.raises(ProviderNotFoundError):
        client.get_instance(999999)


def test_create_instance_enforces_guardrails_and_user_data_limit() -> None:
    transport = FakeDevCloudTransport()
    client = DigitalOceanV2Provider(
        "tok_test_123", transport=transport, sleep_fn=lambda _: None
    )
    with pytest.raises(ValueError, match="exceeds"):
        client.create_instance(
            name="too-big",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            ssh_keys=[100001],
            tags=[],
            user_data="x" * (USER_DATA_MAX_BYTES + 1),
        )

    client.create_instance(
        name="safe",
        region="atl1",
        size="gpu-mi300x1-192gb-devcloud",
        image="amddeveloperclou-pytorch2100rocm7",
        ssh_keys=[100001],
        tags=["managed-by:amd-gpu-lease"],
    )
    _, _, body = transport.requests_log[-1]
    assert body is not None
    assert body["backups"] is False
    assert body["ipv6"] is False
    assert body["monitoring"] is False


def test_pagination_exceeds_max_pages_and_transport_guards() -> None:
    import io

    transport = FakeDevCloudTransport(image_page_size=1)
    client = DigitalOceanV2Provider(
        "tok_test_123", transport=transport, sleep_fn=lambda _: None
    )
    with pytest.raises(ProviderAPIError, match="max_pages"):
        client._get_paginated("/v2/images?per_page=1", "images", max_pages=2)

    with pytest.raises(ValueError, match="socks5"):
        UrllibTransport(http_proxy="socks5://127.0.0.1:1080")

    with pytest.raises(ProviderAPIError, match="exceeded"):
        _read_bounded(io.BytesIO(b"x" * 64), max_bytes=32)


def test_urllib_transport_http_error_closes_stream_and_handles_none_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import urllib.error
    from typing import Any, cast

    tr = UrllibTransport()
    fp = io.BytesIO(b'{"message":"bad gateway"}')

    def _raise_http_err(_req: object, timeout: float = 0.0) -> object:
        del timeout
        raise urllib.error.HTTPError(
            url="https://api.devcloud.amd.com/v2/account",
            code=502,
            msg="Bad Gateway",
            hdrs=cast(Any, None),
            fp=fp,
        )

    monkeypatch.setattr(tr._opener, "open", _raise_http_err)
    status, headers, body = tr.request(
        "GET", "https://api.devcloud.amd.com/v2/account", {}, None, 5.0
    )
    assert status == 502
    assert headers == {}
    assert body == b'{"message":"bad gateway"}'
    assert fp.closed is True


def test_urllib_transport_blocks_cross_origin_redirect_and_ambient_socks_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.server
    import threading
    import urllib.error

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/redirect-evil":
                self.send_response(302)
                self.send_header("Location", "https://evil.example.com/steal")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # Ambient HTTPS_PROXY=socks5:// must NOT be picked up by urllib when proxy=None.
        monkeypatch.setenv("HTTPS_PROXY", "socks5://alice:s3cr3t@127.0.0.1:1080")
        monkeypatch.setenv("HTTP_PROXY", "socks5://alice:s3cr3t@127.0.0.1:1080")
        tr = UrllibTransport(http_proxy=None)
        status, _, body = tr.request(
            "GET", f"http://127.0.0.1:{port}/ok", {}, None, 5.0
        )
        assert status == 200
        assert body == b'{"ok":true}'

        # Cross-origin 3xx redirects must be rejected before forwarding headers.
        with pytest.raises(ProviderAPIError, match="cross-origin redirect"):
            tr.request(
                "GET",
                f"http://127.0.0.1:{port}/redirect-evil",
                {"Authorization": "Bearer secret"},
                None,
                5.0,
            )

        # Embedded proxy credentials in transport errors must be redacted.
        def _fail_with_creds(_req: object, timeout: float = 0.0) -> object:
            del timeout
            raise urllib.error.URLError("proxy http://alice:s3cr3t@127.0.0.1:8080 down")

        monkeypatch.setattr(tr._opener, "open", _fail_with_creds)
        with pytest.raises(ProviderAPIError) as err_info:
            tr.request("GET", f"http://127.0.0.1:{port}/ok", {}, None, 5.0)
        assert "s3cr3t" not in str(err_info.value)
        assert "***REDACTED***" in str(err_info.value)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)
