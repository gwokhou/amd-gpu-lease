# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib stdin/stdout TCP tunnel relay for SSH ProxyCommand."""

from __future__ import annotations

import argparse
import contextlib
import os
import select
import socket
import sys

from amd_gpu_lease.connectivity import open_tcp_or_proxy


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def relay_stdio(sock: socket.socket) -> int:
    """Relay bytes bidirectionally between stdin/stdout and a connected socket."""
    stdin_fd = sys.stdin.fileno()
    stdout_fd = sys.stdout.fileno()
    sock.settimeout(None)
    stdin_open = True
    try:
        while True:
            read_fds: list[socket.socket | int] = [sock]
            if stdin_open:
                read_fds.append(stdin_fd)
            readable, _, _ = select.select(read_fds, [], [])
            if stdin_fd in readable:
                chunk = os.read(stdin_fd, 65536)
                if not chunk:
                    stdin_open = False
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_WR)
                else:
                    sock.sendall(chunk)
            if sock in readable:
                chunk = sock.recv(65536)
                if not chunk:
                    return 0
                _write_all(stdout_fd, chunk)
    except (BrokenPipeError, OSError):
        return 0
    finally:
        sock.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stdio proxy relay for OpenSSH ProxyCommand"
    )
    parser.add_argument("--proxy", default=None, help="HTTP or SOCKS5 proxy URL")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    args = parser.parse_args(argv)
    sock = open_tcp_or_proxy(
        args.host, args.port, proxy=args.proxy, timeout_s=args.timeout
    )
    return relay_stdio(sock)


if __name__ == "__main__":
    raise SystemExit(main())
