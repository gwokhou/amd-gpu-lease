# Security Policy

## Security Model & Built-in Guarantees

`amd-gpu-lease` interacts directly with cloud provider billing/provisioning APIs using your own credentials (BYO-key). The codebase enforces the following security invariants by design:

- **Local-only credentials (`0600`) & least-privilege scopes:** API tokens are loaded from environment variables or `~/.config/amd-gpu-lease/credentials.env`. Run `amd-gpu-lease init --provider <name> --print-scopes` to create Custom-Scope tokens instead of Full Access. Looser file permissions trigger a warning. Tokens are **never** written into `cloud-init` / `user_data`, remote scripts, local lease records, watchdog CLI arguments, or archived audit JSON.
- **Credential provenance transparency:** `amd-gpu-lease providers` and `amd-gpu-lease doctor` report where each provider token was resolved from (`env:<VAR>` or `file:...`) without ever printing secret values.
- **Pre-billing transparency (`--dry-run`):** Both `up --dry-run` and `run --dry-run` execute read-only preflight validation and report the target SKU, hourly price, TTL, modeled billable minutes and estimated compute cost before sending any `POST` creation request.
- **Lease lifetime.** The CLI and `load_manager()` require a detached watchdog by default. The child reloads configuration and credentials from the same paths. Before acknowledging the saved lease, it verifies the token, API endpoint and effective Hot Aisle team using per-lease HMACs sent through a private pipe. A mismatch or other startup failure triggers a rollback attempt by the original client. Check teardown after any error. The low-level SDK constructor, `--no-watchdog` and `watchdog=False` lack this protection. Keep the host, credentials and network available until teardown. Estimates and TTLs cannot enforce a cloud spending limit.
- **Cleanup authorization.** `reap --dry-run` only previews. Ordinary `reap` can delete managed orphans and archive records. Inspect each provider and authorize specific targets before cleanup. The concurrency limit combines shared local state with the selected provider's live managed instances.
- **Diagnostic redaction:** API tokens and embedded proxy passwords (`http://user:pass@host:port`, `socks5://...`) are stripped (`***REDACTED***`) before error reporting or JSON serialization.
- **Same-origin HTTP guard & bounded reads:** `JSONRestClient` rejects cross-origin redirect/pagination URLs, requires `https://` for non-loopback endpoints, and caps API response reads at 10 MiB.
- **No accidental `POST` retries:** Transient HTTP retries apply only to idempotent `GET`/`DELETE` requests—never to `POST` instance creation—to prevent duplicate GPU billing.
- **SSH agent isolation:** `SubprocessSSHExecutor` explicitly passes `IdentitiesOnly=yes` and `ForwardAgent=no` so a user's global `~/.ssh/config` cannot forward local SSH agent credentials onto rented cloud hosts.
- **Safe artifact harvesting:** Local relative paths are validated against directory traversal, symlink artifacts are rejected during SHA256 verification, and `serve-catalog` binds to `127.0.0.1` by default (emitting a warning to `stderr` if explicitly bound to a non-loopback interface).
- **Zero third-party runtime dependencies:** Pure Python 3.11+ standard library + system OpenSSH (`ssh`/`scp`), minimizing supply-chain surface.

## Known Threat Boundaries & Recommended Defense-in-Depth

To keep the threat model transparent, note these intentional tradeoffs:

1. **Same-user local file access & coding-agent isolation:** A `0600` plaintext `credentials.env` file protects against other OS users (the same model as `~/.aws/credentials`, `doctl`, and `~/.ssh/id_ed25519`), **not** against malicious processes or unsandboxed agents running under your own OS user account. When using coding agents, **avoid exporting provider tokens in `~/.bashrc` / shell profiles** (child processes and sandboxes inherit environment variables); instead store tokens only in `0600 ~/.config/amd-gpu-lease/credentials.env`, run the agent inside a filesystem sandbox that restricts `~/.config/`, and only approve/allowlist `amd-gpu-lease` invocations outside the sandbox. Always pair this with **Custom Scopes (least privilege)**, **short token expiry (30–90 days)**, and **cloud-account spending limits**.
2. **Why `0600 credentials.env` instead of OS Keyring (and PID-namespace sandboxes):** `amd-gpu-lease` intentionally avoids desktop keyrings (e.g., GNOME Keyring / Secret Service over D-Bus) so headless SSH hosts, locked desktop sessions, and detached background TTL `watchdog` processes can reliably read credentials and confirm HTTP `404` teardown without hanging on D-Bus or desktop unlock—and to keep runtime dependencies at zero. Also avoid running `amd-gpu-lease up` inside an ephemeral PID-isolated sandbox (such as `bwrap --unshare-pid` or a short-lived container), because exiting the command tears down the PID namespace and kills the detached TTL watchdog; run `amd-gpu-lease` on the host instead (matching the coding-agent isolation model above).
3. **Ephemeral SSH host keys (`StrictHostKeyChecking=no`):** Because cloud GPU instances generate fresh host keys on every boot and do not expose verified out-of-band host fingerprints uniformly across providers, SSH connections disable host-key pinning for ephemeral leases. Do not transmit sensitive secrets over leased GPU instances.
4. **Unauthenticated `serve-catalog`:** The built-in HTTP catalog server is designed strictly for loopback (`127.0.0.1`) or trusted private networks; it has no built-in HTTP auth (though it never returns API tokens).

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (such as credential leakage, path traversal, or command injection).

Instead, use GitHub's private **Security Advisories** ("Report a vulnerability" under the repository's **Security** tab) or contact the maintainer directly via the email listed in git commit history. Include reproduction steps and affected version; we aim to acknowledge reports within 72 hours.
