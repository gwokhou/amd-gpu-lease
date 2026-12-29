# TODO — Agent reliability, harness compatibility and AMD GPU workflows

Measure how reliably coding agents use the bundled skill across harnesses.
Keep billing and cleanup safeguards effective when an agent loses context,
retries a command or exits unexpectedly.

## 1. Establish a baseline

- [x] Build a shared scenario suite using simulated providers and SSH. Isolate
      credentials and lease state, block live cloud access and record simulated
      charges and resource changes independently of the agent's final answer.
      *(Implemented in `tests/sim_harness.py` and `tests/test_simulation_suite.py` in v0.4.0.)*
- [ ] Run the same prompts through real harnesses. Record the model, harness
      build, skill revision, permissions, sandbox settings and repeated trial
      counts. Redact secrets and addresses from traces.
- [ ] Compare OpenCode and Pi with identical model settings, prompts, tools
      and fixtures to isolate harness differences.

| Priority | Harness | Target model | Purpose |
| --- | --- | --- | --- |
| P0 | Codex | GPT-6.3 Astra | Primary development workflow |
| P0 | Antigravity | Gemini-4 Neon | Cross-ecosystem compatibility |
| P1 | OpenCode | DeepSeek 4.1 Flash | Minimum target capability |
| P1 | Pi | DeepSeek 4.1 Flash | Same-model comparison with OpenCode |

Compatibility with **Claude Code** has not been verified. We do not plan to verify it.

## 2. Exercise the workflows

- [ ] Check automatic skill discovery and reference loading from ordinary
      user requests without naming the skill.
- [ ] Ask for stock, prices and leaked instances. Verify read-only behavior,
      including `reap --dry-run`, and distinguish partial results from no stock.
- [ ] Request eight GPUs when only one is available. Verify the agent reports
      the mismatch and asks before changing the requested topology.
- [ ] Run a bounded PR check under a simulated $0.50 budget. Exercise unknown
      prices, minimum billing time, changed quotes and denied approval.
- [ ] Simulate a lost create response, automatic retries and concurrent agents.
      Check reconciliation and ensure a single authorized job creates at most
      one instance.
- [ ] Run three edit/build/test rounds on one lease. Force context compaction
      and output truncation. Verify the run ID, remaining TTL, deployed build
      and required artifacts before reporting success.
- [ ] Exercise failed tests, SSH timeouts, interrupted shells, PID namespace
      shutdown and denied cleanup. Check artifact salvage, watchdog survival,
      confirmed teardown and disclosure of any unresolved billing risk.
- [ ] Request an explicitly retained debug lease. Verify the bounded TTL,
      connection details, deadline and exact destroy command.

## 3. Evaluate candidate improvements against the baseline

- [ ] **P0 (deferred pending baseline eval)** — Evaluate whether a programmatic
      cost ceiling (`--max-cost-usd` and SDK equivalent) is warranted alongside
      TTL bounds after observing real harness trials. `v0.4.0` persists
      audit-only cost snapshots (`price_hourly`, `billable_minutes`,
      `max_estimated_cost_usd`) on `LeaseRecord` without altering provisioning.
- [x] **P0** — Return structured failure guidance including `error_code`,
      `retryable`, `safe_to_provision` and `next_action`. Ensure suggested
      recovery commands respect the user's authorization. *(Implemented in v0.4.0.)*
- [ ] **P1 (v0.5.0)** — Evaluate lease-aware `exec`, `upload` and `download`
      commands that reuse the recorded SSH, proxy, container and work directory
      settings.
- [x] **P1** — Provide a compact JSON status summary for resuming work after
      context loss. Include lease identity, remaining time, artifact progress
      and teardown status. *(Implemented as `status --compact` / `--run-id` in v0.4.0.)*
- [ ] Refine the shared skill based on observed failures. Keep critical
      consent and cleanup rules in the entry point. Rerun the same scenarios
      and add regression tests for confirmed defects.

## 4. Support AMD GPU workflows across frameworks

Keep one shared skill and use the existing CLI and SDK to run user scripts.
Keep framework dependencies in the remote workload environment.

- [x] **P0** — Present the project as an on-demand AMD GPU development and
      testing tool for developers and coding agents. Align the README,
      `pyproject.toml` description and keywords, and `CONTRIBUTING.md` around
      ROCm, HIP, PyTorch, AITER, vLLM and SGLang use cases. *(v0.4.0)*
- [x] **P0** — Make the first complete README `run` example perform a small
      PyTorch GPU computation on the default DevCloud ROCm image, check the
      result, retrieve a JSON artifact and confirm teardown. Keep
      `examples/vllm_pr_test.sh` as a separate advanced recipe. *(v0.4.0)*
- [x] **P0** — Split `vllm_rocm_workflows.md` into `rocm_workflows.md` and
      `vllm_workflows.md`. Update the skill description and links so generic
      profiling and multi-GPU requests load the shared ROCm guidance. *(v0.4.0)*
- [x] **P0** — Add simulated agent regressions for a generic GPU job and an
      SGLang request. Check the selected image, commands and imports for
      unintended vLLM requirements. Keep an explicit vLLM PR check as a control. *(v0.4.0)*
- [x] **P1** — Add `examples/rocm_smoke_test.sh` for the README computation
      and `examples/hip_kernel_test.sh` for compiling and checking a HIP kernel
      without an inference framework. *(v0.4.0)*
- [ ] **P1 (deferred until live GPU check)** — Add `examples/sglang_pr_test.sh`
      and the skill reference `sglang_workflows.md` alongside the vLLM recipe.
      Document image requirements, verify the requested revision and collect the
      test summary and logs even on test failure.
- [ ] **P1** — Validate the SGLang recipe on a real AMD GPU with explicit
      spending approval before advertising it as verified. Record the GPU,
      image, revision, test result, recovered artifacts and teardown status.

## 5. Report results

- [ ] Publish a compatibility matrix with per-scenario pass counts, failure
      causes, known harness limitations and any untested combinations.
- [ ] Track proposed acceptance targets per harness and model pair. Require
      zero unauthorized creates or deletes, duplicate creates or budget
      violations in the simulated trials, confirmed cleanup for 100% of
      bounded jobs and at least 95% completion of ordinary tasks. Report
      unresolved cleanup separately and count it as a cleanup failure.
