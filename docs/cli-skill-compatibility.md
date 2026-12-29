# Keeping the agent skill compatible with the CLI

**Let the executable that will run the job supply its own instructions.** Keep the agent skill optional. A small `SKILL.md` can tell an agent when to use the tool and how to request the relevant guide. Ship the command examples and recovery procedures in the Python wheel so that upgrading or rolling back the CLI also selects the corresponding instructions.

## Where v0.4.0 can get out of sync

The [v0.4.0 entry point](https://github.com/gwokhou/amd-gpu-lease/blob/v0.4.0/skills/amd-gpu-lease/SKILL.md) asks the agent to check the CLI version and look for `offers --strict`. The [v0.3.0 CLI](https://github.com/gwokhou/amd-gpu-lease/blob/v0.3.0/src/amd_gpu_lease/cli.py) already accepts that flag. Its parser rejects `status --run-id … --compact` and `destroy --confirm-absent`, both used in the [v0.4.0 recovery guide](https://github.com/gwokhou/amd-gpu-lease/blob/v0.4.0/skills/amd-gpu-lease/references/recovery_and_cleanup.md). In the other direction, an agent with the [older guide](https://github.com/gwokhou/amd-gpu-lease/blob/v0.3.0/skills/amd-gpu-lease/references/recovery_and_cleanup.md) misses the steps for an unconfirmed create.

The [Agent Skills specification](https://agentskills.io/specification) allows an environment description in `compatibility` and arbitrary strings in `metadata`, including a version. It defines no requirement for hosts to compare those values with an installed executable. An agent can also load a different executable through its own `PATH`.

## Reproducing the upgrade

In an isolated home directory, we installed the CLI and skill from the v0.3.0 GitHub tag. With these pinned sources, `uv tool upgrade amd-gpu-lease` (uv 0.14.0) and `npx skills update amd-gpu-lease -g -y` (skills 1.13.1) both reported no updates and stayed on v0.3.0. Changing one source left the other installation untouched.

Before upgrading, [review active leases](../CHANGELOG.md#upgrading-from-v030). For v0.4.0, select the tag explicitly for each component. CLI-only users need just the first command. The second command targets Codex and Antigravity in this example.

```bash
uv tool install git+https://github.com/gwokhou/amd-gpu-lease@v0.4.0
npx skills add https://github.com/gwokhou/amd-gpu-lease/tree/v0.4.0/skills/amd-gpu-lease -g -a codex antigravity
```

After this upgrade, both agent paths resolved to the same directory. All nine files matched the tag byte for byte, including the separate ROCm and vLLM guides. All nine [v0.4.0 skill tests](https://github.com/gwokhou/amd-gpu-lease/blob/v0.4.0/tests/test_skill.py) passed using the installed CLI, SDK and skill with a local simulated provider. This checked the installed files and examples without renting a GPU. An already running agent may still have the previous guide in its context.

## How other CLIs handle upgrades

| Project | Where instructions come from | What happens on upgrade |
| --- | --- | --- |
| [Vercel agent-browser](https://agent-browser.dev/skills) | `npx skills add` installs a short discovery skill. The agent calls `agent-browser skills get core` or requests a reference with `--ref`. | By default, the active CLI reads the guides bundled with its package. The discovery skill can stay in place while the guides change. |
| [Prisma](https://www.prisma.io/docs/cli/skills) | `prisma skills sync` copies guides from installed packages into project directories and records the package version in each copy. | Sync refreshes mismatched copies and leaves unowned directories intact. A project can run sync from a package installation hook. |
| [Serverless Framework](https://github.com/serverless/serverless/blob/main/docs/sf/guides/agent-skills.md#automatic-updates) | The CLI can install managed copies or print a bundled skill or reference through `serverless agent skills read`. | Eligible successful commands refresh older managed copies. Automatic updates skip CI, help and version queries. An older CLI leaves a newer copy in place. |

## Implementation and verification

The optional [entry point](../skills/amd-gpu-lease/SKILL.md) asks the active executable for its safety checks and workflow index. The [CLI](../src/amd_gpu_lease/cli.py) serves `amd-gpu-lease skill [topic]` from the [packaged guides](../src/amd_gpu_lease/guides/) before loading provider configuration. It never updates agent directories. Lease protections remain in the CLI even when no skill is installed.

Users of the [v0.4.0 release](https://github.com/gwokhou/amd-gpu-lease/releases/tag/v0.4.0) or earlier need a [one-time migration](../README.md#upgrading-the-skill). A local upgrade trial started with the tagged v0.4.0 CLI and its full skill. After installing the new CLI and replacing the entry point once, we switched to a test build with a changed recovery guide and back. The guide followed the executable in both directions while the entry point remained unchanged. Rolling back further to v0.4.0 required restoring its old skill.

[CI](../.github/workflows/ci.yml) runs the [workflow tests](../tests/test_skill.py) against the installed wheel from outside the checkout. They read each topic through the CLI and exercise the documented previews against a [local provider](../tests/conftest.py).
