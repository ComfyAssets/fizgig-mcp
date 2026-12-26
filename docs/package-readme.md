# Fizgig MCP

<!-- mcp-name: io.github.ComfyAssets/fizgig-mcp -->

A local [MCP](https://modelcontextprotocol.io) server for a running [Fizgig](https://github.com/shootthesound/Fizgig) web UI. An MCP client can use it to:

- list training runs, checkpoints, datasets and training progress
- compare epochs, profile a LoRA and test Studio block settings
- check captions, masks and trigger words
- render full-quality tests in ComfyUI, if you configure it

It runs on the same computer as Fizgig, talks to it over loopback only, and needs to see the same files. It installs no GPU packages. It starts, pauses, resumes or stops training only from a plan you approved, each under its own grant. It never queues training.

**Execution is off by default.** Without `FIZGIG_ENABLE`, the tools inspect and plan but render and change nothing in Fizgig. Previews and plans are kept in a local state folder.

## Install

**Do not install `fizgig-mcp` by its bare name**: it is not on PyPI, so anyone could publish something else under that name. Install a tagged version from the repository:

```sh
uv tool install "fizgig-mcp @ git+https://github.com/ComfyAssets/fizgig-mcp@v0.27.0"
```

The [installation guide](https://github.com/ComfyAssets/fizgig-mcp/blob/main/docs/install.md) covers uvx, pipx, wheels, upgrades, rollback and removal. The source distribution also contains it as `docs/install.md`.

## Configure

Put your settings in `config.env`, readable only by you. It belongs in `~/.config/fizgig-mcp/` on Linux (or `fizgig-mcp/` under `$XDG_CONFIG_HOME`), `~/Library/Application Support/fizgig-mcp/` on macOS and `%APPDATA%\fizgig-mcp\` on Windows:

```dotenv
FIZGIG_URL=http://127.0.0.1:8081
FIZGIG_PASSWORD='your password'
FIZGIG_ENABLE=
```

Environment variables take priority. `--config PATH` or `FIZGIG_CONFIG` names another file. A `.env` in the working directory is ignored.

Then check the installation:

```sh
fizgig-mcp doctor
```

It says what is wrong and what to do about it, without showing your password or your training folders.

## Connect

Print the command and the configuration entry for your client, for example:

```sh
fizgig-mcp config codex
```

The other names are `claude-code`, `gemini`, `opencode`, `antigravity`, `claude-desktop` and `cursor`. It writes nothing. The [client guide](https://github.com/ComfyAssets/fizgig-mcp/blob/main/docs/clients.md) covers approval, logs, removal and troubleshooting; the source distribution contains it as `docs/clients.md`.

## Commands

| Command | Purpose |
|---|---|
| `fizgig-mcp` | The MCP server |
| `fizgig-mcp doctor` | Check the settings, Fizgig, the login and the optional integrations |
| `fizgig-mcp config CLIENT` | Print how to connect an MCP client |
| `fizgig-mcp evaluation export RUN` | Write what is known about one run and its dataset to a file for other tools |
| `fizgig-mcp evaluation check FILE` | Say what in such a file still holds |
| `fizgig-dashboard` | Share chosen experiments on a time-limited, read-only page |
| `fizgig-feedback` | Collect answers to a private review packet |
| `fizgig-caption-review` | Confirm or change AI caption verdicts |

Licensed under the MIT License. A few lines are adapted from Fizgig under the Apache License 2.0: see `THIRD_PARTY_NOTICES.md`.
