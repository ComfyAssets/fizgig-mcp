# Fizgig MCP

Let your AI assistant work with [Fizgig](https://github.com/shootthesound/Fizgig): review LoRA training runs, find the best epoch, check captions and masks, and plan the next training. You approve each plan before it runs.

Fizgig MCP is a local [MCP](https://modelcontextprotocol.io) server. It runs on the same computer as Fizgig, talks to it over loopback only, and installs no GPU packages.

**Nothing runs until you allow it.** A new installation can only look and plan. You switch on each kind of work yourself.

## Quick start

You need a running Fizgig web UI, Python 3.11 or newer, Git and [uv](https://docs.astral.sh/uv/). These commands are for Linux; the [installation guide](docs/install.md) has the macOS and Windows settings paths, pipx and wheels.

### 1. Install

```sh
uv tool install "fizgig-mcp @ git+https://github.com/ComfyAssets/fizgig-mcp@v0.27.0"
```

This installs version 0.27.0. If the command is not found afterwards, run `uv tool update-shell` and open a new terminal.

> **Do not run `uv tool install fizgig-mcp` or `pip install fizgig-mcp`.** It is not on PyPI, and somebody else could take that name.

### 2. Add your settings

```sh
mkdir -p ~/.config/fizgig-mcp
touch ~/.config/fizgig-mcp/config.env
chmod 600 ~/.config/fizgig-mcp/config.env
```

Put this in `~/.config/fizgig-mcp/config.env`. Leave the password out if Fizgig has none:

```dotenv
FIZGIG_URL=http://127.0.0.1:8081
FIZGIG_PASSWORD='your password'
FIZGIG_ENABLE=
```

Check it. `doctor` says `Ready.` or tells you what to fix:

```sh
fizgig-mcp doctor --config "$HOME/.config/fizgig-mcp/config.env"
```

### 3. Connect your client

Run the line for the client you use, then restart it.

**Claude Code**

```sh
claude mcp add --scope user fizgig -- "$(command -v fizgig-mcp)" --config "$HOME/.config/fizgig-mcp/config.env"
```

**Codex CLI**

```sh
codex mcp add fizgig -- "$(command -v fizgig-mcp)" --config "$HOME/.config/fizgig-mcp/config.env"
```

**Gemini CLI**

```sh
gemini mcp add -s user fizgig "$(command -v fizgig-mcp)" -- --config "$HOME/.config/fizgig-mcp/config.env"
```

**OpenCode**

```sh
opencode mcp add fizgig --global -- "$(command -v fizgig-mcp)" --config "$HOME/.config/fizgig-mcp/config.env"
```

**Antigravity CLI**

```sh
agy mcp add fizgig -- "$(command -v fizgig-mcp)" --config "$HOME/.config/fizgig-mcp/config.env"
```

Codex, Gemini CLI, OpenCode and Antigravity replace an existing entry named `fizgig` without asking. For Claude Desktop or Cursor, `fizgig-mcp config claude-desktop --config "$HOME/.config/fizgig-mcp/config.env"` or `fizgig-mcp config cursor --config "$HOME/.config/fizgig-mcp/config.env"` prints the entry to paste. The [client guide](docs/clients.md) covers approval prompts, logs, removal and what was tested.

### 4. Try it

> Use Fizgig to list my latest runs and inspect Studio. Tell me which jobs are active.

## Things to ask

- “Which epoch of my last run looks best, and what is the evidence?”
- “Check the captions and masks in this dataset. What should I fix first?”
- “Compare my last two runs. What can we really conclude?”
- “Plan a MOSS training for my new folder with the recipe of my best run. Stop before starting.”
- “Is this run still improving, or should I stop it?”

## Allow it to do more

Add grants to `FIZGIG_ENABLE`, separated by commas, and restart your client. Every action still starts as a plan, and `run_experiment` carries it out once. Set your client to ask before `run_experiment`; the [client guide](docs/clients.md#approval) shows how. The grants apply to every request from a connected client.

| To allow | Grants |
|---|---|
| Profile a LoRA | `weights`, `quick`, `thorough` |
| Compare block strengths in Studio | `studio`, `sweep`, `setup` |
| Compare epochs in LoRA Royale | `royale` |
| Change the training form | `settings` |
| Change captions, masks and pictures in a dataset | `captions`, `masks`, `prep`, `screen`, `remove`, `recaption` |
| Start and control training | `train_start`, `train_pause`, `train_resume`, `train_stop` |
| Search training settings within a budget | `search` with `train_start` |
| Render in ComfyUI at full quality | `comfy` |

Dataset changes and new training folders also need the folders you allow:

```dotenv
FIZGIG_DATASETS='["/path/to/datasets"]'
FIZGIG_ENABLE=train_start,train_stop
```

## Update or remove

To update, run the install command from this page again with `--force` after `uv tool install`, then restart your client. To remove it, first remove `fizgig` from your client, then:

```sh
uv tool uninstall fizgig-mcp
```

Going back to an earlier version works the same way: see [upgrade, roll back, remove](docs/install.md#upgrade-roll-back-remove).

## Documentation

| Page | What it covers |
|---|---|
| [Installation](docs/install.md) | All install methods, settings, `doctor` and upgrades |
| [Clients](docs/clients.md) | Each client, approval, troubleshooting and tested versions |
| [Tool reference](docs/reference.md) | Every tool, grant and limit |
| [Fizgig on another machine](docs/remote-gpu.md) | Running over SSH; tested with synthetic parts only |
| [What has been verified](docs/reference.md#verification) | Live, replayed, offline and untested |
| [Changelog](CHANGELOG.md) | What changed in each version |

It has been used with a real Fizgig on Linux only. The offline tests also pass on macOS and Windows. The private review pages do not run on native Windows.

## Develop

```sh
git clone https://github.com/ComfyAssets/fizgig-mcp.git
cd fizgig-mcp
uv sync --locked
touch .env && chmod 600 .env       # your settings; .env.example lists them all
uv run --locked fizgig-mcp doctor
uv run --locked fizgig-mcp config claude-code   # prints the entry for this checkout
```

Run the checks before a pull request:

```sh
uv run --locked python scripts/run_tests.py
uv run --locked ruff check . && uv run --locked ruff format --check .
```

Run `uv sync --locked` again after you pull, because the client starts the program directly. [Releasing](docs/releasing.md) has the release checklist.

## License

[MIT](LICENSE). A few lines that follow Fizgig's caption rules are adapted from [Fizgig](https://github.com/shootthesound/Fizgig) under the Apache License 2.0: see the [third-party notices](THIRD_PARTY_NOTICES.md).
