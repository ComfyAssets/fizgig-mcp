# Install Fizgig MCP

You need Python 3.11 or newer, a Fizgig web UI on the same computer, and [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io). No GPU packages are installed.

This has been used with a real Fizgig on Linux only. The offline tests and the installed package also pass on macOS 15 and Windows Server 2025. The private review pages (`fizgig-feedback` and `fizgig-caption-review`) refuse to run on Windows; use Linux, macOS or WSL for them.

> **Never install `fizgig-mcp` by its bare name.** The project is not on PyPI, and anyone could register the name there. Always give a repository address with a version, or a file.

## 1. Choose a source

### The repository, at a version tag

Use `git+https://github.com/ComfyAssets/fizgig-mcp@v0.27.0`. No GitHub account is needed. A full commit SHA in place of the tag is stricter still, because a tag can be moved. To see the tags:

```sh
git ls-remote --tags https://github.com/ComfyAssets/fizgig-mcp.git
```

### A wheel file

Build one with `uv build` in a checkout. Its dependencies still come from PyPI.

## 2. Install

Each of these also installs the companion commands `fizgig-dashboard`, `fizgig-feedback` and `fizgig-caption-review`.

```sh
# uv, from the repository
uv tool install "fizgig-mcp @ git+https://github.com/ComfyAssets/fizgig-mcp@v0.27.0"

# uv, from a wheel
uv tool install "/path/to/fizgig_mcp-0.27.0-py3-none-any.whl"

# pipx, from either
pipx install "git+https://github.com/ComfyAssets/fizgig-mcp@v0.27.0"
pipx install "/path/to/fizgig_mcp-0.27.0-py3-none-any.whl"
```

To run it without installing it, always give `--from`:

```sh
uvx --from "git+https://github.com/ComfyAssets/fizgig-mcp@v0.27.0" fizgig-mcp --version
uvx --from "/path/to/fizgig_mcp-0.27.0-py3-none-any.whl" fizgig-dashboard --help
```

If the commands are not found afterwards, run `uv tool update-shell` or `pipx ensurepath` and open a new terminal.

## 3. Settings

Create the settings file for your platform:

| Platform | File |
|---|---|
| Linux | `~/.config/fizgig-mcp/config.env` (or under `$XDG_CONFIG_HOME`, if that is an absolute path) |
| macOS | `~/Library/Application Support/fizgig-mcp/config.env` |
| Windows | `%APPDATA%\fizgig-mcp\config.env` |

On Linux:

```sh
case ${XDG_CONFIG_HOME:-} in /*) base=$XDG_CONFIG_HOME ;; *) base=$HOME/.config ;; esac
f="$base/fizgig-mcp/config.env"
(umask 077; mkdir -p "${f%/*}"; touch "$f")
chmod 600 "$f"
```

This keeps a file that is already there. Then add your settings, one `NAME=value` per line:

```dotenv
FIZGIG_URL=http://127.0.0.1:8081
FIZGIG_PASSWORD='your password'
# Empty: inspect and plan only.
FIZGIG_ENABLE=
```

The settings are listed in the repository's `.env.example`. Values are taken literally; `$NAME` is not expanded.

To [train a new folder](https://github.com/ComfyAssets/fizgig-mcp/blob/main/docs/reference.md#train-a-new-folder-without-the-browser) without Fizgig's browser page, name the folders that hold your training folders. `FIZGIG_OUTPUTS` is optional and adds places for the finished LoRAs besides Fizgig's own output folder. Both are JSON arrays of absolute paths to folders that exist, and `doctor` checks them:

```dotenv
FIZGIG_DATASETS='["/data/lora-datasets"]'
FIZGIG_OUTPUTS='["/data/loras"]'
```

All four commands find their settings the same way:

1. Environment variables always win, even empty ones.
2. Below them, one file is read: the one named with `--config PATH`, else by `FIZGIG_CONFIG`, else the per-user file.

A named file must be an absolute path (`~` is allowed) and must exist. If a line cannot be read, for example because a quote is missing, nothing from the file is used and the error gives the line number. A `.env` in the working directory is **ignored**, with a note on stderr, because MCP clients may start the server in a folder somebody else wrote. The one exception is for developers: the `.env` of the source checkout is read when the command runs from that checkout, and then replaces the per-user file.

## 4. Check it

```sh
fizgig-mcp --version
fizgig-mcp doctor          # add --json for scripts
```

`doctor` checks the settings file and its permissions, grants, configured paths, the state folder, Fizgig, the login, `FIZGIG_PYTHON` and, if you configured it, ComfyUI. Each failure says what to do. It changes nothing: it sends only GET requests, plus one login request if a password is set. The report leaves out your password and names configured folders by position, such as `FIZGIG_DATASETS entry 2`. The only paths in it are the settings file, the state folder and the example profiles.

| Exit code | Meaning |
|---|---|
| 0 | No failure. There may be warnings |
| 2 | Wrong command-line arguments |
| 3 | A settings problem: file, grants, paths, address or state folder |
| 4 | Fizgig did not answer, or something else answers at that address |
| 5 | The login failed or is missing |
| 6 | An optional integration is configured but not working |

With several failures you get the lowest code.

Then connect your MCP client. `fizgig-mcp config codex` prints what to run; the [client guide](clients.md) covers Claude Code, Codex, Gemini CLI, OpenCode, Antigravity CLI, Claude Desktop and Cursor.

## Upgrade, roll back, remove

An upgrade or rollback is an install of another version or wheel over the current one. Restart your MCP client afterwards.

```sh
uv tool install --force "fizgig-mcp @ git+https://github.com/ComfyAssets/fizgig-mcp@OTHER_VERSION"
pipx install --force "git+https://github.com/ComfyAssets/fizgig-mcp@OTHER_VERSION"
```

If you rebuilt a wheel without changing its version, add `--reinstall` to the uv command. Avoid `uv tool upgrade` and `pipx upgrade`: a pinned version has nothing to upgrade to.

To remove it:

```sh
uv tool uninstall fizgig-mcp     # or: pipx uninstall fizgig-mcp
```

None of these commands touch your settings file or your experiments, which live in `~/.local/state/fizgig-mcp` (or `FIZGIG_STATE`). Delete those yourself if you no longer want them. Before an upgrade you care about, stop the MCP client and copy the state folder.

## Move from a checkout to an installed package

A checkout reads its own `.env`. An installed package does not.

1. In the checkout, copy your `.env` to the per-user file for your platform ([table](#3-settings)). If you already have one, keep it and merge the two by hand. On Linux:

   ```sh
   case ${XDG_CONFIG_HOME:-} in /*) base=$XDG_CONFIG_HOME ;; *) base=$HOME/.config ;; esac
   f="$base/fizgig-mcp/config.env"
   (umask 077; mkdir -p "${f%/*}"; [ -e "$f" ] || cp .env "$f")
   chmod 600 "$f"
   ```

2. Replace any relative paths in it with absolute ones.
3. Run `fizgig-mcp doctor` from another folder.
4. In your MCP client, remove the `uv --directory … run fizgig-mcp` entry, add the one that `fizgig-mcp config codex` prints (with your client's name, see the [client guide](clients.md)), then restart the client.

Your experiments stay where they are and need no migration. `fizgig-dashboard`, `fizgig-feedback` and `fizgig-caption-review` use the same settings file.

To keep working from the checkout, change nothing: `uv run --locked fizgig-mcp` still reads its `.env`.

## Public package

There is none. When one is published, the commands will be pinned to a version, for example `uvx --from "fizgig-mcp==X.Y.Z" fizgig-mcp`. Do not use that form before the release notes announce it.

## For maintainers: build and check

```sh
uv build --out-dir dist
uv run python scripts/audit_package.py --deny WORD dist/*
uv run python scripts/check_package.py
```

The audit compares both archives with the files in git, so run it in the checkout with new files added. It lists every file that should not be there, missing files, home paths, secrets and mentions of private notes. Repeat `--deny` for each private name or trigger word. `check_package.py` installs both archives into new environments and runs the server there. The `Private :: Do Not Upload` classifier makes PyPI refuse the package.
