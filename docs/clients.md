# Connect an MCP client

Fizgig MCP is a program that your client starts on your own computer. It works with any client that can run a local (stdio) MCP server.

## Quick start

1. [Install it](install.md), create the settings file and run `fizgig-mcp doctor` until it says `Ready.`
2. Print the instructions for your client:

   ```sh
   fizgig-mcp config claude-code
   ```

   The other names are `codex`, `gemini`, `opencode`, `antigravity`, `claude-desktop` and `cursor`. If your settings are not in the default file, add `--config /path/to/config.env`. The file must exist, but it may be empty. Print the entry again if you later use another file.
3. Run the command it prints, or merge the printed entry into the client's configuration file.
4. Restart the client.
5. Ask: “Use Fizgig to list my latest runs and inspect Studio. Tell me which jobs are active.”

`fizgig-mcp config` only prints. It does not edit configuration files, so it cannot damage one. The entry holds two absolute paths, the program and its settings file. Your password and your `FIZGIG_ENABLE` grants stay in the settings file. The absolute paths also mean that a client started from the desktop, with a different `PATH`, still finds the program.

- **The name `fizgig` may be taken.** Codex, Gemini CLI, OpenCode and Antigravity replace an entry of that name without asking. Claude Code refuses instead. Look at the client's list first.
- **Moving from a checkout?** Remove the old `uv --directory … run fizgig-mcp` entry, then add the new one.
- **Do not run `config` through `uvx`.** It would print a path in uv's cache, which can disappear. Use `uv tool install`.
- **Project entries.** The commands below add Fizgig for all your projects. The paths are personal, so do not commit them in a project's configuration.

## Approval

Execution is off until you grant operations in the settings file, whatever the client allows. Once you grant some, let the client ask you before each `run_experiment`, because that is the tool that starts work. Each section below shows how. Never use an option that skips all confirmations, such as Gemini's `--trust`.

## Claude Code

```sh
claude mcp add --scope user fizgig -- /path/to/bin/fizgig-mcp --config /path/to/config.env
```

Or in `~/.claude.json`:

```json
{
  "mcpServers": {
    "fizgig": {
      "type": "stdio",
      "command": "/path/to/bin/fizgig-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

- **Check:** `claude mcp get fizgig`, or `/mcp` in a session. In a folder you have not trusted yet it says “Not checked”.
- **Restart:** leave the session and start `claude` again.
- **Approval:** Claude Code asks for each tool until you allow it. This rule in `~/.claude/settings.json` keeps it asking for `run_experiment`, even if you allow the rest:

  ```json
  {"permissions": {"ask": ["mcp__fizgig__run_experiment"]}}
  ```

- **Logs:** `claude --debug-file /path/to/debug.log`
- **Remove:** `claude mcp remove fizgig --scope user`

## Codex CLI

```sh
codex mcp get fizgig    # shows an existing entry, which the next command would replace
codex mcp add fizgig -- /path/to/bin/fizgig-mcp --config /path/to/config.env
```

Or in `~/.codex/config.toml`:

```toml
[mcp_servers.fizgig]
command = "/path/to/bin/fizgig-mcp"
args = ["--config", "/path/to/config.env"]
```

- **Slow tools:** Codex stops a tool after 60 seconds. Add `tool_timeout_sec = 120` to the entry, or more for face scoring.
- **Check:** `codex mcp get fizgig`, or `/mcp` in a session.
- **Restart:** leave Codex and start it again.
- **Approval:** add this to the same file:

  ```toml
  [mcp_servers.fizgig.tools.run_experiment]
  approval_mode = "prompt"
  ```

  `codex exec` cannot ask, so it then refuses `run_experiment`.
- **Logs:** set `log_dir` in the same file and start Codex with `RUST_LOG=debug`.
- **Remove:** `codex mcp remove fizgig`

The Codex IDE extension reads the same file.

## Gemini CLI

Google moved personal accounts to Antigravity CLI on 2026-06-18. Gemini CLI remains for enterprise licences.

```sh
gemini mcp add -s user fizgig /path/to/bin/fizgig-mcp -- --config /path/to/config.env
```

Or in `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "fizgig": {
      "command": "/path/to/bin/fizgig-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

- **Check:** `gemini mcp list`. Servers show as “Disabled” until you trust the folder with `gemini trust`.
- **Restart:** leave Gemini CLI and start it again.
- **Approval:** Gemini CLI asks for each tool by default. To keep it asking for `run_experiment`, put this in `~/.gemini/policies/fizgig.toml`:

  ```toml
  [[rule]]
  mcpName = "fizgig"
  toolName = "run_experiment"
  decision = "ask_user"
  priority = 200
  ```

  `gemini -p` cannot ask, so it then refuses the tool.
- **Logs:** `/mcp list` in a session. A server that fails to start shows little more than “MCP issues detected”; run `doctor`.
- **Remove:** `gemini mcp remove -s user fizgig`. Without `-s user` it looks in the project only.

## OpenCode

```sh
opencode mcp add fizgig --global -- /path/to/bin/fizgig-mcp --config /path/to/config.env
```

Or in `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "servers": {
      "fizgig": {
        "type": "local",
        "command": [
          "/path/to/bin/fizgig-mcp",
          "--config",
          "/path/to/config.env"
        ]
      }
    }
  }
}
```

- **Check:** `opencode mcp list`. The first answer can say that no servers are configured while OpenCode is still loading; ask again after a few seconds.
- **Restart:** leave OpenCode and restart its background service with `opencode service restart`.
- **Approval:** OpenCode asks when no rule matches. The last matching rule wins, so put this one last in the same file:

  ```json
  {"permissions": [{"action": "fizgig_run_experiment", "resource": "*", "effect": "ask"}]}
  ```

- **Logs:** `opencode debug paths` prints the log folder.
- **Remove:** there is no command. Delete the `fizgig` entry from the file.

Choose your model before you start. Without a login or a usable model, OpenCode 2.6.7 used a free hosted model, which then receives the names, paths and results that the tools return.

## Antigravity CLI

```sh
agy mcp add fizgig -- /path/to/bin/fizgig-mcp --config /path/to/config.env
```

Or in `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "fizgig": {
      "command": "/path/to/bin/fizgig-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

- **Check:** `agy mcp list`. It shows the entry but does not start the server.
- **Restart:** leave `agy` and start it again.
- **Approval:** it asks before each MCP tool by default. Do not add an allow rule that covers `fizgig/run_experiment`.
- **Logs:** we found no documented log location. Run `doctor` instead.
- **Remove:** `agy mcp remove fizgig`

## Claude Desktop

Open the file with Settings > Developer > Edit Config and merge:

```json
{
  "mcpServers": {
    "fizgig": {
      "command": "/path/to/bin/fizgig-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

Quit the app completely and open it again. To remove the server, delete the entry.

A Claude Desktop bundle (MCPB) is not offered for now. Its `python` type cannot carry our compiled dependencies portably, so only the newer `uv` type would work, and we found no Anthropic page that says Claude Desktop supports it. We will look again once that type is documented and a real install has been tested; the setup above does not depend on it.

## Cursor

Its documentation now calls it Grok Build. Merge this into `~/.cursor/mcp.json` and restart the app:

```json
{
  "mcpServers": {
    "fizgig": {
      "type": "stdio",
      "command": "/path/to/bin/fizgig-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

It asks before MCP tools by default. Its cloud agents cannot use this server.

## Clients that run in the cloud

Claude on the web, ChatGPT on the web and other cloud agents cannot use Fizgig MCP. It must run on the computer that runs Fizgig, because it talks to Fizgig over loopback and reads the same files.

If Fizgig runs on another machine that you can reach over SSH, a client on your own computer can start the server there. See [Use Fizgig on another machine](https://github.com/ComfyAssets/fizgig-mcp/blob/main/docs/remote-gpu.md).

## Troubleshooting

**No tools appear.** Clients say little when a server fails to start. Run the same program with the same file yourself:

```sh
/path/to/bin/fizgig-mcp doctor --config /path/to/config.env
```

- `doctor` reports a problem: follow its advice, then restart the client.
- `doctor` says `Ready.`: check that the client's entry has the same two paths, that you restarted the client, and that you trusted the folder (Claude Code, Codex projects, Gemini CLI).
- The computer is very busy: Codex and OpenCode can begin without Fizgig's tools when the server starts slowly. Restart the client once the computer is less busy. In Codex you can also add `startup_timeout_sec = 30` to the entry.
- The program is gone, for example after moving a checkout: run `fizgig-mcp config` with your client's name again.

**A setting has no effect.** Environment variables win over the settings file, and clients pass on different parts of your shell's environment. Codex passes almost nothing; Gemini CLI removes names such as `FIZGIG_PASSWORD`. Keep the settings in the file.

**“Execution disabled.”** This is the default. The message names the missing grant. See `FIZGIG_ENABLE` in the settings file.

**Special characters in paths.** The printed command is quoted for your shell. In JSON and in TOML double quotes, a backslash is written twice: `"C:\\Tools\\fizgig-mcp.exe"`. Avoid folders with `$`, `%`, a backtick or `{` in their names, because shells and clients may expand them.

**Windows.** The offline tests pass on Windows Server 2025, with a synthetic Fizgig and no real client. The private review pages refuse to run there. The printed command puts paths in double quotes for PowerShell and cmd, which is also untried. If a path has a character those shells could act on, such as `$` or a curly quote, only the entry is printed. If the client complains about `--config`, use the entry too.

## What has been tested

All on Linux (CachyOS), 2026-12-24. macOS and Windows have not been tested with any client.

| Client | Version | Tested | Source |
|---|---|---|---|
| Claude Code | 2.1.358 | Real session | [MCP](https://code.claude.com/docs/en/mcp.md), [permissions](https://code.claude.com/docs/en/permissions.md) |
| Codex CLI | 0.179.0 | Real session | [MCP](https://learn.chatgpt.com/docs/extend/mcp.md), [configuration](https://learn.chatgpt.com/docs/config-file/config-reference.md) |
| Gemini CLI | 0.74.1 | Real session | [MCP](https://github.com/google-gemini/gemini-cli/blob/main/docs/tools/mcp-server.md), [policies](https://github.com/google-gemini/gemini-cli/blob/main/docs/reference/policy-engine.md) |
| OpenCode | 2.6.7 | Real session, in its default Code Mode | [MCP](https://opencode.ai/docs/mcp-servers/), [permissions](https://opencode.ai/docs/permissions/) |
| Antigravity CLI | 1.6.1 | Configuration only: add, list and remove. No session, because it needs a login | [MCP](https://antigravity.google/docs/mcp/) |
| Claude Desktop | – | Schema only | [Local servers](https://modelcontextprotocol.io/docs/2026-07-28/develop/connect-local-servers.md) |
| Cursor (Grok Build) | – | Schema only | [MCP](https://docs.grok.com/build/agents-window/mcp.md) |

A **real session** means: the client's own command added the server to an empty home folder. The client started the server and listed its tools. It then listed the runs of a synthetic Fizgig, and the server refused `run_experiment` because execution was off. A second session checked that the approval setting above stops `run_experiment` before it reaches the server. A local stand-in played the model, so this shows that client and server work together, not how well a model picks its tools. Claude Code ran with its tool search turned off.

**Schema only** means that the entry follows the vendor's documentation and the server starts from it, but the client itself was not run.
