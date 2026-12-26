# Use Fizgig on another machine

Status: tested with a fake SSH client and a fake Fizgig. It has not been run against a real GPU host or a real RunPod Pod. Sources were read on 2026-12-24.

**Recommendation: run `fizgig-mcp` on the GPU host, next to Fizgig, and let the client start it over SSH.** The client's command is `ssh`. MCP messages travel over the SSH session's stdin and stdout. The adapter needs no new code path or port, and it still reads checkpoints, photos and captions as local files. The local setup in the [README](../README.md#quick-start) stays the default.

```text
your computer                          GPU host
MCP client ── ssh (stdin/stdout) ──▶ fizgig-mcp ──▶ Fizgig  127.0.0.1:8081
                                        │        └─▶ ComfyUI 127.0.0.1:8188 (optional)
                                        └─ settings, state, checkpoints, datasets
```

## Why SSH and not HTTP

| | stdio over SSH | Streamable HTTP behind a tunnel |
|---|---|---|
| Listener | None beyond the host's SSH server | A new HTTP endpoint, plus the tunnel |
| Authentication | SSH host key and user key | To be built. The MCP authorization specification covers HTTP only and tells stdio servers not to follow it [1] |
| Extra duties | Keep stdout for MCP messages, as today [2] | Validate `Origin`, bind to loopback, authenticate every connection [3] |
| After a drop | Start the command again and read the saved record | The same. The 2026-07-28 revision removed sessions and resumable streams, and treats a closed response stream as cancellation [3] |
| RunPod | Needs SSH over exposed TCP | The HTTP proxy is publicly reachable and ends connections after 100 seconds [4] |
| Code here | None for the transport | Server, authentication, configuration and their tests |

HTTP would make sense for several users or for clients that cannot start a process. Neither applies here.

## Set up a private GPU host

1. On the GPU host, [install the adapter](install.md) with `uv tool install` or pipx, create the per-user settings file described there, and run `fizgig-mcp doctor`. `FIZGIG_URL` stays a loopback address. `FIZGIG_ENABLE` starts empty.
2. On your computer, connect once by hand with `ssh gpu-host`. Compare the host key fingerprint with one you got from the host itself, then accept it. Put the address, port, user and key in `~/.ssh/config` under the name `gpu-host`.
3. Check the whole chain with `ssh gpu-host '~/.local/bin/fizgig-mcp doctor'`.
4. Add this to the client. Other clients take the same command and arguments.

```json
{
  "mcpServers": {
    "fizgig-gpu": {
      "command": "ssh",
      "args": [
        "-T",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ClearAllForwardings=yes",
        "-o", "ForwardAgent=no",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=3",
        "gpu-host",
        "exec ~/.local/bin/fizgig-mcp"
      ]
    }
  }
}
```

`-T` asks for no terminal, which would alter the message stream. `BatchMode` fails instead of waiting for a password nobody can type. The two `ServerAlive` options end a dead connection after about 45 seconds [5]. The full path is there because a non-interactive SSH command often has a shorter `PATH`. `command -v fizgig-mcp` on the host shows the right one. From a checkout, use `cd /path/to/fizgig-mcp && exec ~/.local/bin/uv run --locked fizgig-mcp`.

Two settings on the host are worth adding:

* `ClientAliveInterval 15` in `sshd_config`. By default the SSH server sends no such check [5], so a vanished client can leave the old adapter running, and holding the experiment lock, for much longer.
* A separate key for the client, limited in `authorized_keys` with `restrict,command="exec ~/.local/bin/fizgig-mcp"`. That key can start the adapter and nothing else, so give it its own alias in `~/.ssh/config`, for example `gpu-host-mcp` with that `IdentityFile` and `IdentitiesOnly yes`, and use the alias only in the client entry above. Keep `gpu-host` and your normal key for the other commands on this page: with the limited key, `doctor` and `true` would start the adapter and wait, and the tunnel would be refused.

If the client reports invalid JSON, the host's shell startup files print something for non-interactive sessions. `ssh -T gpu-host true` must print nothing.

## RunPod

The setup is the same, with these differences. Creating, starting or resizing a Pod costs money and is always the user's own decision; no tool here does it.

* Use **SSH over exposed TCP**: a Pod with a public IP, `22/tcp` exposed and an SSH daemon running [6]. The basic `ssh.runpod.io` connection carries an interactive shell only [7], so do not expect it to run this command. Exposing `22/tcp` makes that SSH server reachable from the internet. Use keys only and skip RunPod's password script.
* Do not add Fizgig, ComfyUI or the adapter to the Pod's HTTP or TCP ports. Exposed ports are public [4].
* The external port changes whenever the Pod resets, and on Community Cloud the IP address may change too [4]. Update `~/.ssh/config`, not the client. A rebuilt container may also have a new host key. Check it through the RunPod console before accepting it, and do not turn off host key checking.
* Only `/workspace` survives a stop [8]. Keep the installation, the settings file and `FIZGIG_STATE` there, and name them in the command, for example `exec /workspace/fizmcp/bin/fizgig-mcp --config /workspace/fizmcp/config.env`. If you use a limited key, put the same command in its `command=`, because the forced one replaces what the client sends. The state holds the record of what was already launched.
* Prefer a volume disk over a network volume for `FIZGIG_STATE`. It holds a SQLite database and a file lock, and RunPod warns that simultaneous writers to a network volume can corrupt data [9]. Never let two Pods share one state folder.

## Rules

**Paths.** There is no path mapping. Every path in the settings is a path on the GPU host, and the client receives handles instead of paths. The adapter and Fizgig must see the same files under the same names, so run both in the same container or on the same host. The shared-path checks are unchanged.

**Consent before a transfer.** The adapter has no upload or download tool. What crosses the link is tool replies: names, settings, scores, prompts, captions when asked for, and PNG previews when a tool is called with previews on. The client passes those on to its model provider, exactly as in a local setup. Copying a checkpoint, dataset or photo to or from the host is a separate step outside the adapter. An assistant must first name the files, their size, the direction and the destination, and get a yes for that transfer. Agreeing to use a remote host is not that yes.

**Authentication.** SSH authenticates the machine and the user. The Fizgig password stays in the settings file on the GPU host. Do not put it in the client configuration, on the `ssh` command line or in `SendEnv`. Execution grants belong in that file too.

The SSH server must not accept `FIZGIG_*` variables from the client. Environment variables take priority over the settings file, so an accepted `FIZGIG_ENABLE` would replace the host's grants, even with a limited key. OpenSSH accepts none unless `AcceptEnv` names them [5]. Check on the host, with the login the client uses:

```sh
sudo sshd -T -C user=YOUR_LOGIN,host=localhost,addr=127.0.0.1 | grep -i '^acceptenv'
```

This only prints the settings in force. No output means nothing is accepted. No pattern shown may match a name starting with `FIZGIG_`; `*` and `FIZGIG_*` both do. If `sshd_config` has `Match` rules by address or host, put the client's own in `-C`.

**Redaction.** Unchanged: replies carry handles, not paths, and unexpected errors are reduced to a general message. Many clients keep a server's stderr in a log, and `ssh` adds the host name and address there, so treat those logs as private.

**Cancellation.** Cancelling a tool call, or closing the client, does not cancel work Fizgig has accepted. The adapter stops nothing by itself: a training run can be paused or stopped with its own approved plan, any other job only in Fizgig. If Fizgig is set to stop a RunPod or Vast.ai host when its runs are done, a run that finishes with an empty queue also stops that host about two minutes later, and this adapter with it.

**What stays loopback-only.** Fizgig, ComfyUI and the review pages. `FIZGIG_URL` and `FIZGIG_COMFY_URL` still refuse any other address, so do not point a local adapter at a tunnelled remote Fizgig: the address would pass, but the files would be missing. To look at the Fizgig page yourself, open your own `ssh -L 8081:127.0.0.1:8081 gpu-host` in a terminal. Do not use the dashboard's `--host 0.0.0.0` on a rented host.

## Disconnect and reconnect

The adapter exits when its SSH session ends. Fizgig keeps running, and so do the records on the host.

| Situation | What happens |
|---|---|
| The link drops during a read or a preview | Nothing was started. Ask again. |
| The link drops after `run_experiment`, before the reply | To see only what happened, call `list_experiments` or `get_experiment`: neither launches anything. Calling `run_experiment` again with the **same** `plan_id` is a request to launch if nothing was sent yet. The record is saved before anything is sent to Fizgig, so a plan with a record is not launched again, with one exception: a `busy` record means nothing was sent, and the plan can still launch. So can a plan with no record. |
| The link drops while an experiment runs | The adapter stops following it. Finished pairs are kept, the state becomes `unknown`, and it is never resumed or resubmitted. Fizgig may still finish the render it was given. Check Fizgig before planning again. |
| You reconnect before the host has noticed the drop | The old session still owns the experiment. The new one reports `running`, answers `busy` to other launches (their plans stay unused), and reads the result when it completes. If the old session ends first, the state becomes `unknown` at the next `get_experiment`. |
| A handle from before the drop | Checkpoint, pair and experiment handles still work. Plans work until they expire (15 minutes) and are refused if Fizgig restarted or a file or setting changed. |
| A handle from another host, or after the state was lost | `Unknown handle`. Nothing runs. |

This is at most one submission, not exactly one: after a drop at the wrong moment a plan may be recorded but never have reached Fizgig. That is why the state says `unknown`.

A long sweep therefore depends on the link staying up. Keep the client computer awake, or split the sweep into smaller plans.

Claude Code marks a stdio server that exits as failed in an interactive session. Reconnect it from `/mcp` [10].

## Version mismatch

* **Client and adapter.** They agree on an MCP protocol version when they connect. Asked for a version it does not know, the adapter answers with the newest it supports, and the client decides whether to continue [11]. This adapter uses the MCP SDK below version 2, which speaks revisions up to 2025-11-25.
* **Adapter on the host.** The version that runs is the one installed on the host, and it is reported as `serverInfo.version` and by `fizgig-mcp --version`. Upgrade it there, then reconnect. A plan previewed by another version is refused if anything it was bound to differs, or if it cannot be read.
* **Adapter and Fizgig.** A Fizgig revision other than the supported one adds `upstream_warning` to every preview, as in a local setup.

## What the tests cover

[tests/test_remote_stdio.py](../tests/test_remote_stdio.py) runs the exact command above through a fake `ssh`, with the real `fizgig-mcp` process and a fake Fizgig on loopback. It covers a lost reply, a drop before and after submission, two sessions submitting one plan, a half-open session, cancellation, stale handles, version mismatch, and that the adapter opens no port. The fake SSH server passes on no client variables, which assumes the `AcceptEnv` rule above. Real SSH behaviour, network timing and RunPod itself are untested.

## Sources

Read on 2026-12-24.

1. MCP authorization, 2025-11-25: <https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization>
2. MCP stdio transport, 2026-07-28: <https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio>
3. MCP Streamable HTTP transport, 2026-07-28: <https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http>
4. RunPod, expose ports: <https://docs.runpod.io/pods/configuration/expose-ports>
5. OpenSSH manual pages `ssh_config(5)` and `sshd_config(5)`, OpenSSH 10.6: <https://man.openbsd.org/ssh_config>, <https://man.openbsd.org/sshd_config>
6. RunPod, connect to a Pod with SSH: <https://docs.runpod.io/pods/configuration/use-ssh>
7. RunPod, migrate from Vast.ai (proxied and direct SSH): <https://docs.runpod.io/migrate/vast-ai>
8. RunPod, storage options: <https://docs.runpod.io/pods/storage/types>
9. RunPod, network volumes: <https://docs.runpod.io/storage/network-volumes>
10. Claude Code, MCP: <https://code.claude.com/docs/en/mcp>
11. MCP lifecycle, 2025-11-25: <https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle>
