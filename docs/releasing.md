# Releasing

Versions are tags in this repository. Nothing is on PyPI or in the MCP Registry. This is the checklist for a version, and for a first PyPI release.

## What needs a maintainer's approval

Each of these is a separate yes. A passing checklist is not one.

- a tag or a GitHub release
- removing the `Private :: Do Not Upload` classifier
- an upload to PyPI or TestPyPI
- an entry in the MCP Registry
- a merge to `main`

## Every version

1. Choose the version. Before 1.0, new tools or changed inputs raise the minor version and fixes raise the patch version.
2. Set it in `pyproject.toml`, in both places in `server.json`, and run `uv lock`. In `CHANGELOG.md`, turn `[Unreleased]` into `[X.Y.Z] - YYYY-MM-DD` and start an empty `[Unreleased]` above it. `tests/test_release_files.py` fails until they agree.
3. Update the [verification table](reference.md#verification). Say what was live, replayed, offline and untested. Keep names, trigger words, paths and scores of real people out.
4. Run the checks CI runs:

   ```sh
   uv sync --locked
   uv run ruff check . && uv run ruff format --check .
   uv run python scripts/run_tests.py
   uv run python scripts/check_package.py
   ```

5. Audit the archives for private words. CI cannot do this, because the words must not be written down in the repository:

   ```sh
   uv build --out-dir dist
   uv run python scripts/audit_package.py --deny NAME --deny TRIGGER dist/*
   ```

6. Open the pull request to `main`. Linux, macOS and Windows must pass. To run all three on another branch, start the CI workflow by hand; this works once the workflow is on `main`.
7. Put the new version in the install commands of the README, `docs/install.md` and `docs/package-readme.md` before the merge. After it, tag the merged commit `vX.Y.Z`. Then install that tag as the [installation guide](install.md) describes, run `fizgig-mcp doctor`, reconnect a client and list the runs.

CI has no secrets and no publishing step. Its actions are pinned by commit. To update one, look up the commit of the new release and change the comment beside it too.

## Roll back

- **A user:** install the earlier version or wheel over the current one, as in [Upgrade, roll back, remove](install.md#upgrade-roll-back-remove). Settings and experiments stay. Copy the state folder first if it matters.
- **`main`:** revert the merge in a new pull request. Do not rewrite history.
- **PyPI:** a file can be yanked but never replaced. Yank it, fix the fault and release a higher version.
- **MCP Registry:** published metadata cannot be changed, and deleting only hides it. Publish a corrected higher version.

## First PyPI release

Installing from the repository does not depend on any of this.

1. Check that the name `fizgig-mcp` is still free on PyPI, and register it with a trusted publisher so that no token is stored. Remove the classifier `Private :: Do Not Upload` and its check in `tests/test_release_files.py`; keep the license checks there.
2. Add publishing as its own workflow, started by hand and guarded by an environment that needs a maintainer's approval. Try TestPyPI first.
3. Update the README, the installation guide and `docs/package-readme.md`, which say that no PyPI package exists.

### MCP Registry

[server.json](../server.json) is a draft. The tests check it offline against the [official schema of 2025-12-11](https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json), kept unchanged in `tests/schemas/`. A valid draft does not mean the registry would accept it.

- **Order:** the public PyPI release comes first. The registry accepts only packages that anyone can install.
- **Name:** `io.github.ComfyAssets/fizgig-mcp`, with the capitals GitHub uses for the organisation. The registry compares them exactly.
- **Proof of ownership:** the package description on PyPI must hold the line `mcp-name: io.github.ComfyAssets/fizgig-mcp`. It is a comment in `docs/package-readme.md`, and a test keeps it there.
- **Who can publish:** an owner of the ComfyAssets organisation. The interactive `mcp-publisher login github` could not publish for an organisation when this was checked in December 2026. Use GitHub Actions with OIDC, or a token with `read:org`.
- The registry is a preview. Read its [documentation](https://github.com/modelcontextprotocol/registry) again before publishing, and replace the schema copy if a newer one is required.
