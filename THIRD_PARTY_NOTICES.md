# Third-party notices

Fizgig MCP is under the [MIT License](LICENSE), except for the parts below.

## Fizgig

Copyright 2026 Peter Neill. Licensed under the [Apache License, Version 2.0](LICENSES/Apache-2.0.txt).
Source: <https://github.com/shootthesound/Fizgig>, revision 56dfb585, `src/fizgig/web/captions.py`.

These parts are adapted from it, so that a caption change can be predicted exactly:

- `read_text` and `added` in `src/fizgig_mcp/dataset_captions.py`
- `do_captions_add` in `tests/dataset_fake.py` (in the repository only)

Changes: the functions take bytes and text instead of files, and were restructured and reformatted.
