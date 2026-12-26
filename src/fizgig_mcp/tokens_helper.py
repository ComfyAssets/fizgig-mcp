"""Trigger word splits for check_trigger_tokens, run by Fizgig's own Python (FIZGIG_PYTHON -I).

Imports nothing from fizgig_mcp. Reads one JSON request on stdin:

    {"source": "<Fizgig src folder>", "family": "krea2", "triggers": ["..."],
     "others": ["..."], "class_word": "woman" or null}

and writes one JSON object on stdout with each word's pieces as text. Errors are fixed codes.
Loads a tokenizer only: no model weights, no GPU, and the MCP sets the Hugging Face offline
switches, so nothing is downloaded.

Fizgig facts (56dfb585, fizgig/families/trigger_check.py): _tokenizer(family) loads what the
family's text encoder tokenizes with, from _SPECS (the bundled Qwen3-VL copy or the cached repo);
_pieces(tok, text) decodes each token; _splits_clean() tells whether the pieces break exactly
between the trigger and the class word. A word is checked mid-caption (after a space) and at a
caption's start, as its own _verdict() does. minimax_image/driver.py uses "minimax"'s tokenizer.
"""

import json
import os
import sys

SHARED = {"minimax_image": "minimax"}


class Failure(Exception):
    """A fixed error code for the MCP; never a message with paths."""


def load(request):
    source, family = request["source"], request["family"]
    triggers, others = request["triggers"], request["others"]
    cls = request["class_word"]
    words = [source, family, *([cls] if cls is not None else [])]
    if not isinstance(triggers, list) or not isinstance(others, list):
        raise Failure("bad_request")
    if not all(isinstance(w, str) and w for w in [*words, *triggers, *others]):
        raise Failure("bad_request")
    return source, SHARED.get(family, family), triggers, others, cls


def word(check, tok, trigger, cls):
    def pieces(text):
        return [p.strip() for p in check._pieces(tok, text)]

    forms = {"exact": trigger}
    for name, form in (("lower", trigger.lower()), ("title", trigger.capitalize())):
        if form not in forms.values():
            forms[name] = form
    joined = whole = None
    if cls:
        joined = pieces(" " + trigger + cls)
        whole = all(
            check._splits_clean(p, trigger, cls)
            for p in (joined, pieces(trigger + cls))
        )
    return {
        "trigger": trigger,
        "pieces": pieces(" " + trigger),
        "start_pieces": pieces(trigger),
        "joined_pieces": joined,
        "class_word_whole": whole,
        "single_token_forms": [
            name for name, form in forms.items() if len(pieces(" " + form)) == 1
        ],
    }


def run(request):
    try:
        source, family, triggers, others, cls = load(request)
    except Failure:
        raise
    except Exception:
        raise Failure("bad_request") from None
    sys.path.insert(0, source)
    try:
        from fizgig.families import trigger_check as check

        supported = check.supported(family)
    except Exception:
        raise Failure("fizgig_import") from None
    if not supported:
        raise Failure("family_unsupported")
    try:
        tok = check._tokenizer(family)
    except Exception:
        raise Failure("tokenizer_missing") from None
    try:
        return {
            "ok": True,
            "words": [word(check, tok, t, cls) for t in triggers],
            "others": [
                {
                    "trigger": o,
                    "pieces": [p.strip() for p in check._pieces(tok, " " + o)],
                }
                for o in others
            ],
        }
    except Exception:
        raise Failure("tokenizer_failed") from None


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Libraries print to stdout; keep the real stdout for the one JSON reply.
    reply = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        payload, status = run(json.loads(sys.stdin.read())), 0
    except Failure as e:
        payload, status = {"ok": False, "error": str(e)}, 2
    except Exception:
        payload, status = {"ok": False, "error": "bad_request"}, 2
    with os.fdopen(reply, "w") as out:
        out.write(json.dumps(payload))
    sys.exit(status)


if __name__ == "__main__":
    main()
