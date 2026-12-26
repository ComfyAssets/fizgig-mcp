"""check_trigger_tokens: how a family's text encoder reads a trigger word.

tokens_helper.py runs under FIZGIG_PYTHON (Fizgig's venv interpreter) with -I, on the CPU and
offline, and loads the tokenizer Fizgig itself uses for the family; the rules live here.
Fizgig's own advice (families/trigger_check.py): a made-up word in two or three pieces, keeping
the class word whole, sharing no piece or first letter with another subject's word.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Annotated

from pydantic import Field

from .catalog import Family
from .client import Problem
from .face_scoring import fizgig_source, helper_env, helper_python
from .jobs import check

HELPER = Path(__file__).with_name("tokens_helper.py")
TIMEOUT = 120  # seconds: a cold transformers import and one tokenizer
MANY_TOKENS = 5
WORD_LETTERS = 4  # an all-letter piece this long reads as a word of its own
CLASS_WORDS = frozenset(
    "woman man girl boy lady guy person child kid baby teenager dog cat puppy kitten "
    "horse".split()
)  # families/multi_person.py CLASS_WORDS

Word = Annotated[str, Field(pattern=r"^[^\s,\x00-\x1f]{1,64}$")]
ClassWord = Annotated[str, Field(pattern=r"^[A-Za-z]{1,32}$")]

HELPER_ERRORS = {
    "bad_request": "The tokenizer helper rejected the request.",
    "fizgig_import": "The tokenizer helper could not load Fizgig's trigger checker from "
    "FIZGIG_PYTHON.",
    "family_unsupported": "Fizgig has no trigger tokenizer for this family, so its split "
    "is unknown.",
    "tokenizer_missing": "This family's tokenizer is not on this computer yet. Fizgig "
    "fetches it the first time the family's text encoder is used.",
    "tokenizer_failed": "This family's tokenizer could not split these words.",
}

PROBLEMS = {
    "class_word": "It is a class word: the model already knows it.",
    "existing_token": "It is one token the text encoder already knows, so it may carry a "
    "meaning of its own.",
    "existing_token_case": "Written in another case it is one known token.",
    "breaks_class": "Joined to the class word, the split does not fall between the two, "
    "so the class word is no longer read whole.",
    "shares_piece": "It shares a piece with another subject's word, so they can blend.",
    "same_first_letter": "It starts with the same letter as another subject's word, so "
    "they can blend.",
    "many_tokens": f"It takes {MANY_TOKENS} tokens or more. Two or three is Fizgig's "
    "advice.",
    "known_word_inside": f"One of its pieces is {WORD_LETTERS} letters or longer and may "
    "carry a meaning of its own.",
}
AVOID = frozenset(
    {
        "class_word",
        "existing_token",
        "breaks_class",
        "shares_piece",
        "same_first_letter",
    }
)
VERDICTS = ("good", "caution", "avoid")


def assess(row, others):
    """One candidate's problems and verdict from the helper's row."""
    trigger, pieces = row["trigger"], row["pieces"]
    forms = row["single_token_forms"]
    rivals = [o for o in others if o["trigger"].lower() != trigger.lower()]
    mine = {p.lower() for p in pieces if len(p) > 1}
    shared = sorted(
        mine & {p.lower() for o in rivals for p in o["pieces"] if len(p) > 1}
    )
    found = dict(
        class_word=trigger.lower() in CLASS_WORDS,
        existing_token="exact" in forms,
        existing_token_case="exact" not in forms and bool(forms),
        breaks_class=row["class_word_whole"] is False,
        shares_piece=bool(shared),
        same_first_letter=any(
            o["trigger"][:1].lower() == trigger[:1].lower() for o in rivals
        ),
        many_tokens=len(pieces) >= MANY_TOKENS,
        known_word_inside=len(pieces) > 1
        and any(p.isalpha() and len(p) >= WORD_LETTERS for p in pieces),
    )
    problems = [k for k in PROBLEMS if found[k]]
    return dict(
        trigger=trigger,
        verdict="avoid" if AVOID & set(problems) else "caution" if problems else "good",
        token_count=len(pieces),
        tokens=pieces,
        tokens_at_caption_start=row["start_pieces"],
        joined_tokens=row["joined_pieces"],
        class_word_whole=row["class_word_whole"],
        shared_pieces=shared,
        problems=problems,
    )


def rank(candidates):
    """Best first: verdict, fewer problems, then closest to Fizgig's two or three tokens."""

    def key(c):
        n = c["token_count"]
        return (
            VERDICTS.index(c["verdict"]),
            len(c["problems"]),
            max(2 - n, n - 3, 0),
        )

    return [c["trigger"] for c in sorted(candidates, key=key)]


def text_list(value):
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise ValueError
    return value


def parse_reply(code, stdout, request):
    try:
        reply = json.loads(stdout)
        if not isinstance(reply, dict):
            raise ValueError
    except ValueError:
        raise Problem(
            f"The tokenizer helper failed (exit {code}) without a readable reply."
        ) from None
    if not reply.get("ok"):
        raise Problem(
            HELPER_ERRORS.get(
                str(reply.get("error")), f"The tokenizer helper failed (exit {code})."
            )
        )
    try:
        words, others = reply["words"], reply["others"]
        if (
            code != 0
            or [w["trigger"] for w in words] != request["triggers"]
            or [o["trigger"] for o in others] != request["others"]
        ):
            raise ValueError
        for w in words:
            text_list(w["start_pieces"])
            text_list(w["single_token_forms"])
            if not text_list(w["pieces"]) or w["class_word_whole"] not in (
                None,
                True,
                False,
            ):
                raise ValueError
            if w["joined_pieces"] is not None:
                text_list(w["joined_pieces"])
        for o in others:
            text_list(o["pieces"])
    except (KeyError, TypeError, ValueError):
        raise Problem("The tokenizer helper's reply was malformed.") from None
    return words, others


def run_helper(request):
    python = helper_python("Tokenizer checks are")
    request = dict(request, source=str(fizgig_source(python)))
    hub = {k: os.environ[k] for k in ("HF_HOME", "HF_HUB_CACHE") if k in os.environ}
    env = helper_env() | hub | dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        done = subprocess.run(
            [str(python), "-I", str(HELPER)],
            input=json.dumps(request),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
            env=env,
            cwd=request["source"],
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise Problem(
            f"The tokenizer check took longer than {TIMEOUT} s and was stopped."
        ) from None
    except OSError:
        raise Problem("FIZGIG_PYTHON could not be started.") from None
    return parse_reply(done.returncode, done.stdout, request)


class TriggerTokens:
    """Workbench mixin: trigger words against Fizgig's tokenizers (read-only)."""

    def check_trigger_tokens(
        self,
        triggers: Annotated[list[Word], Field(min_length=1, max_length=12)],
        family: Family | None = None,
        class_word: ClassWord | None = None,
        others: Annotated[list[Word], Field(max_length=8)] | None = None,
    ):
        """How a model family's text encoder reads proposed trigger words, compared: each word's tokens as text (mid-caption and at a caption's start), the token count, whether it collides with an existing token or a class word, whether it stays separate from class_word when Fizgig joins them (LoRA Isolation), and pieces or first letters shared with other subjects' words (others). verdict is good, caution or avoid; ranking lists the best first. family is a Fizgig family key such as krea2 or moss_image, default the current model. Loads only the tokenizer, on the CPU and offline, through FIZGIG_PYTHON. Read-only. This says how a word splits, not how well it trains."""
        check(
            len(set(triggers)) == len(triggers),
            "Give each candidate trigger word once.",
        )
        family = family or self.api("state").get("family")
        check(
            isinstance(family, str) and family,
            "Fizgig reports no current model. Give a family.",
        )
        request = dict(
            family=family,
            triggers=triggers,
            others=others or [],
            class_word=class_word.lower() if class_word else None,
        )
        words, rivals = run_helper(request)
        candidates = [assess(w, rivals) for w in words]
        named = {p for c in candidates for p in c["problems"]}
        return dict(
            family=family,
            class_word=request["class_word"],
            candidates=candidates,
            ranking=rank(candidates),
            problem_meanings={k: v for k, v in PROBLEMS.items() if k in named},
        )
