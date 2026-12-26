import time
from typing import Annotated

from pydantic import AfterValidator, Field

from .client import Problem, Uncertain

# What JavaScript's String.prototype.trim() and Number() strip: WhiteSpace and LineTerminator.
JS_SPACE = "\t\n\v\f\r \u00a0\u1680\u2028\u2029\u202f\u205f\u3000\ufeff" + "".join(
    map(chr, range(0x2000, 0x200B))
)


def js_trim(text):
    return text.strip(JS_SPACE)


def trimmed(text):
    # The Studio page trims its prompt before rendering, so an untrimmed prompt is not one the UI can send.
    if text != js_trim(text):
        raise ValueError("Remove leading or trailing whitespace from the prompt.")
    return text


Prompt = Annotated[
    str,
    Field(min_length=1, max_length=2048, pattern=r"\S"),
    AfterValidator(trimmed),
]
# Studio treats seed 0 as "roll a random seed".
Seed = Annotated[int, Field(ge=1, le=4294967295)]
Dimension = Annotated[int, Field(ge=256, le=1536, multiple_of=64)]


def check(condition, message):
    if not condition:
        raise Problem(message)


def poll():
    end = time.monotonic() + 7200
    delay = 0.25
    while time.monotonic() < end:
        yield
        time.sleep(delay)
        delay = min(3, delay * 1.5)
    raise Uncertain("Polling deadline reached. Check Fizgig.")
