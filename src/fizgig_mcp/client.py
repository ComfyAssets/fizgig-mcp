import hashlib
import json
import os
import re
import threading
from html.parser import HTMLParser

import httpx

RESPONSE_LIMIT = 32 * 1024**2
# The only POST routes this adapter may call. Continuing or queueing training, answering the
# startup question, and saving triggers, presets or prefs are absent on purpose.
WRITE_POSTS = frozenset(
    {
        "profile/run",
        "royale/render",
        "state",
        "studio/load",
        "studio/render",
        "studio/setup_save",
        # Dataset writes (0.19.0): each under its own grant, never while a run trains there.
        "masks/make",
        "prep/run",
        "look/scan",
        "look/move",
        "dupes/scan",
        "dupes/move",
        "captions/save",
        # 0.24.0: pictures out of the training set and back, and AI captions for chosen pictures.
        "captions/remove",
        "captions/restore",
        "captions/ai",
        "captions/unload",
        # Training itself (lifecycle.py): each under its own grant, one request per reviewed plan.
        # Pause, resume and stop carry no run id, so the caller reads the run just before.
        "start",
        "pause",
        "resume",
        "stop",
    }
)
# These compute an answer, change nothing and reply without ok: true.
READ_POSTS = frozenset(
    {"form/state", "plan", "preset", "royale/score", "runs/settings", "dupes/status"}
)
# One route, two forms: apply false is Fizgig's dry run (a read), apply true writes.
DRY_RUN_POSTS = frozenset({"captions/replace", "captions/add"})


def moved(reply):
    return type(reply.get("moved")) is int and isinstance(reply.get("errors"), list)


def plain_name(value):
    """A file name without any folder part."""
    return (
        isinstance(value, str)
        and value not in ("", ".", "..")
        and not re.search(r"[/\\\0]", value)
    )


def name_pairs(value):
    """[[original name, name in removed/], ...], never empty."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(p, list) and len(p) == 2 and all(map(plain_name, p))
            for p in value
        )
    )


def removed(reply):
    return name_pairs(reply.get("moved"))


def restored(reply):
    names = reply.get("restored")
    return isinstance(names, list) and all(map(plain_name, names))


def captioning(reply):
    return type(reply.get("files")) is int and reply["files"] > 0


def names_pictures(payload):
    """captions/ai: Fizgig drops each path outside the folder and, with none left, captions
    the whole folder; its worker reads the paths one a line and strips them."""
    folder, only = payload.get("folder"), payload.get("only")
    return (
        isinstance(folder, str)
        and bool(folder)
        and isinstance(only, list)
        and bool(only)
        and all(
            isinstance(p, str)
            and p == p.strip()
            and len(p.splitlines()) == 1
            and os.path.dirname(os.path.abspath(p)) == os.path.abspath(folder)
            for p in only
        )
        and payload.get("overwrite") is True
        and payload.get("add_line") is False
        and payload.get("first_line") is False
    )


def applied(reply):
    return reply.get("applied") is True and isinstance(reply.get("changes"), list)


def launched(reply):
    """A start or resume that began or waits, or that says why it did nothing."""
    return (
        reply.get("ok") is True
        or reply.get("fetching") is True
        or any(
            isinstance(reply.get(k), list) and reply[k]
            for k in ("problems", "warnings")
        )
    )


def starts_one_run(payload):
    """The form as Fizgig's page sends it, never one that carries an earlier run on. anyway
    skips Fizgig's warnings, so it is either true or absent."""
    values = payload.get("values")
    return (
        {"family", "values", "image_folder"}
        <= set(payload)
        <= {"family", "values", "image_folder", "anyway"}
        and payload.get("anyway", True) is True
        and all(
            isinstance(payload[k], str) and payload[k].strip()
            for k in ("family", "image_folder")
        )
        and isinstance(values, dict)
        and bool(values)
        and not any(
            values.get(k)
            for k in ("RESUME_TRAINING", "FAMILY_FT_CONTINUE", "__continue")
        )
    )


# How each write route acknowledges; any other write answers ok: true (server.py 56dfb585).
SUCCESS = {
    "dupes/scan": lambda r: r.get("stage") in {"scanning", "matching", "done"},
    "look/move": moved,
    "dupes/move": moved,
    "captions/remove": removed,
    "captions/restore": restored,
    "captions/ai": captioning,
    "start": launched,
    "resume": launched,
    # false: no run was there to stop.
    "stop": lambda r: type(r.get("ok")) is bool,
    # false: no caption model was loaded any more.
    "captions/unload": lambda r: type(r.get("ok")) is bool,
    "captions/replace": applied,
    "captions/add": applied,
}


def is_read(route, payload):
    return route in READ_POSTS or (
        route in DRY_RUN_POSTS
        and isinstance(payload, dict)
        and payload.get("apply") is False
    )


def shape_ok(route, payload):
    if route == "state":
        return set(payload) == {"model_values"} and isinstance(
            payload["model_values"], dict
        )
    if route in DRY_RUN_POSTS:
        return type(payload.get("apply")) is bool
    if route == "captions/remove":
        return plain_name(payload.get("name"))
    if route == "captions/restore":
        return name_pairs(payload.get("moved"))
    if route == "captions/ai":
        return names_pictures(payload)
    if route == "start":
        return starts_one_run(payload)
    if route in ("captions/unload", "pause", "resume", "stop"):
        return payload == {}
    if route == "prep/run":
        # replace=true and Face Crop Only rewrite the originals in place.
        return (
            payload.get("replace") is False and payload.get("mode") != "Face Crop Only"
        )
    return True


def check_post(route, payload):
    """Refuse a POST off the allowlist before any request. A state save may carry one model's
    settings only: its other fields change the shared folder or reset every model's subjects."""
    if (
        route not in WRITE_POSTS | READ_POSTS | DRY_RUN_POSTS
        or not isinstance(payload, dict)
        or not shape_ok(route, payload)
    ):
        raise Problem("This Fizgig request is not permitted.")


class Problem(Exception):
    """Safe to show to a client."""


class Uncertain(Problem):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def loopback_origin(name, default):
    """The loopback HTTP origin in an environment variable; any other host is refused."""
    url = os.getenv(name, default).rstrip("/")
    if not re.fullmatch(r"http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]{1,5})?", url):
        raise Problem(f"Use a loopback HTTP origin for {name}.")
    port = re.search(r":([0-9]+)$", url)
    if port and not 1 <= int(port[1]) <= 65535:
        raise Problem(f"{name} port must be between 1 and 65535.")
    return url.replace("localhost", "127.0.0.1")


class Token(HTMLParser):
    value = ""

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "meta" and fields.get("name") == "fizgig-token":
            self.value = fields.get("content")


class Client:
    def __init__(self, transport=None):
        self.url = loopback_origin("FIZGIG_URL", "http://127.0.0.1:8081")
        self.http = httpx.Client(
            base_url=self.url, transport=transport, trust_env=False, timeout=60
        )
        self.session = None
        self._auth_lock = threading.Lock()
        self.sent = threading.local()  # each worker counts its own requests

    def close(self):
        self.http.close()

    @property
    def writes(self) -> int:
        """Changing requests this thread sent, answered or not."""
        return getattr(self.sent, "writes", 0)

    def read(self, path, payload=None, params=None):
        try:
            with self.http.stream(
                "GET" if payload is None else "POST", path, json=payload, params=params
            ) as r:
                data = bytearray()
                for chunk in r.iter_bytes(65536):
                    data.extend(chunk)
                    if len(data) > RESPONSE_LIMIT:
                        raise Uncertain("Fizgig response exceeds 32 MiB.")
                return r.status_code, bytes(data)
        except httpx.HTTPError:
            raise Uncertain(
                f"Connection lost or timed out at {self.url}. Check Fizgig and its port."
            ) from None

    def login(self):
        with self._auth_lock:
            self.start_session()

    def start_session(self):
        """Under the lock. A login that fails leaves no session: with the new page token set,
        the old one would still match an old preview."""
        self.session = None
        session = self.connect(_publish=False)
        self.authenticate()
        self.session = session

    def connect(self, *, _publish=True):
        """Read the page token with one GET."""
        status, body = self.read("/")
        token = Token()
        token.feed(body.decode(errors="replace"))
        if status != 200 or not token.value:
            raise Problem("Missing Fizgig token. Check FIZGIG_URL.")
        self.http.headers["X-Fizgig-Token"] = token.value
        session = digest(token.value)
        if _publish:
            self.session = session
        return session

    def authenticate(self):
        """Send the password, when one is set, with one POST that starts a session."""
        if pwd := os.getenv("FIZGIG_PASSWORD"):
            if self.read("/api/login", {"password": pwd})[0] != 200:
                self.session = None
                raise Problem("Login failed. Check FIZGIG_PASSWORD.")

    def request(
        self, route: str, payload: dict | None = None, *, reauth=True, **params
    ) -> dict | bytes:
        """Call /api/<route>. reauth=False makes a GET on the current session only:
        no login, no retry and no session reset on 401/403. Without a session it
        raises Problem before any request."""
        if payload is not None:
            check_post(route, payload)
        if not self.session:
            if not reauth:
                raise Problem("No Fizgig session.")
            with self._auth_lock:
                if not self.session:
                    self.start_session()
        if payload is not None and not is_read(route, payload):
            self.sent.writes = self.writes + 1
        code, data = self.read("/api/" + route, payload, params)
        if code in (401, 403) and payload is None and reauth:
            self.login()
            code, data = self.read("/api/" + route, None, params)
        if code in (401, 403):
            if reauth:
                self.session = None
            raise Problem(
                "Authentication required. Set FIZGIG_PASSWORD locally and restart MCP."
            )
        if code >= 500:
            raise Uncertain(f"Fizgig error {code} on {route}. Check the UI.")
        if code != 200:
            raise Problem(f"Fizgig rejected {route} (HTTP {code}). Check the UI.")
        if route in ("studio/image", "royale/image"):
            return data
        try:
            result = json.loads(data)
        except (ValueError, RecursionError):
            raise Uncertain(f"Invalid response from {route}.") from None
        if not isinstance(result, dict):
            raise Uncertain(f"Unexpected response from {route}.")
        if result.get("error") and not route.endswith("/status") and route != "run":
            raise Problem(f"Fizgig reported an error on {route}. Check the UI.")
        if route == "studio/setup_save" and result.get("exists"):
            raise Problem("Setup name already exists. Nothing written.")
        if payload is not None and not is_read(route, payload):
            acknowledged = SUCCESS.get(route, lambda r: r.get("ok") is True)
            if not acknowledged(result):
                raise Uncertain("Launch acknowledgement missing.")
        return result
