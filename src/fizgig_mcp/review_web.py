"""Common short-lived HTTP session and asset transport for private review pages."""

import hmac
import io
import ipaddress
import json
import os
import secrets
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from urllib.parse import urlsplit

from .review_files import Conflict, Invalid, Malformed, ReviewError

LIMIT_BODY = 16 * 1024
CLIENT_TIMEOUT = 10  # seconds a read or a response may stand still
TRANSFER_TIMEOUT = 600  # seconds one whole response may take
CHUNK = 64 * 1024
MAX_HANDLERS = 32
QUIET = (TimeoutError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def assets(name):
    return {
        "": (name + ".html", "text/html; charset=utf-8"),
        "app.js": (name + ".js", "text/javascript; charset=utf-8"),
        "app.css": (name + ".css", "text/css; charset=utf-8"),
        "review.js": ("review.js", "text/javascript; charset=utf-8"),
        "review.css": ("review.css", "text/css; charset=utf-8"),
    }


CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
HEADERS = {
    "Cache-Control": "no-store, private",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": CSP,
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
}


def encode(value):
    """JSON that stays inert even if a client mis-sniffs it as HTML."""
    text = json.dumps(value, allow_nan=False, ensure_ascii=False)
    for c, esc in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e")):
        text = text.replace(c, esc)
    return text.encode()


def no_constants(name):
    raise ValueError(name)


class Incoming(io.RawIOBase):
    """The bytes of one request. idle limits each wait; the whole request, headers and body, gets
    twice that, so a steady trickle cannot keep one of the server's few places."""

    def __init__(self, sock, idle):
        self.sock, self.idle = sock, idle
        self.end = time.monotonic() + 2 * idle

    def readable(self):
        return True

    def readinto(self, buffer):
        left = self.end - time.monotonic()
        if left <= 0:
            raise TimeoutError
        self.sock.settimeout(min(self.idle, left))
        try:
            return self.sock.recv_into(buffer)
        finally:
            self.sock.settimeout(self.idle)


class Handler(BaseHTTPRequestHandler):
    """Subclass with an asset map and a full-match pattern for opaque image IDs."""

    static = {}
    image_route = None
    writable = True

    def setup(self):
        self.timeout = self.server.client_timeout
        super().setup()
        self.rfile.close()
        self.rfile = io.BufferedReader(Incoming(self.connection, self.timeout))

    def handle(self):
        try:
            super().handle()
        except QUIET:
            self.close_connection = True

    def log_message(self, *args):
        pass

    def send_response(self, code, message=None):
        """No Server header: the page should not fingerprint itself to LAN probes."""
        self.log_request(code)
        self.send_response_only(code, message)
        self.send_header("Date", self.date_time_string())

    def send_error(self, code, message=None, explain=None):
        """Unknown methods and unparsable requests look absent, with every security header."""
        self.fail(404, "Not found")

    def send(self, status, body, mime="application/json"):
        if self.request_version == "HTTP/0.9":
            self.request_version = "HTTP/1.0"  # a status line and headers, even then
        if not isinstance(body, bytes):
            body = encode(body)
        self.send_response(status)
        self.send_header("Content-Type", mime)
        for k, v in HEADERS.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.write_body(body)

    def write_body(self, body):
        """With send(), so the timeout starts again after every part the system accepted;
        sendall() would make it a limit on a whole chunk. A very slow reader can still be dropped:
        the system may accept nothing more until much of its own buffer is read."""
        end = time.monotonic() + self.server.transfer_timeout
        rest = memoryview(body)
        while rest:
            if time.monotonic() >= end:
                raise TimeoutError
            sent = self.connection.send(rest[:CHUNK])
            if sent <= 0:
                raise BrokenPipeError
            rest = rest[sent:]

    def fail(self, status, message):
        self.close_connection = True
        self.send(status, dict(error=message))

    def route(self):
        """The part after the secret prefix, or None for anything that must look absent."""
        srv = self.server
        if self.request_version == "HTTP/0.9":
            return None  # no browser speaks it; it only ever gets a 404
        if time.monotonic() >= srv.deadline:
            return None
        host = self.headers.get("Host")
        if srv.allowed_hosts is not None and (
            host is None or host.lower() not in srv.allowed_hosts
        ):
            return None
        try:
            path = urlsplit(self.path).path
        except ValueError:
            return None
        parts = path.split("/", 2)
        if len(parts) != 3 or parts[0]:
            return None
        if not hmac.compare_digest(parts[1].encode(), srv.token.encode()):
            return None
        return parts[2]

    def resource(self, route):
        if route == "data":
            return "application/json", dict(
                self.server.review.data(), csrf=self.server.csrf
            )
        if self.image_route and (m := self.image_route.fullmatch(route)):
            return self.server.review.image(m.group(1))
        raise KeyError

    def do_GET(self):
        route = self.route()
        if route is None:
            return self.fail(404, "Not found")
        try:
            if route in self.static:
                name, mime = self.static[route]
                body = Path(__file__).with_name(name).read_bytes()
            else:
                mime, body = self.resource(route)
        except KeyError:
            return self.fail(404, "Not found")
        except (ReviewError, OSError, ValueError):
            return self.fail(500, "The review files could not be read.")
        # Outside the try: an interrupted download must not be followed by a second response.
        self.send(200, body, mime)

    def do_POST(self):
        route = self.route()
        if not self.writable:
            return self.fail(501 if route is not None else 404, "Unavailable")
        if route != "save":
            return self.fail(404, "Not found")
        host = self.headers.get("Host") or ""
        origin = self.headers.get("Origin") or ""
        if not host or origin.lower() != f"http://{host.lower()}":
            return self.fail(403, "Cross-origin request refused.")
        mime = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if mime != "application/json":
            return self.fail(415, "Send JSON.")
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            return self.fail(411, "Content-Length required.")
        if length < 0:
            return self.fail(400, "Bad request.")
        if length > LIMIT_BODY:
            return self.fail(413, "Request too large.")
        raw = self.rfile.read(length)
        if len(raw) < length:
            return self.fail(400, "Malformed JSON.")
        try:
            body = json.loads(raw, parse_constant=no_constants)
        except (ValueError, RecursionError):
            return self.fail(400, "Malformed JSON.")
        if not isinstance(body, dict):
            return self.fail(400, "Malformed JSON.")
        token = body.pop("csrf", None)
        if not isinstance(token, str) or not hmac.compare_digest(
            token.encode(errors="replace"), self.server.csrf.encode()
        ):
            return self.fail(403, "Reload the page and try again.")
        if time.monotonic() >= self.server.deadline:
            return self.fail(404, "Not found")
        self.save(body)

    def save(self, body):
        try:
            result = self.server.review.apply(body)
        except Conflict:
            return self.fail(
                409, "Saved from another tab or device. Reload to continue."
            )
        except Malformed as e:
            return self.fail(400, str(e))
        except Invalid as e:
            return self.fail(422, str(e))
        except (ReviewError, OSError):
            return self.fail(500, "Save status unknown. Refresh before continuing.")
        # Outside the try: a lost connection must not turn a finished save into an error.
        self.send(200, result)


class Server(ThreadingHTTPServer):
    """Bounded: at most `slots` handlers at once; an excess connection is closed unanswered."""

    daemon_threads = True
    # On Windows this option would let a second server take a port that is in use.
    allow_reuse_address = os.name == "posix"

    def server_bind(self):
        """Without HTTPServer's reverse lookup of the bound address, whose result nothing here
        uses and which may take seconds."""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        with self._done:
            self._active += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._done:
                self._active -= 1
                self._done.notify_all()
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._done:
                self._active -= 1
                self._done.notify_all()
            self.slots.release()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], QUIET):
            print("Review request failed.", file=sys.stderr, flush=True)


class Server6(Server):
    address_family = socket.AF_INET6


def netloc(host, port):
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def allowed_hosts(host, port):
    """Host header values a browser sends for this address (it drops the default port)."""
    found = {netloc(host, port)}
    if port == 80:
        found.add(f"[{host}]" if ":" in host else host)
    return found


def bind_host(host):
    """The address to bind, print and expect in Host headers: IPs in canonical (RFC 5952) form.

    ValueError for an empty or unspecified (wildcard) address in any spelling.
    """
    host = host.strip().removeprefix("[").removesuffix("]")
    if not host:
        raise ValueError("Bind an explicit address, not a wildcard.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host.lower()  # a host name; the bound address is checked after binding
    if address.is_unspecified:
        raise ValueError("Bind an explicit address, not a wildcard.")
    return address.compressed


def make_server(review, host, port, minutes, handler):
    if handler.writable:
        host = bind_host(host)
    else:
        host = host.strip().removeprefix("[").removesuffix("]")
    srv = (Server6 if ":" in host else Server)((host, port), handler)
    if (
        handler.writable
        and ipaddress.ip_address(srv.server_address[0].split("%")[0]).is_unspecified
    ):
        srv.server_close()  # a name or alias such as "0" that resolved to a wildcard
        raise ValueError("Bind an explicit address, not a wildcard.")
    srv.host = host
    srv.review = review
    srv.token = secrets.token_urlsafe(24)
    srv.csrf = secrets.token_urlsafe(32)
    srv.prefix = f"/{srv.token}/"
    srv.deadline = time.monotonic() + minutes * 60
    srv.allowed_hosts = (
        allowed_hosts(host, srv.server_port) if handler.writable else None
    )
    srv.client_timeout = CLIENT_TIMEOUT
    srv.transfer_timeout = TRANSFER_TIMEOUT
    srv.slots = threading.BoundedSemaphore(MAX_HANDLERS)
    srv._active = 0
    srv._done = threading.Condition()
    srv.timeout = 0.5
    return srv


def serve(srv):
    """Answer requests until the link expires, then let in-flight saves finish and stop."""
    while time.monotonic() < srv.deadline:
        srv.handle_request()
    if srv.review is not None:
        end = time.monotonic() + min(srv.client_timeout, 15)
        with srv._done:
            while srv._active > 0 and (left := end - time.monotonic()) > 0:
                srv._done.wait(left)
        with srv.review.lock:
            pass
