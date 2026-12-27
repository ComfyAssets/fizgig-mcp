import hashlib
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat

from . import gone
from .client import Problem, digest
from .studio import pair_available

# The upstream revision whose HTTP contract this adapter follows.
UPSTREAM = "56dfb585b36097ca7ae6d6469b87bb8992097cb6"

Limit = Annotated[int, Field(ge=1, le=50)]
Cursor = Annotated[int, Field(ge=0)]
Handle = Annotated[str, Field(pattern=r"^[a-z]+-[a-f0-9]{24,32}$")]
Family = Annotated[str, Field(pattern=r"^[\w.-]{1,80}$")]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(p):
    s = p.stat()
    return [s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns, s.st_size]


def page(items, cursor, limit):
    end = cursor + limit
    return items[cursor:end], end if end < len(items) else None


def families(api, route):
    return [x["key"] for x in api(route)["families"]]


def report_path(api, path, family, *, prefs=None):
    desc = next((d for d in api("schema")["families"] if d["key"] == family), None)
    if not desc:
        raise Problem("Family missing from schema.")
    suffix = desc["lora_name_suffix"]
    settings = api("prefs") if prefs is None else prefs
    folder = Path(settings["abs"]["profiles_dir"])
    if not folder.is_absolute() or not re.fullmatch(r"[\w. -]+", suffix):
        raise Problem("Cannot verify profile output folder or suffix.")
    return folder.resolve() / f"{path.stem}_{suffix}_profile.html"


class Measurement(BaseModel):
    change: FiniteFloat
    score: FiniteFloat | None


class Group(BaseModel):
    id: str
    label: str
    blocks: list[str]
    verdict: str
    alone: dict[Literal["trigger", "class"], Measurement | None]
    left_out: dict[Literal["trigger", "class"], Measurement | None]


class ActiveBlock(BaseModel):
    name: str
    category: str
    pct: FiniteFloat


class Profile(BaseModel):
    profile_kind: Literal["weights", "rendered"]
    top_active_blocks: list[ActiveBlock] = Field(max_length=8)
    rank_for: dict[Literal["0.9", "0.95", "0.99"], int]
    groups: list[Group] = Field(default_factory=list)
    gain: dict[Literal["trigger", "class"], FiniteFloat | None] | None = None


def sidecar(report, path, family, *, digest_hex=None):
    p = report.with_suffix(".json")
    if not p.exists():
        return None
    if p.is_symlink() or p.stat().st_size > 2**20:
        raise Problem("Unsafe or oversized profile sidecar.")
    try:
        d = json.loads(p.read_bytes())
        expected = sha(path) if digest_hex is None else digest_hex
        if d["version"] != 2 or d["architecture"] != family or d["hash"] != expected:
            raise Problem("Profile does not match this checkpoint or schema.")
        result = Profile.model_validate(d, strict=True).model_dump()
        if len(json.dumps(result, allow_nan=False)) > 48000:
            raise ValueError
        return result
    except (ValueError, TypeError, KeyError):
        raise Problem("Malformed or oversized profile summary.") from None


LAYOUT = (
    "kind",
    "groups",
    "sizes",
    "dit_fast",
    "dit_full",
    "cfg_fast",
    "follows_samples",
    "follow_cfg",
    "follow_steps",
    "studio_options",
)
LOAD_KEY = ("render_choice", "follow_ck", "follow_look", "follow_turbo")


def configured_paths(name, kind):
    """Reject malformed configuration before an empty path can resolve to cwd."""

    def path(value):
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError
        return Path(value).expanduser().resolve()

    try:
        raw = json.loads(os.getenv(name, "{}" if kind is dict else "[]"))
        if not isinstance(raw, kind):
            raise ValueError
        if kind is dict:
            return {k: path(v) for k, v in raw.items()}
        return [path(v) for v in raw]
    except (ValueError, OSError, RuntimeError):
        shape = "object mapping names to paths" if kind is dict else "array of paths"
        raise Problem(
            f"Invalid {name}. Expected a JSON {shape} with nonempty path strings."
        ) from None


def configured_libraries():
    libraries = configured_paths("FIZGIG_LIBRARIES", dict)
    if any(not re.fullmatch(r"[\w.-]{1,64}", k) for k in libraries):
        raise Problem("Invalid library name in FIZGIG_LIBRARIES.")
    return libraries


class Catalog:
    def __init__(self, client, store):
        self.client = client
        self.api = client.request
        self.checked = None  # (Fizgig session, upstream block)
        self.checked_lock = threading.Lock()  # one lookup at a time, cache included
        self.store = store
        self.libraries = configured_libraries()
        self.photos = configured_paths("FIZGIG_REFERENCES", list)

    def upstream(self):
        """Compare the running Fizgig's commit with UPSTREAM, once per Fizgig session.

        At most one GET of /api/about (about_info() upstream) per session, on the
        existing session only: never a login, retry or session reset. Never raises:
        a denied, unreachable or unparseable answer gives match "unknown", which is
        cached for that session like any other answer. The cache check, the read
        and the publication run under one lock, so concurrent first calls share a
        single read.
        """
        with self.checked_lock:
            session = self.client.session
            if self.checked and self.checked[0] == session:
                return self.checked[1]
            commit = self.read_commit() if session else None
            if not isinstance(commit, str) or not re.fullmatch(
                r"[0-9a-f]{7,40}", commit
            ):
                commit = None
            block = dict(
                expected=UPSTREAM,
                observed=commit,
                match="unknown" if commit is None else UPSTREAM.startswith(commit),
                basis="commit",
            )
            if session:
                self.checked = (session, block)
            return block

    def read_commit(self):
        """The optional about read: any failure means unknown. An unexpected error
        also writes one line to stderr (stdout is MCP-only) naming only its class."""
        try:
            return self.api("about", reauth=False).get("commit")
        except Problem:
            return None
        except Exception as e:
            print(
                f"fizgig-mcp: upstream commit check failed ({type(e).__name__})",
                file=sys.stderr,
            )
            return None

    def upstream_warning(self):
        up = self.upstream()
        if up["match"] is not False:
            return {}
        return dict(
            upstream_warning=f"Fizgig runs commit {up['observed'][:12]}, not "
            f"{UPSTREAM[:7]}; the adapter's HTTP contract may not match."
        )

    def list_runs(
        self, family: Family | None = None, limit: Limit = 20, cursor: Cursor = 0
    ):
        """List recent training runs, configured libraries and approved scoring reference handles in configuration order. output_folder says whether a run's folder is present, missing (moved or deleted since), unknown or none (never recorded)."""
        runs = [
            r for r in self.api("runs")["runs"] if not family or r["family"] == family
        ]
        rows, nxt = page(runs, cursor, limit)
        refs = [
            self.store.handle("ref", dict(path=str(p), stamp=stamp(p)))
            for p in self.photos
            if p.is_file()
        ]
        there = [gone.presence(r["output_dir"], folder=True) for r in rows]
        return dict(
            runs=[
                dict(
                    run=self.store.handle(
                        "run", {k: r[k] for k in ("id", "family", "lora", "output_dir")}
                    ),
                    name=Path(r["lora"]).name,
                    family=r["family"],
                    outcome=r["result"],
                    has_output_folder=state in ("present", "unknown"),
                    output_folder=state,
                )
                for r, state in zip(rows, there, strict=True)
            ],
            next_cursor=nxt,
            libraries=list(self.libraries),
            references=refs,
            upstream=self.upstream(),
        )

    def root(self, run, library):
        if bool(run) == bool(library):
            raise Problem("Choose one run or configured library.")
        if run:
            r = self.store.get("run", run)
            if not r["lora"] or not Path(r["output_dir"]).is_absolute():
                raise Problem("Run lacks an absolute output folder or name.")
            return Path(r["output_dir"]).resolve(), r["lora"]
        if library not in self.libraries:
            raise Problem("Unknown library.")
        return self.libraries[library], ""

    def list_checkpoints(
        self,
        run: Handle | None = None,
        library: str | None = None,
        limit: Limit = 20,
        cursor: Cursor = 0,
    ):
        """List stable safetensors files directly inside one run folder or named library. An empty list has a note with the reason when it is known, such as a folder that no longer exists."""
        root, name = self.root(run, library)
        items = self.api("checkpoints", dir=str(root), run=name)["items"]
        rows, nxt = page(items, cursor, limit)
        out = []
        for item in rows:
            p = Path(item["path"])
            if (
                p.parent != root
                or p.resolve() != p
                or p.suffix.lower() != ".safetensors"
                or not p.is_file()
                or (name and item["run"] != name)
            ):
                continue
            m = re.search(r"-(\d{6})$", p.stem)
            handle = self.store.handle(
                "ckpt",
                dict(
                    run=run,
                    library=library,
                    path=str(p),
                    stamp=stamp(p),
                    kind=item["kind"],
                ),
            )
            out.append(
                dict(
                    checkpoint=handle,
                    name=p.name,
                    kind=item["kind"],
                    epoch=int(m[1]) if m else None,
                    starred=item.get("starred", False),
                    bytes=item["size"],
                )
            )
        note = None
        if not out and gone.is_gone(root, folder=True):
            note = gone.RUN_FOLDER if run else gone.LIBRARY
        elif not items and run:
            note = gone.NOTHING_LISTED
        more = dict(note=note) if note else {}
        return dict(items=out, next_cursor=nxt, run=run, library=library, **more)

    def gallery(self, checkpoint):
        """Bind the current Fizgig selections to a history run and its dataset."""
        return {
            self.store.handle(
                "ref", dict(path=str(photo), stamp=stamp(photo), checkpoint=checkpoint)
            ): photo
            for photo in self.gallery_paths(checkpoint)
        }

    def gallery_paths(self, checkpoint):
        """Read selected training files without creating local handles."""
        path = self.resolve(checkpoint)
        run = self.store.get("ckpt", checkpoint)["run"]
        if not run:
            return []
        origin = self.store.get("run", run)
        current = next(
            (
                x
                for x in self.api("runs")["runs"]
                if all(x.get(k) == v for k, v in origin.items())
            ),
            {},
        )
        root = Path(current.get("image_folder") or "")
        if (
            not root.is_absolute()
            or not root.is_dir()
            or root.resolve() == Path(root.anchor)
        ):
            return []
        selected = self.api("profile/prefill", path=str(path)).get("baselines") or []
        result = []
        for raw in selected[:3]:
            photo = Path(raw)
            if (
                not photo.is_absolute()
                or photo.is_symlink()
                or not photo.is_file()
                or photo.suffix.lower()
                not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif"}
            ):
                continue
            photo = photo.resolve()
            if photo.is_relative_to(root.resolve()) and photo not in result:
                result.append(photo)
        return result

    def resolve_refs(self, plan):
        paths = []
        gallery = None
        for key in plan["references"]:
            ref = self.store.get("ref", key)
            if "checkpoint" in ref:
                if gallery is None:
                    gallery = self.gallery(plan["checkpoint"])
                if key not in gallery:
                    raise Problem(
                        "Gallery selection changed or belongs to another checkpoint. Refresh references."
                    )
                paths.append(gallery[key])
            else:
                paths.append(self.resolve(key, True))
        if len(set(paths)) != len(paths):
            raise Problem("Choose different reference photos.")
        return [str(path) for path in paths]

    def resolve(self, key, photo=False):
        d = self.store.get("ref" if photo else "ckpt", key)
        p = Path(d["path"])
        if photo:
            if p not in self.photos:
                raise Problem("Reference no longer approved.")
        elif d["kind"] != "lora" or p.parent != self.root(d["run"], d["library"])[0]:
            raise Problem("Select a LoRA in an approved folder.")
        if gone.is_gone(p):
            if photo:
                raise Problem(gone.PHOTO)
            if not gone.is_gone(p.parent, folder=True):
                raise Problem(gone.LORA)
            raise Problem(gone.RUN_FOLDER if d["run"] else gone.LIBRARY)
        if not p.is_file() or p.resolve() != p or stamp(p) != d["stamp"]:
            raise Problem("File changed. Refresh the listing.")
        return p

    def studio_layout(self, family):
        d = self.api("studio/layout", family=family)
        if d["key"] != family:
            raise Problem("Studio returned another family.")
        return d

    def layout(self, family):
        # Royale and suites digest this projection (render_settings): keep it as in 0.4.0 so
        # earlier screenings still confirm. Model choices are bound separately.
        d = self.studio_layout(family)
        return {k: d.get(k) for k in LAYOUT}

    def model_choices(self, family, prefs=None, *, layout=None):
        """The choices a Studio load depends on beyond the request body.

        render_choice, follow_ck, follow_look and follow_turbo form the page's load key
        (app.js studioLoadKey at 80b90f5). inference_int8 sets the load precision
        (studio.py plan()); /api/prefs returns it under "settings" (server.py SETTING_PREFS).
        """
        d = self.studio_layout(family) if layout is None else layout
        settings = (prefs if prefs is not None else self.api("prefs")).get(
            "settings"
        ) or {}
        return {k: d.get(k) for k in LOAD_KEY} | dict(
            inference_int8=settings.get("inference_int8")
        )

    def check_load_settings(self, plan, token):
        """Recheck after queue checks, immediately before each GPU submission."""
        family = plan["family"]
        layout = self.studio_layout(family) if plan["has_layout"] else {}
        prefs = self.api("prefs")
        if self.client.session != token:
            raise Problem("Fizgig session changed before load. Preview again.")
        if self.model_choices(family, prefs, layout=layout) != plan["model_choices"]:
            raise Problem("Model choices changed after preview. Preview again.")
        projected = {k: layout.get(k) for k in LAYOUT} if plan["has_layout"] else None
        if digest([projected, prefs["models"]]) != plan["render_settings"]:
            raise Problem("Fizgig render settings changed. Preview again.")
        return prefs

    def lora_facts(self, checkpoint, *, prefs=None, digest_hex=None):
        """(public facts, the file's raw metadata) of one LoRA."""
        p = self.resolve(checkpoint)
        family = self.api("studio/lorafamily", path=str(p))["key"]
        meta = self.api("metadata", path=str(p))["meta"] or {}
        layout = (
            self.layout(family)
            if family in families(self.api, "studio/families")
            else None
        )
        profile = family in families(self.api, "profile/info")
        result = dict(
            checkpoint=checkpoint,
            family=family,
            metadata={
                k: str(meta[k])[:128]
                for k in (
                    "ss_network_dim",
                    "ss_network_alpha",
                    "ss_epoch",
                    "ss_steps",
                    "ss_learning_rate",
                )
                if k in meta
            },
            layout=layout,
            can_compare=bool(layout and layout["kind"] == "stills"),
            can_profile=profile,
            existing_profile=None,
        )
        if profile:
            try:
                result["existing_profile"] = sidecar(
                    report_path(self.api, p, family, prefs=prefs),
                    p,
                    family,
                    digest_hex=digest_hex,
                )
            except Problem as e:
                result["warning"] = str(e)
        return result, meta

    def inspect_studio(self, family: Family | None = None):
        """Inspect Studio progress, loaded primary block IDs, stable pair availability, families and competing jobs."""
        s, busy, _ = self.studio_use()
        key = family or s["family"]
        prof = s.get("profile") or {}
        layout = self.layout(key) if key else None
        loaded = None
        if (
            layout
            and key == s["family"]
            and s["state"] == "ready"
            and s["primary"]
            and isinstance(s.get("primary_blocks"), list)
        ):
            ids = [b["id"] for group in layout["groups"] for b in group["blocks"]]
            loaded = {
                "available": [k for k in ids if k in s["primary_blocks"]],
                "absent": [k for k in ids if k not in s["primary_blocks"]],
            }
        progress = s.get("progress")
        if not (
            s["rendering"]
            and isinstance(progress, list)
            and len(progress) == 2
            and all(type(v) is int for v in progress)
            and 0 <= progress[0] <= progress[1]
            and progress[1] > 0
        ):
            progress = None
        return dict(
            state=s["state"],
            family=s["family"],
            primary=Path(s["primary"] or "").name,
            donor=Path(s["donor"] or "").name,
            shown=s["shown"],
            pair_available=pair_available(s),
            primary_blocks=loaded,
            rendering=s["rendering"],
            render_progress=progress,
            busy=busy,
            studio_families=families(self.api, "studio/families"),
            profile_families=families(self.api, "profile/info"),
            layout_family=key,
            layout=layout,
            profile_blocks=prof.get("blocks", []),
            enabled=sorted(self.enabled),
            upstream=self.upstream(),
        )
