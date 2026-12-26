"""fizgig-mcp doctor against a synthetic Fizgig and ComfyUI."""

import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from platform_marks import unix_modes

from fizgig_mcp import cli, doctor, gpu_busy

PASSWORD, TOKEN = "s3cret-pass", "t0ken-value"


class Upstream:
    """Fizgig's page, login and about routes, and ComfyUI's system_stats."""

    def __init__(self, password=PASSWORD):
        self.password, self.calls = password, []

    def __call__(self, request):
        path = request.url.path
        self.calls.append((request.method, path))
        if path == "/":
            return httpx.Response(
                200, text=f'<meta name="fizgig-token" content="{TOKEN}">'
            )
        assert path == "/system_stats" or request.headers["X-Fizgig-Token"] == TOKEN
        if path == "/api/login":
            good = json.loads(request.content)["password"] == self.password
            headers = {"Set-Cookie": "fizgig_session=1; Path=/"} if good else {}
            return httpx.Response(200 if good else 401, json={}, headers=headers)
        if path == "/api/about":
            allowed = not self.password or "fizgig_session" in request.headers.get(
                "Cookie", ""
            )
            return httpx.Response(200 if allowed else 401, json={})
        assert path == "/system_stats"
        return httpx.Response(200, json={"system": {}})


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("FIZGIG_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(sys, "platform", "linux")  # one place for the per-user file
    os.environ.update(HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "xdg"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return tmp_path


def settings(home, mode=0o600, **values):
    path = home / "xdg/fizgig-mcp/config.env"
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {"FIZGIG_PASSWORD": PASSWORD, **values}
    # Inside single quotes, a file in this format holds each backslash of a Windows path twice.
    lines = [f"{k}='{v}'\n".replace("\\", "\\\\") for k, v in values.items()]
    path.write_text("".join(lines), encoding="utf-8")
    path.chmod(mode)
    return path


def check(capsys, upstream=None, **options):
    upstream = upstream or Upstream()
    transport = httpx.MockTransport(upstream)
    code = doctor.main(
        as_json=True, transport=transport, comfy_transport=transport, **options
    )
    out = capsys.readouterr().out
    assert PASSWORD not in out and TOKEN not in out
    data = json.loads(out)
    assert data["exit_code"] == code and data["ok"] is (code == 0)
    for row in data["checks"]:
        assert row["fix"] or row["status"] in ("ok", "skip")
    return code, {row["name"]: row for row in data["checks"]}


def tree(folder):
    return sorted(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in folder.rglob("*")
    )


def test_a_healthy_setup_passes_and_nothing_is_written(home, capsys):
    settings(home)
    upstream, before = Upstream(), tree(home)
    code, rows = check(capsys, upstream)
    assert code == 0
    assert {n: r["status"] for n, r in rows.items()} == {
        "settings": "ok",
        "grants": "ok",
        "paths": "skip",
        "state": "ok",
        "fizgig": "ok",
        "login": "ok",
        "fizgig-python": "skip",
        "comfyui": "skip",
    }
    assert rows["grants"]["detail"] == "Execution is off."
    assert upstream.calls == [
        ("GET", "/"),
        ("POST", "/api/login"),
        ("GET", "/api/about"),
    ]
    assert tree(home) == before


def test_an_existing_state_folder_is_not_opened(home, capsys):
    settings(home, FIZGIG_STATE=home / "state")
    (home / "state").mkdir()
    (home / "state/records.sqlite").write_text("not a database", encoding="utf-8")
    before = tree(home)
    code, rows = check(capsys)
    assert code == 0 and "exists" in rows["state"]["detail"]
    assert tree(home) == before


def test_no_password_means_no_post(home, capsys):
    settings(home, FIZGIG_PASSWORD="")
    upstream = Upstream(password="")
    code, rows = check(capsys, upstream)
    assert code == 0 and "No password" in rows["login"]["detail"]
    assert {method for method, _ in upstream.calls} == {"GET"}


def test_wrong_and_missing_passwords(home, capsys):
    settings(home)
    upstream = Upstream(password="other")
    code, rows = check(capsys, upstream)
    assert code == doctor.LOGIN and rows["login"]["status"] == "fail"
    assert upstream.calls.count(("POST", "/api/login")) == 1  # wrong tries add delays
    del os.environ["FIZGIG_PASSWORD"]
    settings(home, FIZGIG_PASSWORD="")
    code, rows = check(capsys, Upstream(password="other"))
    assert code == doctor.LOGIN and "Set FIZGIG_PASSWORD" in rows["login"]["fix"]


def test_unreachable_and_not_fizgig(home, capsys):
    settings(home)

    def refuse(request):
        raise httpx.ConnectError("refused")

    code, rows = check(capsys, refuse)
    assert code == doctor.UNREACHABLE and rows["login"]["status"] == "skip"
    code, _ = check(capsys, lambda request: httpx.Response(200, text="hello"))
    assert code == doctor.UNREACHABLE


def test_a_url_with_credentials_is_refused_and_not_shown(home, capsys):
    settings(home, FIZGIG_URL="http://user:hidden@example.org")
    code, rows = check(capsys)
    assert code == doctor.SETTINGS and rows["fizgig"]["status"] == "fail"
    assert "hidden" not in json.dumps(rows)


def test_a_missing_named_file(home, capsys):
    code, rows = check(capsys, explicit=str(home / "gone.env"))
    assert code == doctor.SETTINGS and list(rows) == ["settings"]
    assert str(Path("~/gone.env")) in rows["settings"]["detail"]
    assert str(home) not in json.dumps(rows)


def test_no_settings_file_says_where_to_put_one(home, capsys):
    code, rows = check(capsys, Upstream(password=""))
    assert code == 0 and rows["settings"]["status"] == "warn"
    assert str(Path("~/xdg/fizgig-mcp/config.env")) in rows["settings"]["fix"]


@unix_modes
def test_a_shared_settings_file_is_a_warning(home, capsys):
    settings(home, mode=0o644)
    code, rows = check(capsys)
    assert code == 0 and rows["settings"]["status"] == "warn"


@pytest.mark.parametrize(
    "value, status, text",
    [
        ("quick,studio", "ok", "quick, studio"),
        ("quick, studio", "warn", "1 name(s)"),
        ("masks", "warn", "FIZGIG_DATASETS"),
    ],
)
def test_grants(home, capsys, value, status, text):
    settings(home, FIZGIG_ENABLE=value)
    code, rows = check(capsys)
    assert code == 0 and rows["grants"]["status"] == status
    assert text in rows["grants"]["detail"]


def test_missing_paths_are_named_by_position_only(home, capsys):
    settings(
        home,
        FIZGIG_LIBRARIES=json.dumps({"mine": str(home / "private-a")}),
        FIZGIG_DATASETS=json.dumps([str(home), str(home / "private-b")]),
    )
    code, rows = check(capsys)
    assert code == doctor.SETTINGS
    assert "FIZGIG_LIBRARIES mine, FIZGIG_DATASETS entry 2." in rows["paths"]["detail"]
    assert "private" not in json.dumps(rows)


def test_a_malformed_settings_file_sends_nothing(home, capsys):
    settings(home).write_text(
        f"FIZGIG_URL='http://127.0.0.1:1\nFIZGIG_PASSWORD={PASSWORD}\n",
        encoding="utf-8",
    )
    upstream = Upstream()
    code, rows = check(capsys, upstream)
    assert code == doctor.SETTINGS and list(rows) == ["settings"]
    assert "line 1 " in rows["settings"]["detail"] and upstream.calls == []


def test_folder_settings_need_folders_and_references_may_be_photos(home, capsys):
    photo = home / "a.jpg"
    photo.touch()
    settings(
        home,
        FIZGIG_REFERENCES=json.dumps([str(photo), str(home)]),
        FIZGIG_LIBRARIES=json.dumps({"mine": str(photo)}),
        FIZGIG_DATASETS=json.dumps([str(home), str(photo)]),
        FIZGIG_OUTPUTS=json.dumps([str(home), str(home / "gone")]),
        FIZGIG_RENDERS=json.dumps([str(photo)]),
        FIZGIG_COMFY_LORAS=json.dumps([str(photo)]),
        FIZGIG_CAPTION_REVIEWS=json.dumps(
            {"run-a": str(home), "run-b": ".", "run-c": "", "run-d": str(photo)}
        ),
    )
    code, rows = check(capsys)
    assert code == doctor.SETTINGS
    assert rows["paths"]["detail"].endswith(
        ": FIZGIG_LIBRARIES mine, FIZGIG_DATASETS entry 2, FIZGIG_OUTPUTS entry 2, "
        "FIZGIG_RENDERS entry 1, "
        "FIZGIG_COMFY_LORAS entry 1, FIZGIG_CAPTION_REVIEWS entry 2, "
        "FIZGIG_CAPTION_REVIEWS entry 3, FIZGIG_CAPTION_REVIEWS entry 4."
    )


@pytest.mark.parametrize(
    "name, row",
    [
        ("FIZGIG_LIBRARIES", "paths"),
        ("FIZGIG_CAPTION_REVIEWS", "paths"),
        ("FIZGIG_STORAGE_MB", "state"),
    ],
)
def test_malformed_settings_are_failures(home, capsys, name, row):
    settings(home, **{name: "[oops"})
    code, rows = check(capsys)
    assert code == doctor.SETTINGS and name in rows[row]["detail"]


def test_a_state_path_that_is_a_file(home, capsys):
    (home / "file").touch()
    settings(home, FIZGIG_STATE=home / "file")
    assert check(capsys)[0] == doctor.SETTINGS


def test_fizgig_python(home, capsys):
    settings(home, FIZGIG_PYTHON=home / "none")
    code, rows = check(capsys)
    assert code == doctor.OPTIONAL and rows["fizgig-python"]["status"] == "fail"
    source = home / "src/fizgig/face_utils.py"
    source.parent.mkdir(parents=True)
    source.touch()
    os.environ.update(FIZGIG_PYTHON=sys.executable, FIZGIG_SOURCE=str(home / "src"))
    assert check(capsys)[0] == 0


def comfy_row(home, capsys, **values):
    """(ComfyUI was asked, exit code, rows) with only these settings."""
    settings(home, **values)
    for name in values:
        os.environ.pop(name, None)
    upstream = Upstream()
    code, rows = check(capsys, upstream)
    return ("GET", "/system_stats") in upstream.calls, code, rows


@pytest.mark.parametrize(
    "values",
    [
        {},
        dict(FIZGIG_COMFY_URL="", FIZGIG_COMFY_PROFILES="", FIZGIG_COMFY_LORAS="[]"),
        dict(FIZGIG_COMFY_URL="http://127.0.0.1:8188"),
        dict(FIZGIG_COMFY_PROFILES="/nowhere.json"),
        dict(FIZGIG_ENABLE="comfy"),
    ],
)
def test_comfyui_is_configured_by_the_rule_of_the_gpu_check(home, capsys, values):
    _, _, rows = comfy_row(home, capsys, **values)
    assert (rows["comfyui"]["status"] != "skip") is gpu_busy.comfy_configured()


def test_an_address_alone_needs_no_profiles(home, capsys):
    """Then ComfyUI's queue is part of the GPU check and nothing is rendered."""
    asked, code, rows = comfy_row(
        home, capsys, FIZGIG_COMFY_URL="http://127.0.0.1:8188"
    )
    assert asked and code == 0 and rows["comfyui"]["status"] == "ok"
    assert "Renders are not set up" in rows["comfyui"]["detail"]


def test_the_comfy_grant_needs_comfyui_settings(home, capsys):
    asked, code, rows = comfy_row(home, capsys, FIZGIG_ENABLE="comfy")
    assert not asked and code == 0 and rows["comfyui"]["status"] == "skip"
    assert rows["grants"]["status"] == "warn"
    assert "FIZGIG_COMFY_PROFILES" in rows["grants"]["detail"]


def test_comfyui_renders_need_profiles_and_a_loras_folder(home, capsys):
    loras = json.dumps([str(home)])
    _, code, rows = comfy_row(home, capsys, FIZGIG_COMFY_LORAS=loras)
    assert code == doctor.OPTIONAL and "No render profiles" in rows["comfyui"]["detail"]
    asked, code, rows = comfy_row(
        home,
        capsys,
        FIZGIG_COMFY_LORAS=loras,
        FIZGIG_COMFY_PROFILES=str(doctor.EXAMPLE),
    )
    assert asked and code == 0 and "2 render profile(s)" in rows["comfyui"]["detail"]


def test_the_lowest_code_wins():
    checks = [
        doctor.fail("a", doctor.OPTIONAL, "", ""),
        doctor.fail("b", doctor.LOGIN, "", ""),
        doctor.warn("c", "", ""),
    ]
    assert doctor.exit_code(checks) == doctor.LOGIN


def test_the_text_report_says_what_to_do(home, capsys, monkeypatch):
    monkeypatch.setattr(
        doctor,
        "check_fizgig",
        lambda transport: [doctor.fail("fizgig", 4, "Off.", "Start it.")],
    )
    settings(home)
    for args in (["doctor"], ["--config", str(settings(home)), "doctor"]):
        with pytest.raises(SystemExit) as stop:
            cli.main(args)
        assert stop.value.code == 4
        out = capsys.readouterr().out
        assert "FAIL  fizgig: Off.\n      Start it." in out
        assert "Not ready (exit code 4)." in out


def test_config_is_accepted_before_and_after_the_command():
    parse = cli.build_parser().parse_args
    assert parse(["--config", "a", "doctor"]).config == "a"
    assert parse(["doctor", "--config", "a"]).config == "a"
    assert parse(["doctor"]).config is None and parse([]).command is None


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("fizgig-mcp ")
