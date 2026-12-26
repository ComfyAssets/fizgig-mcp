"""The review pages' scripts, run in Node against a minimal stand-in for the browser."""

import json
import shutil
import subprocess
from importlib import resources

import pytest

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

BROWSER = """
class Node {
  constructor(tag) {
    Object.assign(this, { tag, children: [], textContent: '', value: '', hidden: true })
    this.classList = { toggle() {} }
    this.style = { setProperty() {} }
    this.validity = ''
    this.reports = 0
  }
  append(n) { this.children.push(n) }
  replaceChildren() { this.children = [] }
  setAttribute() {}
  setCustomValidity(text) { this.validity = text }
  reportValidity() { this.reports++ }
}
const byId = {}
globalThis.document = {
  activeElement: { tagName: 'BODY' },
  getElementById: (id) => (byId[id] ||= new Node(id)),
  createElement: (tag) => new Node(tag),
}
globalThis.setTimeout = () => 0
const all = (n) => [n, ...n.children.flatMap(all)]
const settle = async () => { for (let i = 0; i < 20; i++) await null }
"""


def script(*names):
    files = resources.files("fizgig_mcp")
    return "\n".join(files.joinpath(n).read_text(encoding="utf-8") for n in names)


def run(code):
    out = subprocess.run(
        [NODE, "-e", code],
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=30,
    )
    return json.loads(out.stdout)


@pytest.mark.parametrize("status", [403, 404])
def test_save_on_an_expired_link_shows_the_reload_banner(status):
    out = run(
        BROWSER
        + script("review.js")
        + """
let saves = 0
globalThis.fetch = async (path) =>
  path === 'data'
    ? { ok: true, json: async () => ({ csrf: 'c', revision: 0 }) }
    : (saves++, { ok: false, status: STATUS, json: async () => ({ error: 'Not found' }) })
;(async () => {
  const s = ReviewUI.session(() => 'Ready')
  await s.load()
  const result = await s.save({ op: 'x' })
  await s.save({ op: 'x' })
  console.log(JSON.stringify({
    result, saves, hidden: byId.conflict.hidden, text: byId.status.textContent,
  }))
})()
""".replace("STATUS", str(status))
    )
    assert out["result"] is False and out["hidden"] is False
    assert "expired" in out["text"] and "Reload" in out["text"]
    assert out["saves"] == 1


def test_field_errors_still_let_the_reader_correct_the_answer():
    out = run(
        BROWSER
        + script("review.js")
        + """
globalThis.fetch = async (path) =>
  path === 'data'
    ? { ok: true, json: async () => ({ csrf: 'c', revision: 0 }) }
    : { ok: false, status: 422, json: async () => ({ error: 'Choose an answer first.' }) }
;(async () => {
  const s = ReviewUI.session(() => 'Ready')
  await s.load()
  const result = await s.save({ op: 'x' })
  console.log(JSON.stringify({ result, hidden: byId.conflict.hidden }))
})()
"""
    )
    assert out == dict(result="Choose an answer first.", hidden=True)


RECORD = dict(
    key="exp-0123456789",
    family="test",
    mode="sweep",
    suite="",
    state="complete",
    progress=None,
    completed=1,
    total=1,
    table=[],
    flagged_pairs=[],
    damaged_snapshots=0,
    calibration=None,
    groups=[dict(title="g", hint="h", tiles=[dict(label="t", image="i", value=1)])],
)


@pytest.mark.parametrize("starred", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_a_star_reports_full_browser_storage(full, starred):
    setup = f"""
const full = {json.dumps(full)}, starred = {json.dumps(starred)}
const records = {json.dumps([RECORD])}
"""
    out = run(
        BROWSER
        + "{\n"
        + setup
        + """
let kept = starred ? '1' : null
const write = (v) => { if (full) throw Error('QuotaExceededError'); kept = v }
globalThis.localStorage = {
  getItem: (k) => (k.endsWith(':note') ? null : kept),
  setItem: (k, v) => write(v),
  removeItem: () => write(null),
}
globalThis.fetch = async () => ({ ok: true, json: async () => records })
}
"""
        + script("review.js", "dashboard.js").replace("'use strict'", "")
        + """
;(async () => {
  await settle()
  const star = all(byId.main).find((n) => n.className === 'star')
  star.onclick()
  console.log(JSON.stringify({
    text: star.textContent, validity: star.validity, reports: star.reports,
  }))
})()
"""
    )
    before, after = ("★", "☆") if starred else ("☆", "★")
    if full:
        assert out == dict(
            text=before, validity="Browser storage unavailable", reports=1
        )
    else:
        assert out == dict(text=after, validity="", reports=0)
