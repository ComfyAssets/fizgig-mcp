'use strict'
// Every value from the server is placed with textContent or a DOM property, never parsed as HTML.
const {$, add, enlarge, session} = ReviewUI
const VERDICTS = ['matches', 'contradicts', 'omits', 'not_visible']
const MAX_LINES = 8
const MAX_PHRASE = 120
const POLICIES = [['bind', 'Bind'], ['describe', 'Describe'], ['auto', 'Auto']]
let state = null
let current = null

const {load, save} = session(next => {
  const previous = state
  state = next
  render(previous)
  return 'Revision ' + state.revision
})

function describe(dl, label, obs) {
  add(dl, 'dt', label)
  const dd = add(dl, 'dd')
  if (!obs) { dd.textContent = '—'; return }
  add(dd, 'span', obs.verdict, 'verdict')
  if (obs.caption_phrase) add(dd, 'div', 'caption says: “' + obs.caption_phrase + '”')
  if (obs.observed.length) add(dd, 'div', 'shows: ' + obs.observed.join('; '))
}

function field(form, label, tag) {
  const wrap = add(form, 'label', label)
  return add(wrap, tag)
}

// Fields a verdict cannot carry are cleared and disabled, so a save never fails on leftovers.
function fitFields(verdict, phrase, seen) {
  const noPhrase = verdict.value === 'omits'
  const noSeen = verdict.value === 'not_visible'
  if (noPhrase) phrase.value = ''
  if (noSeen) seen.value = ''
  phrase.disabled = noPhrase
  seen.disabled = noSeen
}

function lines(text) {
  return text.split('\n').map(s => s.trim()).filter(Boolean)
}

function problem(item, phrase, observed) {
  if (phrase && !item.caption.includes(phrase)) return 'That phrase is not in the caption.'
  if (observed.length > MAX_LINES) return 'Describe what shows in at most ' + MAX_LINES + ' lines.'
  if (observed.some(s => s.length > MAX_PHRASE)) return 'Keep each line to ' + MAX_PHRASE + ' characters.'
  return null
}

function changeForm(box, item, attribute, entry) {
  const open = box.querySelector('.change')
  if (open) { open.querySelector('select').focus(); return }
  const form = add(box, 'div', null, 'change')
  const start = entry.human || entry.ai || {verdict: 'matches', caption_phrase: null, observed: []}
  const verdict = field(form, 'Verdict', 'select')
  for (const v of VERDICTS) add(verdict, 'option', v.replace('_', ' ')).value = v
  verdict.value = start.verdict
  const phrase = field(form, 'Caption phrase (copy it exactly from the caption)', 'input')
  phrase.type = 'text'; phrase.maxLength = MAX_PHRASE; phrase.value = start.caption_phrase || ''
  const seen = field(form, 'What the image shows (one phrase per line, at most ' + MAX_LINES + ')', 'textarea')
  seen.rows = 2; seen.value = start.observed.join('\n')
  const note = field(form, 'Note (optional)', 'input')
  note.type = 'text'; note.maxLength = 200; note.value = entry.note || ''
  fitFields(verdict, phrase, seen)
  verdict.onchange = () => fitFields(verdict, phrase, seen)
  const error = add(form, 'p', null, 'error')
  error.setAttribute('role', 'alert')
  const row = add(form, 'div', null, 'row')
  const ok = add(row, 'button', 'Save change')
  ok.type = 'button'
  const cancel = add(row, 'button', 'Cancel')
  cancel.type = 'button'
  const close = () => { form.remove(); box.closest('article')?.focus() }
  cancel.onclick = close
  form.addEventListener('keydown', e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close() } })
  ok.onclick = async () => {
    const p = phrase.value.trim()
    const observed = lines(seen.value)
    const wrong = problem(item, p, observed)
    if (wrong) { error.textContent = wrong; return }
    const result = await save({
      op: 'decide', evidence_id: item.evidence_id, attribute, mode: 'change',
      verdict: verdict.value, caption_phrase: p || null, observed, note: note.value.trim(),
    })
    // A save that changes nothing leaves the card's snapshot equal, so render() keeps this form: close it here.
    if (result === true) { if (form.isConnected) close() } else if (typeof result === 'string') error.textContent = result
  }
  verdict.focus()
}

function attributeBlock(parent, item, attribute, entry, current) {
  const box = add(parent, 'div', null, 'attr')
  box.dataset.attribute = attribute
  add(box, 'h3', attribute)
  const dl = add(box, 'dl')
  describe(dl, 'AI', entry.ai)
  describe(dl, 'You', entry.human)
  if (entry.human) dl.lastChild.classList.add('human')
  if (entry.note) { add(dl, 'dt', 'Note'); add(dl, 'dd', entry.note) }
  if (!current) return
  const row = add(box, 'div', null, 'row')
  const confirm = add(row, 'button', 'Confirm AI verdict', 'confirm')
  confirm.type = 'button'
  confirm.disabled = !entry.ai || item.caption == null
  confirm.onclick = () => save({op: 'decide', evidence_id: item.evidence_id, attribute, mode: 'confirm'})
  const change = add(row, 'button', 'Change…', 'edit')
  change.type = 'button'
  change.disabled = item.caption == null
  change.onclick = () => changeForm(box, item, attribute, entry)
  if (entry.human) {
    const clear = add(row, 'button', 'Clear mine')
    clear.type = 'button'
    clear.onclick = () => save({op: 'clear', evidence_id: item.evidence_id, attribute})
  }
}

function renderSummary() {
  const box = $('summary')
  box.replaceChildren()
  box.className = 'card'
  add(box, 'h2', 'Audit with AI and your verdicts')
  const s = state.summary
  if (s.error) { add(box, 'p', s.error, 'error'); return }
  const dl = add(box, 'dl')
  const row = (k, v) => { add(dl, 'dt', k); add(dl, 'dd', v) }
  const v = s.visual
  row('Conclusion', s.conclusion)
  row('Recommendation', s.recommendation)
  row('Visual accuracy', s.visual_accuracy)
  for (const [a, c] of Object.entries(s.coverage)) row('Coverage ' + a, c.reviewed + ' reviewed, ' + c.unreviewed + ' not')
  row('Blocked by', s.blocked_by.length ? s.blocked_by.join(', ') : 'nothing')
  row('Repeatable', s.repeatable.length
    ? s.repeatable.map(r => r.issue + ' / ' + r.attribute + ': ' + r.images + ' images, ' + r.human_confirmed + ' confirmed (' + r.status + ')').join('; ')
    : 'none')
  row('Verdicts', v.consistent + ' consistent, ' + v.contradiction + ' contradictions, ' +
    v.possible_omission + ' possible omissions, ' + v.labels_hidden_attribute + ' label a hidden attribute')
  row('AI disagreed (your verdict decides)', String(v.ai_disagreed))
  row('Disputed', String(v.disputed))
  const p = s.policy
  row('Policy findings', Object.entries(p.attributes).map(([a, x]) => a + ': ' + policyLine(x)).join('; '))
  row('Policy repeatable', p.repeatable.length
    ? p.repeatable.map(r => r.issue + ' / ' + r.attribute + ': ' + r.images + ' images, ' + r.human_confirmed + ' confirmed (' + r.status + ')').join('; ')
    : 'none')
  for (const note of p.notes) row('Variety', note)
  row('Stale observations', String(v.stale_observations))
}

function policyLine(x) {
  const parts = [x.status + ' (' + x.policy + ', ' + x.variation + ' across ' + x.reviewed + ' reviewed)']
  if (x.leaks.images) parts.push(x.leaks.images + ' leaked, ' + x.leaks.human_confirmed + ' confirmed')
  if (x.leaks.text_hint) parts.push('word-list term in ' + x.leaks.text_hint + ' caption' + (x.leaks.text_hint === 1 ? '' : 's'))
  if (x.omissions.images) parts.push(x.omissions.images + ' omitted, ' + x.omissions.human_confirmed + ' confirmed')
  if (x.policy_consistent_omissions) parts.push(x.policy_consistent_omissions + ' left out as bound')
  return parts.join(', ')
}

// One Bind / Describe / Auto group per attribute the server knows; built once, then only updated.
function renderPolicy() {
  const rows = $('policy-rows')
  const found = state.summary.policy ? state.summary.policy.attributes : {}
  for (const [attribute, value] of Object.entries(state.policy)) {
    let group = rows.querySelector('fieldset[data-attribute="' + attribute + '"]')
    if (!group) {
      group = add(rows, 'fieldset', null, 'policy')
      group.dataset.attribute = attribute
      add(group, 'legend', attribute)
      const choices = add(group, 'div', null, 'choices')
      for (const [v, label] of POLICIES) {
        const wrap = add(choices, 'label')
        const radio = document.createElement('input')
        radio.type = 'radio'
        radio.name = 'policy-' + attribute
        radio.value = v
        radio.onchange = async () => {
          const ok = await save({op: 'policy', attribute, value: v})
          if (ok !== true) renderPolicy()
        }
        wrap.append(radio, ' ' + label)
      }
      add(group, 'p', null, 'policy-status')
    }
    for (const radio of group.querySelectorAll('input')) radio.checked = radio.value === state.policy[attribute]
    const x = found[attribute]
    group.querySelector('.policy-status').textContent = x ? policyLine(x) + (x.note ? '. ' + x.note : '') : ''
  }
}

function fillCard(card, item, index) {
  const body = card.querySelector('.body')
  body.replaceChildren()
  const text = add(body, 'div', null, 'text')
  add(text, 'h2', 'Image ' + (index + 1) + ' of ' + state.items.length)
  if (item.caption == null) add(text, 'p', 'No readable caption (' + item.caption_status + ').', 'error')
  else add(text, 'div', item.caption, 'caption')
  const attrs = add(body, 'div', null, 'attrs')
  for (const [attribute, entry] of Object.entries(item.attributes)) attributeBlock(attrs, item, attribute, entry, true)
  card.dataset.snapshot = JSON.stringify(item)
}

function newCard(main, item, index) {
  const card = add(main, 'article')
  card.tabIndex = 0
  card.dataset.key = item.evidence_id
  card.addEventListener('focusin', () => select(card))
  card.addEventListener('pointerdown', () => select(card))
  const frame = add(card, 'button', null, 'frame')
  frame.type = 'button'
  frame.title = 'Enlarge'
  const img = add(frame, 'img')
  img.loading = 'lazy'
  img.alt = 'Training image ' + (index + 1)
  img.src = 'image/' + item.evidence_id
  frame.onclick = () => enlarge(img)
  add(card, 'div', null, 'body')
  fillCard(card, item, index)
}

function remaining(item) {
  return Object.values(item.attributes).filter(a => !a.human).length
}

$('toggleAudit').onclick = () => {
  const expanded = $('audit').classList.toggle('expanded')
  $('toggleAudit').setAttribute('aria-expanded', String(expanded))
  $('toggleAudit').textContent = expanded ? 'Hide policy & audit' : 'Show policy & audit'
}

$('unfinished').onclick = () => {
  const start = state.items.findIndex(item => item.evidence_id === current)
  for (let i=1; i<=state.items.length; i++) {
    const k = (start + i) % state.items.length
    if (state.items[k].caption != null && remaining(state.items[k])) {
      const card = $('items').children[k]
      card.focus({preventScroll:true})
      card.scrollIntoView({block:'start'})
      break
    }
  }
}

function render(previous) {
  const complete = state.items.filter(item => remaining(item) === 0).length
  $('coverage').textContent = complete + ' of ' + state.items.length + ' images fully reviewed' +
    (state.stale.length ? ' · ' + state.stale.length + ' stale' : '')
  $('unfinished').disabled = !state.items.some(item => item.caption != null && remaining(item))

  renderSummary()
  renderPolicy()
  const main = $('items')
  // Patch only changed cards to keep images, scroll and open forms.
  const keys = items => items.map(i => i.evidence_id).join()
  const hadFocus = main.contains(document.activeElement)
  if (previous && keys(previous.items) === keys(state.items)) {
    state.items.forEach((item, index) => {
      const card = main.children[index]
      if (card.dataset.snapshot !== JSON.stringify(item)) fillCard(card, item, index)
    })
  } else {
    main.replaceChildren()
    state.items.forEach((item, index) => newCard(main, item, index))
  }
  const again = current && [...main.children].find(c => c.dataset.key === current)
  if (again) {
    select(again)
    if (hadFocus && !main.contains(document.activeElement)) again.focus({preventScroll: true})
  }
  if (!state.items.length && !main.children.length) add(main,'p','No current images to review. Check the observations and dataset.')
  renderStale()
}

function renderStale() {
  const stale = $('stale')
  stale.replaceChildren()
  if (!state.stale.length) return
  add(stale, 'h2', 'Stale observations')
  add(stale, 'p', 'The image or caption changed since these were made, or the file is gone. They cannot be confirmed.')
  for (const item of state.stale) {
    const card = add(stale, 'div', null, 'card stale')
    add(card, 'small', item.evidence_id)
    for (const [attribute, entry] of Object.entries(item.attributes)) {
      if (entry.ai || entry.human) attributeBlock(card, item, attribute, entry, false)
    }
  }
}

function select(card) {
  if (current === card.dataset.key && card.classList.contains('current')) return
  for (const c of document.querySelectorAll('article.current')) c.classList.remove('current')
  card.classList.add('current')
  current = card.dataset.key
}

function press(card, attribute, cls) {
  const button = card.querySelector('.attr[data-attribute="' + attribute + '"] button.' + cls)
  if (button && !button.disabled) button.click()
}

// Shortcuts act on the highlighted card and never fire while typing in a field or behind the enlarged image.
document.addEventListener('keydown', e => {
  if ($('zoom').open) return
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest('input,textarea,select,dialog')) return
  if (e.key === 'r') { e.preventDefault(); load(); return }
  const cards = [...document.querySelectorAll('#items article')]
  if (!cards.length) return
  let index = cards.findIndex(c => c.dataset.key === current)
  const card = cards[index]
  const go = step => {
    index = Math.max(0, Math.min(cards.length - 1, (index < 0 ? -step : index) + step))
    cards[index].focus()
    cards[index].scrollIntoView({block: 'nearest'})
  }
  const actions = {
    j: () => go(1), k: () => go(-1),
    1: () => card && press(card, 'clothing', 'confirm'),
    2: () => card && press(card, 'hair', 'confirm'),
    3: () => card && press(card, 'other', 'confirm'),
    e: () => card && press(card, 'clothing', 'edit'),
    h: () => card && press(card, 'hair', 'edit'),
    o: () => card && press(card, 'other', 'edit'),
    z: () => card && enlarge(card.querySelector('img')),
  }
  if (actions[e.key]) { e.preventDefault(); actions[e.key]() }
})

$('zoom').addEventListener('click', () => $('zoom').close())
$('reload').onclick = () => load()
load()
