'use strict'
const { $, add, enlarge, session } = ReviewUI
let packet,
  index = 0,
  dirty = false
const content = $('content')
const answered = (q) => Object.hasOwn(packet.answers, q.id)
const firstOpen = () => packet.questions.findIndex((q) => !answered(q))
const { load, save } = session((next) => {
  packet = next
  dirty = false
  $('main').hidden = false
  $('main').inert = false
  $('title').textContent = packet.title
  $('description').textContent = packet.description
  const count = Object.keys(packet.answers).length
  $('progress').max = packet.questions.length
  $('progress').value = count
  $('count').textContent = count + ' of ' + packet.questions.length + ' answered'
  show(packet.submitted ? -1 : firstOpen())
  return packet.submitted ? 'Feedback submitted' : count ? 'Draft saved' : 'Ready for review'
})

function button(parent, label, action, cls) {
  const b = add(parent, 'button', label, cls)
  b.type = 'button'
  b.onclick = action
  return b
}

function show(n) {
  if (dirty && !confirm('Discard unsaved changes to this answer?')) return
  dirty = false
  index = n
  content.replaceChildren()
  if (n < 0) summary()
  else question(packet.questions[n])
  const heading = content.querySelector('h2')
  heading.tabIndex = -1
  heading.focus({ preventScroll: true })
  window.scrollTo(0, 0)
}

function gallery(parent, artifacts) {
  const grid = add(parent, 'div', null, 'gallery')
  for (const item of artifacts) {
    const figure = add(grid, 'figure')
    if (item.image_id) {
      const frame = button(figure, null, () => enlarge(image))
      frame.setAttribute('aria-label', 'Enlarge ' + item.label)
      const image = add(frame, 'img')
      image.alt = item.label
      image.onload = () => {
        if (figure.isConnected) content.querySelector('form').dispatchEvent(new Event('evidence'))
      }
      image.onerror = () => {
        frame.disabled = true
        frame.textContent = 'Image unavailable. Reload to check the evidence.'
        if (figure.isConnected) content.querySelector('button.primary').disabled = true
      }
      image.src = 'image/' + item.image_id
    }
    const caption = add(figure, 'figcaption', item.label)
    if (item.text) add(caption, 'p', item.text)
  }
}

async function persist(change) {
  $('main').inert = true
  try {
    await save(change)
  } finally {
    $('main').inert = false
  }
}

function question(q) {
  const old = answered(q) ? packet.answers[q.id] : { selected: [], note: '' }
  const box = add(content, 'div', null, 'workspace' + (q.artifacts.length ? '' : ' simple'))
  const left = add(box, 'section')
  add(left, 'div', 'Question ' + (index + 1) + ' of ' + packet.questions.length, 'eyebrow')
  add(left, 'h2', q.prompt)
  if (q.detail) add(left, 'p', q.detail)
  if (q.artifacts.length) gallery(left, q.artifacts)
  const form = add(box, 'form', null, 'card')
  const fields = add(form, 'fieldset')
  const text = q.kind === 'text'
  add(
    fields,
    'legend',
    text ? 'Your answer' : q.kind === 'single' ? 'Choose one' : 'Select all that apply',
  )
  const choices = q.options.map((option, i) => {
    const label = add(fields, 'label', null, 'option')
    const input = add(label, 'input')
    input.name = 'choice'
    input.type = q.kind === 'single' ? 'radio' : 'checkbox'
    input.checked = old.selected.includes(i)
    add(label, 'span', option)
    return input
  })
  const label = add(fields, 'label', text ? '' : 'Comment (optional)', 'note')
  const note = add(label, 'textarea')
  note.setAttribute('aria-label', text ? 'Your answer' : 'Comment')
  note.rows = text ? 5 : 3
  note.maxLength = 1500
  note.value = old.note
  note.placeholder = text ? 'Write your response…' : 'What stood out?'
  const actions = add(form, 'div', null, 'actions')
  if (index > 0) button(actions, 'Back', () => show(index - 1))
  if (firstOpen() < 0) button(actions, 'Summary', () => show(-1))
  const last = packet.questions.every((item) => item.id === q.id || answered(item))
  const send = add(actions, 'button', last ? 'Save & review' : 'Save & continue', 'primary')
  send.type = 'submit'
  function update() {
    const ready =
      [...box.querySelectorAll('figure img')].every((img) => img.complete && img.naturalWidth > 0) &&
      !box.querySelector('figure button:disabled')
    send.disabled = !ready || (text ? !note.value.trim() : !choices.some((c) => c.checked))
  }
  form.addEventListener('evidence', update)
  update()
  form.oninput = () => {
    dirty = true
    update()
  }
  form.onsubmit = (e) => {
    e.preventDefault()
    if (send.disabled) return
    const selected = choices.flatMap((c, i) => (c.checked ? [i] : []))
    persist({ op: 'answer', id: q.id, answer: { selected, note: note.value.trim() } })
  }
}

function summary() {
  const panel = add(content, 'section', null, 'summary')
  add(panel, 'h2', packet.submitted ? 'Thank you for your feedback' : 'Review your answers')
  add(
    panel,
    'p',
    packet.submitted
      ? 'Your responses are saved. You can close this page.'
      : 'You can edit any answer before submitting. Submission is final.',
  )
  packet.questions.forEach((q, i) => {
    const card = add(panel, 'div', null, 'card')
    const line = add(card, 'div', null, 'line')
    add(line, 'h3', i + 1 + '. ' + q.prompt)
    if (!packet.submitted) button(line, 'Edit', () => show(i))
    const answer = packet.answers[q.id]
    if (answer.selected.length)
      add(card, 'p', answer.selected.map((n) => q.options[n]).join(' · '), 'done')
    if (answer.note) add(card, 'p', answer.note)
  })
  if (!packet.submitted)
    button(
      add(panel, 'div', null, 'actions'),
      'Submit feedback',
      () => persist({ op: 'submit' }),
      'primary',
    )
}

$('zoom').onclick = () => $('zoom').close()
$('reload').onclick = () => {
  if (!dirty || confirm('Reload and discard unsaved changes?')) load()
}
window.addEventListener('beforeunload', (e) => {
  if (dirty) {
    e.preventDefault()
    e.returnValue = true
  }
})
load()
