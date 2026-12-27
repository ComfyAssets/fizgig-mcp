'use strict'
const { $, add, read } = ReviewUI
let active = 0,
  previous = '',
  anchor = null,
  records = []
const fmt = (v) => (v == null ? '—' : v.toFixed(2))
function show(tile) {
  const first = anchor || tile
  const same = first === tile
  $('caption').textContent = first.label + (same ? '' : '   /   ' + tile.label)
  $('base').src = first.image + '.png'
  $('over').hidden = same
  if (same) $('over').removeAttribute('src')
  else $('over').src = tile.image + '.png'
  $('blend').hidden = same
  $('blend').value = 50
  $('blend').oninput()
  $('viewer').showModal()
}
$('close').onclick = () => $('viewer').close()
$('blend').oninput = () => ($('over').style.clipPath = 'inset(0 0 0 ' + $('blend').value + '%)')
// Storage can be full or blocked. Report it on the control and leave its state unchanged.
function keep(control, change) {
  try {
    change()
    control.setCustomValidity('')
  } catch {
    control.setCustomValidity('Browser storage unavailable')
    control.reportValidity()
  }
}
function render() {
  const d = records[active],
    root = $('main')
  root.replaceChildren()
  $('tabs').replaceChildren()
  records.forEach((r, i) => {
    const b = add($('tabs'), 'button', r.mode + ' · ' + r.key.slice(4, 10), i === active ? 'active' : '')
    b.onclick = () => {
      active = i
      anchor = null
      render()
    }
  })
  add(
    root,
    'h1',
    (d.family === 'moss_image' ? 'MOSS-Image' : d.family.replaceAll('_', ' ')) +
      ' / ' +
      (d.suite || (d.mode === 'royale' ? 'LoRA Royale' : 'Studio sweep')),
  )
  const live = ['running', 'submitted'].includes(d.state)
  $('status').textContent =
    d.state.toUpperCase() +
    ' · ' +
    d.completed +
    ' / ' +
    d.total +
    ' ' +
    (d.mode === 'royale' ? 'batches' : 'pairs')
  const progress = add(root, 'progress')
  progress.max = d.total
  progress.value = d.completed
  if (live)
    add(
      root,
      'p',
      'Updating every 5 seconds. Only verified results appear.' +
        (d.progress ? ' Batch progress ' + d.progress.join(' / ') : ''),
    )
  add(
    root,
    'p',
    'Similarity × 100. Prefer higher triggered likeness and lower plain-prompt similarity. A dash means unavailable.',
  )
  if (d.damaged_snapshots)
    add(
      root,
      'p',
      d.damaged_snapshots +
        ' snapshot(s) missing or corrupt. ' +
        ({
          royale: 'Scores withheld; re-run before ranking or selecting finalists.',
          sweep: 'Ranking withheld; re-run before ranking.',
        }[d.mode] || 'Re-run to replace the evidence.'),
      'down',
    )
  if (d.flagged_pairs?.length)
    add(
      root,
      'p',
      'Review pairs ' +
        d.flagged_pairs.join(', ') +
        '. Check both images for cropped faces, other people or missing scores. The table shows raw single-person averages.',
      'down',
    )
  const c = d.calibration
  if (c)
    add(
      root,
      'p',
      'Training photos · ' +
        c.scored +
        ' scored · median ' +
        fmt(c.median) +
        ' · middle half ' +
        fmt(c.p25) +
        ' – ' +
        fmt(c.p75),
    )
  if (d.table.length && d.state === 'complete') {
    const table = add(add(root, 'div', null, 'roll'), 'table'),
      h = add(table, 'tr')
    for (const title of ['Epoch', 'Triggered', 'Plain', 'Difference', 'vs. training median'])
      add(h, 'th', title)
    for (const row of d.table) {
      const tr = add(table, 'tr')
      add(tr, 'td', row.epoch)
      for (const k of ['trigger', 'class', 'separation', 'vs_training_median'])
        add(
          tr,
          'td',
          fmt(row[k]),
          k === 'separation' && row[k] != null ? (row[k] > 0 ? 'up' : 'down') : '',
        )
    }
  }
  const nav = add(root, 'nav'),
    navText = add(nav, 'p'),
    unpin = add(nav, 'button', 'Unpin'),
    pins = []
  function updatePins() {
    navText.textContent = anchor
      ? 'Pinned ' + anchor.label + '. Click a picture to compare.'
      : 'Click to enlarge. Pin a picture to compare it with another.'
    unpin.hidden = !anchor
    for (const [btn, t] of pins) btn.textContent = anchor?.image === t.image ? 'Pinned' : 'Pin'
  }
  unpin.onclick = () => {
    anchor = null
    updatePins()
  }
  for (const g of d.groups) {
    const sec = add(root, 'section')
    add(sec, 'h2', g.title)
    add(sec, 'p', g.hint)
    const grid = add(sec, 'div', null, 'grid')
    grid.style.setProperty('--columns', Math.min(6, g.tiles.length))
    for (const t of g.tiles) {
      const card = add(grid, 'article'),
        btn = add(card, 'button', null, 'tile'),
        img = add(btn, 'img')
      img.src = t.image + '.png'
      img.alt = g.title + ' ' + t.label
      btn.onclick = () => show(t)
      const bar = add(card, 'div')
      add(bar, 'span', t.label)
      add(bar, 'b', fmt(t.value))
      const tools = add(card, 'div'),
        pin = add(tools, 'button', 'Pin')
      pins.push([pin, t])
      pin.onclick = () => {
        anchor = anchor?.image === t.image ? null : t
        updatePins()
      }
      try {
        const key = 'fg:' + d.key + ':' + g.title + ':' + t.label + ':' + t.image,
          star = add(tools, 'button', localStorage.getItem(key) ? '★' : '☆', 'star')
        star.setAttribute('aria-label', 'Favorite ' + t.label)
        star.onclick = () =>
          keep(star, () => {
            if (localStorage.getItem(key)) {
              localStorage.removeItem(key)
              star.textContent = '☆'
            } else {
              localStorage.setItem(key, '1')
              star.textContent = '★'
            }
          })
        const notes = add(card, 'textarea')
        notes.rows = 1
        notes.placeholder = 'Add note…'
        notes.setAttribute('aria-label', t.label + ' note')
        notes.value = localStorage.getItem(key + ':note') || ''
        notes.oninput = () =>
          keep(notes, () => localStorage.setItem(key + ':note', notes.value))
      } catch {
        add(card, 'small', 'Browser storage unavailable.')
      }
    }
  }
  updatePins()
}
async function refresh() {
  try {
    const next = await read()
    const s = JSON.stringify(next)
    if (
      (s !== previous || $('status').textContent.startsWith('Offline')) &&
      document.activeElement?.tagName !== 'TEXTAREA'
    ) {
      records = next
      render()
      previous = s
    }
    if (records.length && records.every((d) => !['submitted', 'running'].includes(d.state))) return
  } catch {
    $('status').textContent = 'Offline · check the link or session expiry'
  }
  setTimeout(refresh, 5000)
}
refresh()
