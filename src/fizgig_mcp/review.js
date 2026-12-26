'use strict'
const ReviewUI = (() => {
  const $ = (id) => document.getElementById(id)
  const EXPIRED = 'Link expired or host unavailable. Reload to reconnect.'
  function add(parent, tag, text, cls) {
    const n = document.createElement(tag)
    if (text != null) n.textContent = text
    if (cls) n.className = cls
    parent.append(n)
    return n
  }

  function say(text, bad) {
    $('status').textContent = text
    $('status').classList.toggle('bad', !!bad)
  }

  function enlarge(img) {
    const dialog = $('zoom')
    if (dialog.open) return
    const big = dialog.querySelector('img')
    big.src = img.src
    big.alt = img.alt + ', enlarged'
    dialog.showModal()
  }

  async function read() {
    const res = await fetch('data', { cache: 'no-store', credentials: 'same-origin' })
    if (!res.ok) throw Error('Unavailable')
    return res.json()
  }

  // A revision belongs to the data rendered on screen. Never replay an ambiguous save.
  function session(render) {
    let state,
      busy = false,
      blocked = false
    function stop(message) {
      blocked = true
      $('conflict').hidden = false
      say(message, true)
      return false
    }
    async function refresh() {
      const next = await read()
      const status = render(next)
      state = next
      blocked = false
      $('conflict').hidden = true
      say(status || 'Saved')
      return true
    }
    async function load() {
      if (busy) return false
      busy = true
      try {
        return await refresh()
      } catch {
        return stop(EXPIRED)
      } finally {
        busy = false
      }
    }
    async function save(change) {
      if (busy || blocked || !state) return false
      busy = true
      say('Saving…')
      try {
        const res = await fetch('save', {
          method: 'POST',
          credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...change, csrf: state.csrf, revision: state.revision }),
        })
        if (res.status === 409) return stop('Review changed. Reload to continue.')
        if (res.status === 403 || res.status === 404) return stop(EXPIRED)
        if (!res.ok) {
          if (res.status >= 500) return stop('Check the saved state before continuing.')
          const out = await res.json()
          const message = out.error || 'Could not save.'
          say(message, true)
          return message
        }
        return await refresh()
      } catch {
        return stop('Save status unknown. Reload before continuing.')
      } finally {
        busy = false
      }
    }
    return { load, save }
  }
  return { $, add, say, read, session, enlarge }
})()
