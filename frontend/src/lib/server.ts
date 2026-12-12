import { useSyncExternalStore } from 'react'

/**
 * Whether the API is up, and the notice shown when someone asks for something while it
 * is still starting.
 *
 * On free hosting the API sleeps when nobody uses it. The page wakes it as it loads, and
 * nothing is shown while the visitor only reads. When they do something that needs the
 * API (open or write a ticket, score a file, vote, open Monitoring) and it has not
 * answered within 1.5 seconds, the "starting" notice appears; once the API answers it
 * turns into a short "ready" notice. When the API is already up, nothing is shown.
 */
export type ServerNotice = 'starting' | 'ready' | null

const READY_NOTICE_MS = 5000
/** An API that is up answers well within this, so no notice flashes on a fast reply. */
const STARTING_AFTER_MS = 1500

let ready = false
let notice: ServerNotice = null
let clearTimer = 0
let startingTimer = 0
const listeners = new Set<() => void>()

function show(next: ServerNotice) {
  window.clearTimeout(clearTimer)
  notice = next
  if (next === 'ready') clearTimer = window.setTimeout(() => show(null), READY_NOTICE_MS)
  listeners.forEach((listener) => listener())
}

/** Called by the health check with each answer, or with false when it fails. */
export function setServerReady(value: boolean) {
  ready = value
  if (value) window.clearTimeout(startingTimer)
  if (value && notice === 'starting') show('ready')
  else if (!value && notice === 'ready') show(null)
}

/** Called right before an action the visitor asked for sends a request to the API. */
export function needServer() {
  if (ready || notice === 'starting') return
  window.clearTimeout(startingTimer)
  startingTimer = window.setTimeout(() => {
    if (!ready) show('starting')
  }, STARTING_AFTER_MS)
}

export function dismissServerNotice() {
  show(null)
}

/** Back to the state of a fresh page: the API not known to be up, no notice. For tests. */
export function resetServer() {
  ready = false
  window.clearTimeout(startingTimer)
  if (notice !== null) show(null)
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export function useServerNotice(): ServerNotice {
  return useSyncExternalStore(
    subscribe,
    () => notice,
    () => null,
  )
}
