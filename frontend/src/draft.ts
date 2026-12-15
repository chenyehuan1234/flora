import { api, useApp, type Config, type Session } from "./api"

function draftKey(session: Session) {
  return session.workspace_key ? "flora-draft-v1:" + session.workspace_key : null
}

export async function restoreDraft(session: Session) {
  const key = draftKey(session)
  if (!key) return session.defaults
  try {
    const value = localStorage.getItem(key)
    if (!value) return session.defaults
    return await api<Config>("/validate", JSON.parse(value), AbortSignal.timeout(2500))
  } catch {
    return session.defaults
  }
}

export function watchDraft(session: Session) {
  const key = draftKey(session)
  if (!key) return
  useApp.subscribe((state, previous) => {
    if (state.cfg === previous.cfg || !state.cfg?.name.trim()) return
    try {
      const value = JSON.stringify(state.cfg)
      // Store no credentials, approval state, or session token.
      localStorage.setItem(key, value)
    } catch {
      // Storage permissions must not break training on a local console.
    }
  })
}
