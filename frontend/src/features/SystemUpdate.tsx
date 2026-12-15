import { useEffect, useState } from "react"
import { api, msg, type Schema } from "../api"
import { tr, useLanguage } from "../i18n"

type Update = Schema["UpdateStatus"]

export default function SystemUpdate() {
  useLanguage((s) => s.language)
  const [state, setState] = useState<Update>()
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState("")
  const [expectVersion, setExpectVersion] = useState("")
  useEffect(() => {
    const lifecycle = new AbortController()
    api<Update>("/system/update", undefined, lifecycle.signal).then(setState, () => {})
    return () => lifecycle.abort()
  }, [])

  useEffect(() => {
    if (!expectVersion) return
    const controller = new AbortController()
    let tries = 0
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      try {
        const info = await api<Update>("/system/update", undefined, controller.signal)
        if (controller.signal.aborted) return
        if (info.current === expectVersion) {
          window.location.reload()
          return
        }
        if (info.last_error) {
          setNotice(tr(info.last_error))
          setExpectVersion("")
          setBusy(false)
          return
        }
      } catch {
        /* The local server is briefly offline during restart. */
      }
      if (controller.signal.aborted) return
      if (++tries < 70) timer = setTimeout(poll, 1100)
      else {
        setExpectVersion("")
        setBusy(false)
      }
    }
    timer = setTimeout(poll, 1200)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [expectVersion])

  async function check() {
    setBusy(true)
    setNotice("")
    try {
      const result = await api<Update>("/system/update/check", {})
      setState(result)
      if (!result.available) setNotice(tr("Flora is up to date."))
    } catch (err) {
      setNotice(tr(msg(err)))
    } finally {
      setBusy(false)
    }
  }

  async function install() {
    if (
      !state?.available ||
      !confirm(
        tr("Install the signed update and restart Flora? Your workspace and Python environment stay in place."),
      )
    )
      return
    setBusy(true)
    setNotice(tr("Checking the signature and downloading the update…"))
    try {
      await api<Update>("/system/update/install", { version: state.available })
      setNotice(tr("Flora is restarting. Reload this page in a moment."))
      setExpectVersion(state.available)
    } catch (err) {
      setNotice(tr(msg(err)))
      setBusy(false)
    }
  }

  return (
    <section className="quiet-panel stack compact flora-update" aria-label={tr("App updates")}>
      <div className="row between wrap">
        <div>
          <h2>{tr("App updates")}</h2>
          {state && <p className="caption num">Flora {state.current}</p>}
        </div>
        <div className="row wrap">
          {state?.available && state.supported && (
            <button className="primary" type="button" disabled={busy} onClick={install}>
              {tr("Install version ")}
              {state.available}
            </button>
          )}
          <button className="btn" type="button" disabled={busy} onClick={check}>
            {tr("Check for updates")}
          </button>
        </div>
      </div>
      <p className="caption" role="status">
        {notice ||
          (state?.last_error
            ? tr(state.last_error)
            : state?.available
              ? tr("New version: ") +
                state.available +
                (state.supported ? "" : " · " + tr("In-app installation is available in the Windows launcher."))
              : tr("Signed releases only. Nothing installs automatically."))}
      </p>
    </section>
  )
}
