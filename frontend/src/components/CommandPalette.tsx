import { useEffect, useState } from "react"
import { Search } from "lucide-react"
import { goto } from "../api"
import { tr } from "../i18n"
import { Drawer } from "./ui"

const entries = [
  ["", "Overview"],
  ["datasets", "Datasets"],
  ["models", "Models"],
  ["train", "Train"],
  ["experiments", "Experiments"],
  ["playground", "Playground"],
  ["system", "System"],
] as const

export default function CommandPalette() {
  const [opened, set] = useState(false)
  const [term, edit] = useState("")
  const [index, highlight] = useState(0)
  const show = () => {
    edit("")
    highlight(0)
    set(true)
  }
  const results = entries.filter(([id, label]) =>
    (id + " " + label + " " + tr(label)).toLowerCase().includes(term.trim().toLowerCase()),
  )
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        e.isComposing ||
        e.repeat ||
        e.altKey ||
        e.shiftKey ||
        !(e.ctrlKey || e.metaKey) ||
        e.key.toLowerCase() !== "k"
      )
        return
      e.preventDefault()
      show()
    }
    window.addEventListener("keydown", key)
    return () => window.removeEventListener("keydown", key)
  }, [])
  function navigate(route: string) {
    set(false)
    goto(route)
  }
  return (
    <>
      <button
        type="button"
        className="icon quick-navigation"
        aria-label={tr("Quick navigation")}
        title={tr("Quick navigation") + " · Ctrl/⌘ K"}
        onClick={show}
      >
        <Search size={16} />
      </button>
      <Drawer title={tr("Quick navigation")} open={opened} set={set}>
        <input
          type="search"
          autoFocus
          aria-label={tr("Find a workspace")}
          value={term}
          onChange={(e) => {
            edit(e.target.value)
            highlight(0)
          }}
          onKeyDown={(e) => {
            if (e.nativeEvent.isComposing || !results.length) return
            if (e.key === "ArrowDown" || e.key === "ArrowUp") {
              e.preventDefault()
              highlight((index + (e.key === "ArrowDown" ? 1 : results.length - 1)) % results.length)
            }
            if (e.key === "Enter") {
              e.preventDefault()
              navigate(results[index][0])
            }
          }}
        />
        <div className="stack compact command-list">
          {results.map(([id, label], i) => (
            <button
              key={id}
              className={i === index ? "selected" : ""}
              type="button"
              onClick={() => navigate(id)}
            >
              {tr(label)}
            </button>
          ))}
          {!results.length && <p className="caption">{tr("No matching workspace")}</p>}
        </div>
      </Drawer>
    </>
  )
}
