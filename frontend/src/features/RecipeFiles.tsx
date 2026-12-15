import { useRef, useState } from "react"
import { parse, stringify } from "yaml"
import { api, msg, type Config } from "../api"
import { tr } from "../i18n"
import { ErrorNote } from "../components/ui"

const maximum = 512 * 1024

export default function RecipeFiles({
  config,
  apply,
  disabled,
}: {
  config: Config
  apply: (config: Config) => void
  disabled: boolean
}) {
  const input = useRef<HTMLInputElement>(null)
  const [busy, mark] = useState(false)
  const [error, fail] = useState("")
  async function load(file: File) {
    mark(true)
    fail("")
    try {
      if (file.size > maximum) throw Error(tr("Choose a YAML recipe smaller than 512 KiB."))
      const value = await api<Config>("/validate", parse(await file.text(), { maxAliasCount: 32 }))
      if (!confirm(tr("Replace the current draft with this recipe? No training will start."))) return
      apply(value)
    } catch (e) {
      fail(msg(e))
    } finally {
      mark(false)
    }
  }
  async function download() {
    mark(true)
    fail("")
    try {
      const validated = await api<Config>("/validate", config)
      const uri = URL.createObjectURL(new Blob([stringify(validated)], { type: "application/yaml" }))
      const link = document.createElement("a")
      link.download = "flora-recipe.yaml"
      link.href = uri
      link.click()
      window.setTimeout(() => URL.revokeObjectURL(uri), 1000)
    } catch (e) {
      fail(msg(e))
    } finally {
      mark(false)
    }
  }
  return (
    <div className="stack compact">
      <div className="row">
        <button type="button" className="link" disabled={busy} onClick={() => input.current?.click()}>
          {tr("Open YAML recipe")}
        </button>
        <button type="button" className="link" disabled={busy || disabled} onClick={download}>
          {tr("Save YAML recipe")}
        </button>
        <input
          type="file"
          ref={input}
          hidden
          accept=".yaml,.yml,application/yaml"
          aria-label={tr("Recipe file")}
          onChange={(e) => {
            const file = e.target.files?.[0]
            e.target.value = ""
            if (file) void load(file)
          }}
        />
      </div>
      <small className="caption">
        {tr("The same recipe works with the CLI. Check the dataset and device before training.")}
      </small>
      <ErrorNote message={error} />
    </div>
  )
}
