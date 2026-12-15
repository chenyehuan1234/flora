import { useState } from "react"
import { Search } from "lucide-react"
import { tr, optionLabel } from "../i18n"
import { useApp, useData, useJob, type Config, type Entry, type Schema } from "../api"
import { Choice, JobNote } from "../components/ui"

export const builtins = [
  { name: "PetalNet", kind: "image", description: "A compact convolutional classifier for image datasets." },
  {
    name: "MeadowMLP",
    kind: "tabular",
    description: "A small dense classifier for numeric features or flattened images.",
  },
  { name: "ByteBloom", kind: "text", description: "A byte-level text embedding classifier." },
  { name: "IrisMask", kind: "segmentation", description: "A pixel-level classifier for semantic masks." },
] as const

type Provider = Config["model"]["provider"]
const libraries = ["torchvision", "timm", "transformers"] as const

export function compatible(entry: Entry, model: Config["model"]) {
  if (model.provider === "custom") return null
  if (model.provider === "native") {
    if (model.name === "MeadowMLP" && entry.kind === "image") return true
    return builtins.find((item) => item.name === model.name)?.kind === entry.kind
  }
  return entry.kind === (model.provider === "transformers" ? "text" : "image")
}

export function chooseModel(provider: Provider, name: string) {
  const { cfg, session, setConfig, setTrust } = useApp.getState()
  if (cfg.model.provider === provider && cfg.model.name === name) return true
  if (
    cfg.model.provider === "custom" &&
    cfg.model.code &&
    !confirm(tr("Switch away from this custom model? Save a preset first if you want to keep this code."))
  )
    return false
  // Keep dataset augmentations; adjust only a tokenizer owned by the library choice.
  const tokenizer = provider === "transformers" && name !== "flora/tiny-bert" ? name : "byte"
  setConfig({
    model: { ...session.defaults.model, provider, name },
    loss: cfg.loss === "custom" ? session.defaults.loss : cfg.loss,
    augment: { ...cfg.augment, tokenizer },
  })
  setTrust(false)
  return true
}

export function ModelFit() {
  const model = useApp((s) => s.cfg.model)
  const id = useApp((s) => s.cfg.dataset)
  const { data } = useData()
  const entry = data?.find((d) => d.id === id)
  if (!entry) return null
  const fit = compatible(entry, model)
  return (
    <p className="caption model-fit">
      {entry.name} · {optionLabel(entry.kind)} ·{" "}
      {fit === true
        ? tr("Fits this dataset")
        : fit === null
          ? tr("Use a dry run to check custom compatibility")
          : tr("Different input type. Check the transforms or choose a recommended model.")}
    </p>
  )
}

export function ModelBrowse({ onChoose }: { onChoose?: () => void }) {
  const model = useApp((s) => s.cfg.model)
  const id = useApp((s) => s.cfg.dataset)
  const { data } = useData()
  const active = data?.find((d) => d.id === id)
  const [query, setQuery] = useState("")
  const [library, setLibrary] = useState<(typeof libraries)[number]>("torchvision")
  const matches = useJob<Schema["Catalog"]>()
  const visible = builtins.filter(
    (b) => !query.trim() || b.name.toLowerCase().includes(query.trim().toLowerCase()),
  )
  const choose = (provider: Provider, name: string) => {
    if (chooseModel(provider, name)) onChoose?.()
  }
  return (
    <section className="stack compact model-browser">
      <div className="row between">
        <h2>{tr("Browse models")}</h2>
        <span className="caption">
          {tr("Selected model")}: <strong>{model.name}</strong>
        </span>
      </div>
      <ModelFit />
      <div className="model-shelf" aria-label={tr("Built-in models")}>
        {visible.map((item) => (
          <button
            key={item.name}
            className="model-card"
            type="button"
            aria-label={item.name}
            aria-pressed={model.provider === "native" && model.name === item.name}
            onClick={() => choose("native", item.name)}
          >
            <strong>{item.name}</strong>
            <span>{tr(item.description)}</span>
            {item.kind === active?.kind && <small>{tr("Recommended for this dataset")}</small>}
          </button>
        ))}
      </div>
      {!visible.length && <small>{tr("No matching built-in models. Try searching a library.")}</small>}
      <form
        className="model-search"
        onSubmit={(e) => {
          e.preventDefault()
          matches.run({ kind: "catalog", provider: library, query: query.trim() })
        }}
      >
        <input
          type="search"
          aria-label={tr("Search models")}
          placeholder={tr("Model name or architecture")}
          value={query}
          onChange={(e) => {
            setQuery(e.target.value)
            matches.reset()
          }}
        />
        <Choice
          label={tr("Search in library")}
          options={libraries}
          value={library}
          set={(provider) => {
            setLibrary(provider)
            matches.reset()
          }}
        />
        <button className="btn" type="submit" disabled={matches.busy}>
          <Search />
          {tr("Search library")}
        </button>
      </form>
      <JobNote {...matches} />
      {matches.result && (
        <div className="model-picker" aria-label={tr("Model search results")}>
          {!matches.result.models.length && <small>{tr("No matching library models.")}</small>}
          {matches.result.models.map((name) => (
            <button
              key={name}
              type="button"
              className="btn"
              aria-pressed={model.provider === library && model.name === name}
              onClick={() => choose(library, name)}
            >
              {name}
            </button>
          ))}
        </div>
      )}
    </section>
  )
}
