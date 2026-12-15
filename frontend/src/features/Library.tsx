import { tr } from "../i18n"
import { useState } from "react"
import { Search } from "lucide-react"
import { useApp, useJob, human, type Config, type Schema } from "../api"
import { Field, JobNote, Check, NumberField } from "../components/ui"
type Recipe = Config["model"]
type Props = { model: Recipe; patch: (v: Partial<Recipe>) => void }
export function Library({ model: m, patch }: Props) {
  const [term, query] = useState("")
  const job = useJob<Schema["Catalog"]>()
  const { cfg, setConfig } = useApp()
  const text = m.provider === "transformers"
  function select(name: string) {
    patch({ name, pretrained: false })
    if (text) setConfig({ augment: { ...cfg.augment, tokenizer: name === "flora/tiny-bert" ? "byte" : name } })
  }
  function search(remote = false) {
    if (m.provider === "custom") return
    job.run({ kind: "catalog", provider: m.provider, query: (remote ? "hub:" : "") + term })
  }
  return (
    <section className="stack">
      <div className="row between">
        <h2>
          {m.provider} {tr("library")}
        </h2>
      </div>
      <form
        className="search-line"
        onSubmit={(e) => {
          e.preventDefault()
          search()
        }}
      >
        <input
          type="search"
          placeholder={text ? tr("Search BERT or another ID") : tr("Filter by architecture")}
          value={term}
          onChange={(e) => query(e.target.value)}
          aria-label={tr("Filter library")}
        />
        <button className="btn" disabled={job.busy}>
          <Search />
          {tr(" Browse")}
        </button>
      </form>
      {text && (
        <button className="link fit" disabled={job.busy || !term.trim()} onClick={() => search(true)}>
          {tr("Search Hugging Face Hub online")}
        </button>
      )}
      <JobNote {...job} />
      {job.result && (
        <>
          <small>
            {human(job.result.total)}
            {tr(" matches · showing ")}
            {job.result.models.length}
          </small>
          <div className="model-picker">
            {job.result.models.map((n) => (
              <button className={m.name === n ? "selected" : ""} key={n} onClick={() => select(n)}>
                {n}
              </button>
            ))}
          </div>
        </>
      )}
      <p className="caption">
        {text
          ? tr(
              "Select a text dataset. Flora’s tiny BERT uses byte tokens and is fully offline. Hub models may fetch a config and tokenizer, even without pretrained weights.",
            )
          : tr(
              "Use an image dataset. Adapt resize, channels, mean and standard deviation to match the chosen model in Datasets → Transforms.",
            )}
      </p>
      {text && (
        <Field label={tr("Tokenizer")}>
          <input
            value={cfg.augment.tokenizer}
            onChange={(e) => setConfig({ augment: { ...cfg.augment, tokenizer: e.target.value } })}
          />
        </Field>
      )}
      <Check
        label={tr("Use pretrained weights")}
        disabled={m.name === "flora/tiny-bert"}
        value={m.pretrained}
        set={(pretrained) => patch({ pretrained })}
      />
    </section>
  )
}
export function Adapters({ model: m, patch }: Props) {
  return (
    <details>
      <summary>{tr("Fine-tuning")}</summary>
      <div className="stack compact">
        <Check
          label={tr("Freeze backbone")}
          value={m.freeze_backbone || !!m.lora_rank}
          disabled={!!m.lora_rank}
          set={(freeze_backbone) => patch({ freeze_backbone })}
        />
        <NumberField
          min={0}
          max={128}
          label={tr("LoRA rank · 0 off")}
          value={m.lora_rank}
          set={(lora_rank) => patch({ lora_rank })}
        />
        <small>
          {tr(
            "With LoRA, only the head and the low-rank updates are optimized. Custom models must expose a named head.",
          )}
        </small>
      </div>
    </details>
  )
}
