import { useEffect, useState } from "react"
import { ScanLine } from "lucide-react"
import { tr } from "../i18n"
import { human, needsTrust, useApp, useData, useJob, type Schema } from "../api"
import { JobNote } from "../components/ui"

export function FirstRun() {
  return (
    <section className="first-guide" aria-label={tr("First training guide")}>
      <a href="#datasets">
        <span className="num">01</span>
        <strong>{tr("Choose data")}</strong>
        <small>{tr("Start with Digits, or index your own files.")}</small>
      </a>
      <a href="#models">
        <span className="num">02</span>
        <strong>{tr("Choose a model")}</strong>
        <small>{tr("Use a recommended model or browse the library.")}</small>
      </a>
      <a href="#train">
        <span className="num">03</span>
        <strong>{tr("Review and train")}</strong>
        <small>{tr("Check the input, then start a local run.")}</small>
      </a>
    </section>
  )
}

export function ComposerCheck({ disabled }: { disabled: boolean }) {
  const { cfg, trust } = useApp()
  const { data } = useData()
  const dataset = data?.find((d) => d.id === cfg.dataset)
  const report = useJob<Schema["Report"]>()
  const { reset, run } = report
  const key = JSON.stringify([cfg.dataset, cfg.model, cfg.augment, cfg.input_shape, cfg.batch_size])
  useEffect(() => {
    reset()
  }, [key, reset])
  const [at, record] = useState("")
  return (
    <section className="stack compact">
      <div className="row between">
        <div>
          <h3>{tr("Review before training")}</h3>
          <small>
            {dataset?.name ?? tr("No dataset selected")} → {cfg.model.name}
          </small>
        </div>
        <button
          type="button"
          className="btn fit"
          disabled={disabled || !dataset || report.busy || (needsTrust(cfg) && !trust)}
          onClick={() => {
            record(key)
            run({ kind: "preflight", config: cfg })
          }}
        >
          <ScanLine />
          {tr("Check input")}
        </button>
      </div>
      {at === key && <JobNote {...report} />}
      {at === key && report.result && (
        <p className="caption" role="status">
          <span>{tr("Preflight passed")}</span> · {human(report.result.params)} {tr("Parameters")} ·{" "}
          {report.result.output.join(" × ")}
        </p>
      )}
    </section>
  )
}
