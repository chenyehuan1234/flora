import { ModelBrowse } from "./ModelBrowse"
import { tr } from "../i18n"
import { lazy, Suspense, useState } from "react"
import { Library, Adapters } from "./Library"
import { ArrowRight, Code2, ScanLine } from "lucide-react"
import { useApp, useJob, needsTrust, bytes, human, type Config } from "../api"
import {
  Heading,
  Field,
  Check,
  Choice,
  NumberField,
  Trust,
  JobNote,
  Spinner,
  Stat,
  ErrorNote,
} from "../components/ui"
const Editor = lazy(() => import("../components/ui/CodeEditor"))
type Report = import("../api").Schema["Report"]
export default function Models() {
  const { cfg, setConfig, trust, setTrust, session } = useApp()
  const { model: m } = cfg
  const job = useJob<Report>()
  const [shape, setShape] = useState(cfg.input_shape?.join(", ") || "")
  const [custom, save] = useState(m.code || session.scaffold)
  const [shapeError, setError] = useState("")
  const patch = (update: Partial<Config["model"]>) => {
    job.reset()
    setConfig({ model: { ...m, ...update } })
  }
  const switchProvider = (kind: Config["model"]["provider"]) => {
    if (kind === m.provider) return
    setTrust(false)
    const name = {
      native: "PetalNet",
      custom: "Custom model",
      timm: "resnet18",
      torchvision: "resnet18",
      transformers: "flora/tiny-bert",
    }[kind]
    if (kind === "transformers") setConfig({ augment: { ...cfg.augment, tokenizer: "byte" } })
    patch({
      provider: kind,
      name,
      code: kind === "custom" ? custom : "",
      pretrained: false,
      lora_rank: 0,
      freeze_backbone: false,
    })
  }
  const report = job.result
  function updateShape(s: string) {
    setShape(s)
    job.reset()
    const arr = s.trim()
      ? s
          .trim()
          .split(/[,\sx×]+/)
          .map(Number)
      : null
    if (arr?.some((x) => !Number.isInteger(x) || x <= 0)) {
      setError(tr("Enter positive dimensions, e.g. 1, 28, 28."))
      return
    }
    setError("")
    setConfig({ input_shape: arr })
  }
  return (
    <>
      <Heading
        label={tr("Model studio")}
        actions={
          <>
            <button
              className="btn"
              onClick={() => job.run({ kind: "preflight", config: cfg })}
              disabled={job.busy || !!shapeError || (needsTrust(cfg) && !trust)}
            >
              <ScanLine />
              {tr(" Dry run")}
            </button>
            <a className="primary" href="#train">
              {tr("Configure run ")}
              <ArrowRight />
            </a>
          </>
        }
      >
        {m.name || tr("Architecture")}
      </Heading>
      <ModelBrowse onChoose={job.reset} />
      <div className="split-work">
        <section className="stack">
          <h2>{tr("Architecture")}</h2>
          <Choice
            label={tr("Model library")}
            options={["native", "custom", "torchvision", "timm", "transformers"]}
            value={m.provider}
            set={switchProvider}
          />
          {m.provider !== "native" && (
            <Field label={tr("Model name")}>
              <input value={m.name} onChange={(e) => patch({ name: e.target.value })} />
            </Field>
          )}
          <Field
            label={tr("Input shape")}
            description={tr("Exclude batch. Leave blank to use the selected dataset.")}
          >
            <input
              className="num"
              placeholder="1, 28, 28"
              value={shape}
              onChange={(e) => updateShape(e.target.value)}
            />
          </Field>
          <ErrorNote message={shapeError} />
          <Field label={tr("Output classes")} description={tr("Leave blank for automatic detection.")}>
            <input
              type="number"
              min={2}
              value={m.classes ?? ""}
              placeholder={tr("Auto")}
              onChange={(e) => patch({ classes: e.target.value ? Number(e.target.value) : null })}
            />
          </Field>
          <Adapters model={m} patch={patch} />
          {needsTrust(cfg) && <Trust />}
          <p className="caption">
            {tr(
              "A dry run uses two synthetic examples in a separate Python process. Training uses your dataset and its transforms.",
            )}
          </p>
        </section>
        <section className="stack">
          {m.provider === "custom" ? (
            <>
              <div className="row between">
                <h2>model.py</h2>
                <button
                  className="link"
                  onClick={() => {
                    if (!confirm(tr("Replace the editor contents with PetalNet?"))) return
                    save(session.scaffold)
                    patch({ code: session.scaffold })
                    setTrust(false)
                  }}
                >
                  {tr("Restore scaffold")}
                </button>
              </div>
              <Suspense fallback={<Spinner />}>
                <Editor
                  language="python"
                  code={m.code}
                  set={(code) => {
                    save(code)
                    patch({ code })
                    setTrust(false)
                  }}
                />
              </Suspense>
            </>
          ) : m.provider !== "native" ? (
            <Library key={m.provider} model={m} patch={patch} />
          ) : (
            <div className="quiet-panel stack">
              <h2>{m.name}</h2>
              <p className="muted">
                {
                  {
                    PetalNet: tr("A compact convolutional classifier for image datasets."),
                    MeadowMLP: tr("A small dense classifier for numeric features or flattened images."),
                    ByteBloom: tr("A byte-level text embedding classifier."),
                    IrisMask: tr("A pixel-level classifier for semantic masks."),
                  }[m.name]
                }
              </p>
              <button className="btn fit" onClick={() => switchProvider("custom")}>
                <Code2 />
                {tr(" Write a custom model")}
              </button>
            </div>
          )}
          <JobNote {...job} />
          {report && (
            <>
              <h2>{tr("Dry-run report")}</h2>
              <div className="stats">
                <Stat name={tr("Parameters")}>{human(report.params)}</Stat>
                <Stat name={tr("Trainable")}>{human(report.trainable)}</Stat>
                <Stat name={tr("Batch memory")}>{bytes(report.estimated_bytes)}</Stat>
              </div>
              <div className="row between">
                <span className="num">
                  {report.input.join(" × ")} → {report.output.join(" × ")}
                </span>
                <span className="num">
                  {human(report.macs)} MACs · {human(report.flops)} FLOPs
                </span>
              </div>
              <p className="caption">{tr(report.note)}</p>
              <div className="table-area">
                <table>
                  <thead>
                    <tr>
                      <th>{tr("Layer")}</th>
                      <th>{tr("Type")}</th>
                      <th>{tr("Output")}</th>
                      <th>{tr("Params")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.layers.map((l, i) => (
                      <tr key={l.name + i}>
                        <td style={{ paddingLeft: Math.min(8, l.name.split(".").length - 1) * 11 }}>
                          {l.name}
                        </td>
                        <td>{l.type}</td>
                        <td className="num">{l.shape.join(" × ")}</td>
                        <td className="num">{human(l.params)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>
      </div>
    </>
  )
}
