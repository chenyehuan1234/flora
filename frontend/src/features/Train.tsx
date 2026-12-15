import RecipeFiles from "./RecipeFiles"
import { ComposerCheck } from "./FirstRun"
import { ModelBrowse, ModelFit } from "./ModelBrowse"
import { tr } from "../i18n"
import { selectDataset } from "./data/selectDataset"
import { lazy, Suspense, useEffect, useRef, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { stringify, parse } from "yaml"
import Compute from "./Compute"
import { SweepButton } from "./search/Sweep"
import { Save, Play, RotateCcw, SlidersHorizontal } from "lucide-react"
import { useApp, useData, api, client, needsTrust, msg, goto, type Config, type Schema, type Run } from "../api"
import { Heading, Field, NumberField, Choice, Check, Trust, Spinner, ErrorNote, Drawer } from "../components/ui"
const Editor = lazy(() => import("../components/ui/CodeEditor"))
type Preset = Schema["Preset"]
export default function Train() {
  const { cfg: c, setConfig, setTrust, session, trust, say } = useApp()
  const data = useData(),
    presets = useQuery({ queryKey: ["presets"], queryFn: () => api<Preset[]>("/presets") })
  const [choosingModel, showModels] = useState(false)
  const [approval, setApproval] = useState("")
  const confirmed = c.backend.kind !== "local" && approval === JSON.stringify(c)
  const [busy, setBusy] = useState(false),
    [err, error] = useState(""),
    [presetOpen, open] = useState(false)
  const [presetName, setName] = useState(""),
    [yaml, setYaml] = useState(() => stringify(c)),
    [editing, setEditing] = useState(false)
  const [invalid, invalidYaml] = useState(""),
    [syncing, sync] = useState(false)
  const seq = useRef(0)
  const matched = useRef(c)
  useEffect(() => {
    if (matched.current === c) return
    matched.current = c
    if (!editing) {
      setYaml(stringify(c))
      invalidYaml("")
      seq.current++
      sync(false)
    }
  }, [c, editing])
  function apply(cfg: Config) {
    setConfig(cfg)
    setTrust(false)
    setYaml(stringify(cfg))
    seq.current++
    sync(false)
    invalidYaml("")
    setEditing(false)
  }
  async function updateYaml(text: string) {
    setYaml(text)
    const ticket = ++seq.current
    sync(true)
    try {
      const parsed = parse(text)
      const valid = await api<Config>("/validate", parsed)
      if (ticket !== seq.current) return
      invalidYaml("")
      if (valid.model.code !== c.model.code || valid.augment.hook !== c.augment.hook) setTrust(false)
      setConfig(valid)
    } catch (e) {
      if (ticket === seq.current) invalidYaml(msg(e))
    } finally {
      if (ticket === seq.current) sync(false)
    }
  }
  async function launch() {
    setBusy(true)
    error("")
    try {
      const run = await api<Run>("/runs", { config: c, trust_code: trust, confirm_remote: confirmed })
      await client.invalidateQueries({ queryKey: ["runs"] })
      goto("experiments/" + run.id)
    } catch (e) {
      error(msg(e))
    } finally {
      setBusy(false)
    }
  }
  async function save() {
    try {
      await api("/presets", { name: presetName, config: c })
      await presets.refetch()
      say(tr("Saved ") + presetName)
      open(false)
    } catch (e) {
      error(msg(e))
    }
  }
  const disabled =
    (c.backend.kind !== "local" && !confirmed) ||
    busy ||
    !!invalid ||
    syncing ||
    (needsTrust(c) && !trust) ||
    !data.data?.some((d) => d.id === c.dataset)
  return (
    <>
      <Heading
        label={tr("Experiment composer")}
        actions={
          <>
            <button className="link" onClick={() => open(true)}>
              <Save />
              {tr(" Presets")}
            </button>
            <SweepButton disabled={disabled} />
            <button className="primary" disabled={disabled} onClick={launch}>
              {busy ? <Spinner /> : <Play />}
              {tr(" Start run")}
            </button>
          </>
        }
      >
        {tr("Train")}
      </Heading>
      {data.data && !data.data.some((d) => d.id === c.dataset) && (
        <ErrorNote
          message={tr(
            "This recipe references a dataset not found here. Select a local dataset before training.",
          )}
        />
      )}
      <ErrorNote message={err} />
      <div className="row between">
        <small className="caption">{tr("Your draft is kept in this browser for this workspace.")}</small>
        <button
          type="button"
          className="link"
          onClick={() => {
            if (confirm(tr("Reset the draft? Saved presets and completed runs stay unchanged.")))
              apply(session.defaults)
          }}
        >
          {tr("Reset draft")}
        </button>
      </div>
      <div className="composer">
        <section className="stack">
          <h2>{tr("Experiment")}</h2>
          <ComposerCheck disabled={!!invalid || syncing} />
          <div className="fields">
            <Field label={tr("Run name")}>
              <input value={c.name} onChange={(e) => setConfig({ name: e.target.value })} />
            </Field>
            <Field label={tr("Dataset")}>
              <select
                aria-label={tr("Dataset")}
                value={c.dataset}
                onChange={(e) => {
                  const target = data.data?.find((d) => d.id === e.target.value)
                  if (target) selectDataset(target)
                }}
              >
                {data.data?.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {d.count.toLocaleString()}
                  </option>
                ))}
              </select>
            </Field>
            <div className="field">
              <span>{tr("Model")}</span>
              <div className="row">
                <a className="model-link" href="#models">
                  {c.model.name} <SlidersHorizontal size={15} />
                </a>
                <button className="link" type="button" onClick={() => showModels(true)}>
                  {tr("Change model")}
                </button>
              </div>
              <ModelFit />
            </div>
            <Choice
              label={tr("Loss")}
              value={c.loss}
              set={(loss) => setConfig({ loss })}
              options={["cross_entropy", "nll", "mse", "custom"]}
            />
            <Choice
              label={tr("Optimizer")}
              value={c.optimizer}
              set={(optimizer) => setConfig({ optimizer })}
              options={["adamw", "adam", "sgd"]}
            />
            <Choice
              label={tr("Scheduler")}
              value={c.scheduler}
              set={(scheduler) => setConfig({ scheduler })}
              options={["cosine", "step", "none"]}
            />
            <NumberField label={tr("Learning rate")} value={c.lr} min={0} set={(lr) => setConfig({ lr })} />
            <NumberField
              label={tr("Batch size")}
              value={c.batch_size}
              min={1}
              set={(batch_size) => setConfig({ batch_size })}
            />
            <NumberField
              label={tr("Epochs")}
              value={c.epochs}
              min={1}
              set={(epochs) => setConfig({ epochs })}
            />
            <NumberField label={tr("Seed")} value={c.seed} min={0} set={(seed) => setConfig({ seed })} />
          </div>
          <details>
            <summary>{tr("Precision & optimization")}</summary>
            <div className="fields">
              <Choice
                label="AMP"
                value={c.amp}
                set={(amp) => setConfig({ amp })}
                options={["off", "bf16", "fp16"]}
              />
              <NumberField
                label={tr("Accumulate batches")}
                value={c.accumulate}
                min={1}
                set={(accumulate) => setConfig({ accumulate })}
              />
              <NumberField
                label={tr("Gradient clip · 0 off")}
                value={c.clip}
                min={0}
                set={(clip) => setConfig({ clip })}
              />
              <NumberField
                label={tr("EMA decay · 0 off")}
                value={c.ema}
                min={0}
                max={0.999999}
                set={(ema) => setConfig({ ema })}
              />
              <NumberField
                label={tr("Weight decay")}
                value={c.weight_decay}
                min={0}
                set={(weight_decay) => setConfig({ weight_decay })}
              />
              <NumberField
                label={tr("Data workers")}
                value={c.workers}
                min={0}
                set={(workers) => setConfig({ workers })}
              />
              <Check label="torch.compile" value={c.compile} set={(compile) => setConfig({ compile })} />
              <Check
                label={tr("Deterministic")}
                value={c.deterministic}
                set={(deterministic) => setConfig({ deterministic })}
              />
            </div>
          </details>
          <details>
            <summary>{tr("Checkpoints & early stopping")}</summary>
            <div className="fields">
              <NumberField
                label={tr("Best K")}
                min={1}
                value={c.best_k}
                set={(best_k) => setConfig({ best_k })}
              />
              <NumberField
                label={tr("Save every N steps")}
                min={1}
                value={c.checkpoint_steps}
                set={(checkpoint_steps) => setConfig({ checkpoint_steps })}
              />
              <NumberField
                label={tr("Patience · 0 off")}
                min={0}
                value={c.patience}
                set={(patience) => setConfig({ patience })}
              />
            </div>
          </details>
          <Compute approval={approval} setApproval={setApproval} />
          {needsTrust(c) && <Trust />}
        </section>
        <section className="stack">
          <div className="row between">
            <h2>config.yaml</h2>
            <button className="link" onClick={() => apply(session.defaults)}>
              <RotateCcw />
              {tr(" Reset")}
            </button>
          </div>
          <div onFocus={() => setEditing(true)} onBlur={() => setEditing(false)}>
            <Suspense fallback={<Spinner />}>
              <Editor code={yaml} set={updateYaml} language="yaml" height="525px" />
            </Suspense>
          </div>
          <ErrorNote message={invalid} />
          <p className="caption">
            {syncing
              ? tr("Validating…")
              : tr("Edits sync both ways. Each launch freezes the model, configuration and dataset version.")}
          </p>
        </section>
      </div>
      <Drawer title={tr("Change model")} open={choosingModel} set={showModels}>
        <ModelBrowse onChoose={() => showModels(false)} />
        <a href="#models" className="link fit" onClick={() => showModels(false)}>
          {tr("Open model studio")}
        </a>
      </Drawer>
      <Drawer title={tr("Presets")} open={presetOpen} set={open}>
        <RecipeFiles
          config={c}
          disabled={!!invalid || syncing}
          apply={(value) => {
            apply(value)
            open(false)
          }}
        />
        <Field label={tr("Save this configuration")}>
          <input value={presetName} onChange={(e) => setName(e.target.value)} placeholder={tr("Preset name")} />
        </Field>
        <button className="primary" disabled={!presetName.trim() || !!invalid || syncing} onClick={save}>
          {tr("Save preset")}
        </button>
        {presets.data?.map((p) => (
          <button
            key={p.name}
            className="preset row between"
            onClick={() => {
              apply(p.config as Config)
              open(false)
            }}
          >
            {p.name}
            <small>{p.config.model?.name}</small>
          </button>
        ))}
      </Drawer>
    </>
  )
}
