import { tr } from "../i18n"
import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import {
  ArrowUpRight,
  Archive,
  Download,
  Star,
  SlidersHorizontal,
  ArchiveRestore,
  ChartSpline,
} from "lucide-react"
import { api, bytes, goto, msg, useApp, useData, useJob, type Schema, type Task } from "../api"
import { Heading, Field, Drawer, ErrorNote, Spinner, Check, JobNote, Empty, Stat } from "../components/ui"
import Input from "./weights/Input"
import Deploy from "./weights/Deploy"
import { Evaluation, Prediction, percent } from "./weights/Results"
import "../styles/weights.css"

type Weight = Schema["Weight"]
const key = (w: Weight) => w.run + "/" + w.file
function Studio({ w, update }: { w: Weight; update: (s: Schema["Annotation"]) => Promise<void> }) {
  const [tab, change] = useState("Predict"),
    [trust, allow] = useState(false),
    [visible, show] = useState(false)
  const [note, edit] = useState(w.annotation.note)
  const [error, fail] = useState("")
  const [inspected, setInspected] = useState<{ index: number }>()
  const testCount = useData().data?.find((d) => d.id === w.dataset && d.version === w.version)?.splits.test
  const prediction = useJob<Schema["Prediction"]>()
  const evaluation = useJob<Schema["Evaluation"]>()
  const saved = useQuery({
    queryKey: ["evaluation", w.run, w.file, w.updated, w.bytes],
    queryFn: () => api<Schema["Evaluation"] | null>("/weights/" + key(w) + "/evaluation"),
    enabled: tab === "Evaluate",
  })
  const activeReport = evaluation.result ?? (!evaluation.busy && !evaluation.error ? saved.data : null)
  async function evaluate() {
    await evaluation.run({ kind: "evaluate", run: w.run, weight: w.file }, trust)
    void saved.refetch()
  }
  const disabled = w.trusted_code && !trust
  const send = (opt: Task) => prediction.run({ ...opt, run: w.run, weight: w.file }, trust)
  function inspect(i: number) {
    if (disabled || prediction.busy) return
    change("Predict")
    setInspected({ index: i })
    send({ kind: "predict", sample: i })
  }
  async function patch(v: Partial<Schema["Annotation"]>) {
    try {
      await update({ ...w.annotation, ...v })
      show(false)
    } catch (e) {
      fail(msg(e))
    }
  }
  return (
    <section className="stack">
      <div className="row between">
        <div className="tabline">
          {["Predict", "Evaluate", "Export"].map((t) => (
            <button key={t} className={tab === t ? "selected" : ""} onClick={() => change(t)}>
              {tr(t)}
            </button>
          ))}
        </div>
        <div className="row">
          <span className="caption num">
            {bytes(w.bytes)}
            {tr(" · val ")}
            {percent(w.accuracy)}
          </span>
          <button
            className="icon"
            aria-label={tr("Star weight")}
            aria-pressed={w.annotation.star}
            onClick={() => patch({ star: !w.annotation.star })}
          >
            <Star size={17} fill={w.annotation.star ? "var(--accent)" : "none"} />
          </button>
          <button className="icon" aria-label={tr("Weight details")} onClick={() => show(true)}>
            <SlidersHorizontal size={17} />
          </button>
        </div>
      </div>
      <ErrorNote message={error} />
      {w.trusted_code && (
        <Check
          label={tr("I trust the Python code frozen with this weight. Run it as my local user.")}
          value={trust}
          set={allow}
        />
      )}
      {tab === "Predict" && (
        <div className="split-work">
          <Input
            weight={w}
            send={send}
            busy={prediction.busy}
            disabled={disabled}
            inspected={inspected}
            testCount={testCount}
          />
          <div className="stack">
            <JobNote {...prediction} />
            {prediction.result ? (
              <>
                <Prediction report={prediction.result} />
                {prediction.result.sample != null && testCount != null && (
                  <div className="row">
                    <button
                      className="link"
                      disabled={disabled || prediction.busy || prediction.result.sample <= 0}
                      onClick={() => inspect(prediction.result!.sample! - 1)}
                    >
                      {tr("Previous test example")}
                    </button>
                    <button
                      className="link"
                      disabled={disabled || prediction.busy || prediction.result.sample + 1 >= testCount}
                      onClick={() => inspect(prediction.result!.sample! + 1)}
                    >
                      {tr("Next test example")}
                    </button>
                  </div>
                )}
              </>
            ) : (
              !prediction.busy &&
              !prediction.error && (
                <div className="quiet-panel stack">
                  <h2>{w.model}</h2>
                  <p className="muted">
                    {tr("Inspect a test sample or bring your own input. Prediction runs on this computer.")}
                  </p>
                  <div className="stats">
                    <Stat name={tr("Epoch")}>{w.epoch}</Stat>
                    <Stat name={tr("Step")}>{w.step}</Stat>
                    <Stat name={tr("Dataset version")}>{w.version.slice(0, 8)}</Stat>
                  </div>
                </div>
              )
            )}
          </div>
        </div>
      )}
      {tab === "Evaluate" && (
        <>
          <div className="row between">
            <h2>{tr("Test split")}</h2>
            <button className="primary" disabled={evaluation.busy || disabled} onClick={evaluate}>
              <ChartSpline />
              {tr(" Evaluate all")}
            </button>
          </div>
          <JobNote {...evaluation} />
          {!evaluation.result && activeReport && (
            <small className="caption">{tr("Last saved evaluation for this weight")}</small>
          )}
          {activeReport && (
            <Evaluation
              report={activeReport}
              run={w.run}
              inspect={(i) => {
                inspect(i)
                window.scrollTo(0, 0)
              }}
            />
          )}
        </>
      )}
      <div hidden={tab !== "Export"}>
        <Deploy weight={w} trust={trust} disabled={disabled} />
      </div>
      <Drawer title={tr("Weight details")} open={visible} set={show}>
        <div className="stack compact">
          <h2>{w.name}</h2>
          <p className="caption num">
            {w.file} · {bytes(w.bytes)}
          </p>
          <a href={"#experiments/" + w.run} className="link fit">
            {tr("View training run ")}
            <ArrowUpRight size={16} />
          </a>
          <a href={"/api/runs/" + w.run + "/file/model.py"} className="link fit" download>
            {tr("Model snapshot ")}
            <Download />
          </a>
          <a href={"/api/weights/" + key(w)} className="link fit" download>
            {tr("Download weights ")}
            <Download />
          </a>
        </div>
        <Field label={tr("Notes")}>
          <textarea value={note} rows={6} maxLength={4000} onChange={(e) => edit(e.target.value)} />
        </Field>
        <button className="btn fit" onClick={() => patch({ note })}>
          {tr("Save notes")}
        </button>
        <button className="link fit" onClick={() => patch({ archived: !w.annotation.archived })}>
          {w.annotation.archived ? (
            <>
              <ArchiveRestore size={16} />
              {tr("Restore")}
            </>
          ) : (
            <>
              <Archive size={16} />
              {tr("Archive")}
            </>
          )}
        </button>
        <small>
          {tr(
            "Archiving changes visibility only. Training still rotates Best-K and Last checkpoints. Download a durable copy before resuming.",
          )}
        </small>
        <ErrorNote message={error} />
      </Drawer>
    </section>
  )
}

export default function Playground({ id }: { id?: string }) {
  const q = useQuery({ queryKey: ["weights"], queryFn: () => api<Weight[]>("/weights") })
  const [selected, choose] = useState(""),
    [filter, show] = useState("Active")
  const say = useApp((s) => s.say)
  const rows = (q.data || []).filter(
    (w) =>
      (!id || w.run === id) &&
      (filter === "Archived"
        ? w.annotation.archived
        : !w.annotation.archived && (filter !== "Starred" || w.annotation.star)),
  )
  const current =
    rows.find((w) => key(w) === selected) || rows.find((w) => w.file.startsWith("best-")) || rows[0]
  async function update(values: Schema["Annotation"]) {
    await api("/weights/" + key(current), values)
    choose(key(current))
    await q.refetch()
    say(tr("Weight details saved"))
  }
  return (
    <>
      <Heading
        label={tr("Weights & inference")}
        actions={
          <>
            {id && (
              <button className="link" onClick={() => goto("playground")}>
                {tr("All runs")}
              </button>
            )}
            <select
              aria-label={tr("Weight filter")}
              className="metric-select"
              value={filter}
              onChange={(e) => show(e.target.value)}
            >
              {["Active", "Starred", "Archived"].map((f) => (
                <option key={f} value={f}>
                  {tr(f)}
                </option>
              ))}
            </select>
          </>
        }
      >
        {tr("Playground")}
      </Heading>
      <ErrorNote message={q.error?.message} />
      {q.isPending ? (
        <Spinner>{tr("Opening weights…")}</Spinner>
      ) : current ? (
        <div className="stack">
          <div className="weight-select">
            <select
              aria-label={tr("Select weight")}
              value={key(current)}
              onChange={(e) => choose(e.target.value)}
            >
              {rows.map((w) => (
                <option key={key(w)} value={key(w)}>
                  {w.annotation.star ? tr("Starred · ") : ""}
                  {w.name} · {w.file} · {w.run.slice(-8)}
                </option>
              ))}
            </select>
            <a className="link" href={"#experiments/" + current.run}>
              {tr("Open run ")}
              <ArrowUpRight size={16} />
            </a>
          </div>
          <Studio key={key(current) + ":" + current.updated} w={current} update={update} />
        </div>
      ) : (
        <Empty>
          {tr("No " + filter.toLowerCase() + " weights here.")}{" "}
          {filter === "Active" && (
            <a className="link" href="#train">
              {tr("Start a run")}
            </a>
          )}
        </Empty>
      )}
    </>
  )
}
