import { FixedSplitFields } from "./Splits"
import { tr, errorLabel, fieldLabel } from "../../i18n"
import { useState, useEffect } from "react"
import { useQuery } from "@tanstack/react-query"
import { Plus, DownloadCloud } from "lucide-react"
import { api, client, msg, useApp, type Schema } from "../../api"
import { Field, NumberField, Choice, Drawer, Status, ErrorNote, Check, Spinner } from "../../components/ui"
type Source = Schema["Source"]
const defaults: Source = {
  provider: "local",
  name: "",
  location: "",
  label: "label",
  text: "text",
  image: "image",
  split: "train",
  task: "classification",
  seed: 42,
  stratified: true,
  ratios: [0.8, 0.1, 0.1],
  features: [],
}
const labels = {
  local: "File or directory on this computer",
  huggingface: "Dataset ID",
  torchvision: "Dataset",
  kaggle: "Dataset owner/name",
  builtin: "Dataset",
}
export function Imports() {
  const [s, set] = useState(defaults),
    [visible, show] = useState(false)
  const [busy, sending] = useState(false),
    [error, fail] = useState(""),
    [columns, fields] = useState("")
  const [train, a] = useState(80),
    [val, b] = useState(10)
  const say = useApp((s) => s.say)
  const history = useQuery({
    queryKey: ["imports"],
    queryFn: () => api<Schema["ImportState"][]>("/imports"),
    refetchInterval: (q) =>
      q.state.data?.some((v) => ["queued", "running"].includes(v.job.state.status)) ? 1100 : false,
  })
  const list = history.data ?? []
  const active = list.filter((v) => ["queued", "running"].includes(v.job.state.status))
  const newestDone = list.find((v) => v.job.state.status === "completed")?.job.id
  useEffect(() => {
    if (newestDone) client.invalidateQueries({ queryKey: ["datasets"] })
  }, [newestDone])
  function patch(v: Partial<Source>) {
    set({ ...s, ...v })
  }
  async function submit(source: Source) {
    sending(true)
    fail("")
    try {
      await api("/jobs", { task: { kind: "import", source } })
      await history.refetch()
      say(tr("Indexing ") + source.name)
    } catch (e) {
      fail(msg(e))
    } finally {
      sending(false)
    }
  }
  async function cancel(id: string) {
    try {
      await api("/jobs/" + id + "/cancel", {})
      await history.refetch()
    } catch (e) {
      fail(msg(e))
    }
  }
  const remote = s.provider !== "local"
  return (
    <>
      <button className="btn" onClick={() => show(true)}>
        <Plus />
        {tr(" Add data ")}
        {active.length > 0 && <Spinner>{active.length}</Spinner>}
      </button>
      <Drawer title={tr("Add data")} open={visible} set={show}>
        <Choice
          label={tr("Source")}
          options={["local", "torchvision", "huggingface", "kaggle"]}
          value={s.provider}
          set={(provider) => {
            const next = { ...defaults, provider, location: provider === "torchvision" ? "MNIST" : "" }
            set(next)
            fields("")
            fail("")
          }}
        />
        {s.provider === "torchvision" ? (
          <Choice
            label={tr("Dataset")}
            options={["MNIST", "FashionMNIST", "KMNIST", "CIFAR10", "CIFAR100"]}
            value={s.location}
            set={(location) => patch({ location })}
          />
        ) : (
          <Field
            label={tr(labels[s.provider])}
            description={
              remote
                ? tr("Uses this machine’s SDK and download cache. No credential is sent to the browser.")
                : tr("ImageFolder, COCO, YOLO, CSV, JSONL or Parquet. Files stay in place.")
            }
          >
            <input
              aria-label={tr(labels[s.provider])}
              placeholder={remote ? "owner/name" : "/data/flowers"}
              value={s.location}
              onChange={(e) => patch({ location: e.target.value })}
            />
          </Field>
        )}
        <Field label={tr("Display name")}>
          <input
            value={s.name}
            placeholder={s.location.split(/[\\/]/).at(-1) || tr("My dataset")}
            onChange={(e) => patch({ name: e.target.value })}
          />
        </Field>
        {(s.provider === "local" || s.provider === "kaggle") && (
          <Choice
            label={tr("Task")}
            options={["classification", "segmentation"]}
            value={s.task}
            set={(task) => patch({ task, split_column: null, split_id_column: null, holdout_validation: null })}
          />
        )}
        {s.provider === "huggingface" && (
          <div className="fields">
            <Field label={tr("Subset")}>
              <input
                value={s.subset ?? ""}
                placeholder={tr("Default")}
                onChange={(e) => patch({ subset: e.target.value || null })}
              />
            </Field>
            <Field label={tr("Source split")}>
              <input value={s.split} onChange={(e) => patch({ split: e.target.value })} />
            </Field>
          </div>
        )}
        {s.provider === "torchvision" && (
          <Choice
            label={tr("Source split")}
            value={s.split}
            options={["train", "test"]}
            set={(split) => patch({ split })}
          />
        )}
        {remote && s.provider !== "torchvision" && (
          <Field
            label={tr("Revision")}
            description={
              s.provider === "kaggle"
                ? tr("Optional Kaggle version number.")
                : tr("Optional tag, branch or commit SHA.")
            }
          >
            <input value={s.revision ?? ""} onChange={(e) => patch({ revision: e.target.value || null })} />
          </Field>
        )}
        {s.provider !== "torchvision" && (
          <details>
            <summary>{tr("Column mapping")}</summary>
            <div className="fields">
              {(["label", "image", "text"] as const).map((k) => (
                <Field key={k} label={fieldLabel(k)}>
                  <input value={s[k]} onChange={(e) => patch({ [k]: e.target.value })} />
                </Field>
              ))}
              <Field label={tr("Numeric features")}>
                <input value={columns} placeholder="width, height" onChange={(e) => fields(e.target.value)} />
              </Field>
            </div>
          </details>
        )}
        {s.provider === "local" && s.task === "classification" && (
          <FixedSplitFields source={s} change={patch} />
        )}
        {s.split_column == null && (
          <details>
            <summary>
              {tr("Lock split ·")}{" "}
              <span className="num">
                {train} / {val} / {100 - train - val}
              </span>
            </summary>
            <div className="fields">
              <NumberField label={tr("Train %")} min={1} max={98} value={train} set={a} />
              <NumberField label={tr("Validation %")} min={1} max={98} value={val} set={b} />
              <NumberField label={tr("Seed")} value={s.seed} min={0} set={(seed) => patch({ seed })} />
              <Check label={tr("Stratify")} value={s.stratified} set={(stratified) => patch({ stratified })} />
            </div>
            <p className="caption">
              {tr(
                "A new train, validation and test split is created within this source partition. It is not the official test split.",
              )}
            </p>
          </details>
        )}
        <button
          className="primary fit"
          disabled={
            busy ||
            !s.location.trim() ||
            (s.split_column == null
              ? !(train > 0 && val > 0 && train + val < 100)
              : !s.split_column.trim() ||
                (s.holdout_validation != null && !(s.holdout_validation > 0 && s.holdout_validation < 1)))
          }
          onClick={() =>
            submit({
              ...s,
              location: s.location.trim(),
              name: s.name.trim() || s.location.trim().split(/[\\/]/).filter(Boolean).at(-1) || "Imported data",
              features: columns
                .split(",")
                .map((x) => x.trim())
                .filter(Boolean),
              ratios:
                s.split_column == null ? [train / 100, val / 100, (100 - train - val) / 100] : defaults.ratios,
              split_column: s.split_column?.trim() ?? null,
              split_id_column: s.split_id_column?.trim() || null,
            })
          }
        >
          <DownloadCloud /> {remote ? tr("Download & index") : tr("Index files")}
        </button>
        <ErrorNote message={error || history.error?.message} />
        {list.length > 0 && <h2>{tr("Transfers")}</h2>}
        {list.map(({ job, source }) => {
          const here = ["queued", "running"].includes(job.state.status)
          return (
            <div key={job.id} className="stack compact transfer">
              <div className="row between">
                <strong>{source.name}</strong>
                <Status state={job.state.status} />
              </div>
              {here ? (
                <>
                  <small>{errorLabel(String(job.progress.detail || "Queued"))}</small>
                  <progress max={1} value={job.progress.fraction ?? undefined} />
                  <button className="link fit" onClick={() => cancel(job.id)}>
                    {tr("Stop transfer")}
                  </button>
                </>
              ) : (
                job.state.status !== "completed" && (
                  <>
                    <ErrorNote message={job.state.message} />
                    <button className="link fit" disabled={busy} onClick={() => submit(source)}>
                      {tr("Retry")}
                    </button>
                  </>
                )
              )}
            </div>
          )
        })}
      </Drawer>
    </>
  )
}
