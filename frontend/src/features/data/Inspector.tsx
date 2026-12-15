import { tr } from "../../i18n"
import { lazy, Suspense, useEffect, useState } from "react"
import { ChevronLeft, ChevronRight, RefreshCw } from "lucide-react"
import { useApp, useJob, human, type Config, type Entry, type Schema } from "../../api"
import { Check, Choice, Field, NumberField, Trust, Spinner, Stat, JobNote } from "../../components/ui"
const Editor = lazy(() => import("../../components/ui/CodeEditor"))

export function Inspector({
  entry,
  offset,
  setOffset,
  editing,
}: {
  entry: Entry
  offset: number
  setOffset: (v: number) => void
  editing: boolean
}) {
  const { cfg, trust } = useApp()
  const { augment: a } = cfg
  const job = useJob<Schema["Preview"]>()
  const [variation, refresh] = useState(0)
  const [partition, choosePartition] = useState<"all" | "train" | "val" | "test">("all")
  const total = partition === "all" ? entry.count : (entry.splits[partition] ?? 0)
  const canAugment = partition === "all" || partition === "train"
  const [transformed, show] = useState(true)
  const { run, reset } = job
  const limit = editing ? 1 : 12
  const image = entry.kind === "segmentation" || entry.kind === "image"
  useEffect(() => {
    if (a.hook && !trust) {
      reset()
      return
    }
    const t = window.setTimeout(() => {
      const base = useApp.getState().session.defaults
      run(
        {
          kind: "preview",
          config: { ...base, dataset: entry.id, augment: a, seed: (cfg.seed + variation) >>> 0 },
          offset,
          limit,
          partition,
        },
        trust,
      )
    }, 300)
    return () => clearTimeout(t)
  }, [a, entry.id, offset, limit, cfg.seed, variation, trust, run, reset, partition])
  return (
    <div className={editing ? "split-work" : ""}>
      {editing && <Augment entry={entry} />}
      <div className="stack">
        <div className="row between">
          <div className="row">
            {!editing && <Check label={tr("Transformed")} value={transformed} set={show} />}
            <Choice
              label={tr("Sample partition")}
              options={["all", "train", "val", "test"] as const}
              value={partition}
              set={(part) => {
                reset()
                choosePartition(part)
                setOffset(0)
              }}
            />
            {canAugment && (
              <button className="link" onClick={() => refresh(variation + 1)}>
                <RefreshCw />
                {tr(" Resample transforms")}
              </button>
            )}
          </div>
          <div className="row">
            <button
              className="icon"
              aria-label={tr("Previous samples")}
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
            >
              <ChevronLeft size={17} />
            </button>
            <span className="num">
              {human(total ? offset + 1 : 0)}
              {limit > 1 ? "–" + human(Math.min(offset + limit, total)) : ""} / {human(total)}
            </span>
            <button
              className="icon"
              aria-label={tr("Next samples")}
              disabled={offset + limit >= total}
              onClick={() => setOffset(offset + limit)}
            >
              <ChevronRight size={17} />
            </button>
          </div>
        </div>
        {!editing && a.hook && !trust && <Trust />}
        <JobNote {...job} />
        {job.result && (
          <div className={editing ? "before-after" : image ? "image-samples" : "stack compact"}>
            {job.result.items.map((row) => (
              <div className="sample-cell" key={row.index}>
                <div className={editing ? "paired" : ""}>
                  {(
                    [
                      ...(editing || !transformed ? ["original"] : []),
                      ...(editing || transformed ? ["transformed"] : []),
                      ...(editing && row.mask ? ["mask"] : []),
                    ] as ("original" | "transformed" | "mask")[]
                  ).map((k) => (
                    <figure key={k}>
                      {image ? <img src={row[k] ?? ""} alt={k + " · " + row.label} /> : <pre>{row[k]}</pre>}
                      {editing && <figcaption>{k}</figcaption>}
                    </figure>
                  ))}
                </div>
                <div className="row between">
                  <span>{row.label}</span>
                  <small className="num">#{row.index}</small>
                </div>
                {editing && (
                  <p className="num caption">
                    {row.shape.join(" × ")} · [{human(row.minimum)}, {human(row.maximum)}]
                  </p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
function Augment({ entry }: { entry: Entry }) {
  const {
    cfg: { augment: a },
    setConfig,
    setTrust,
  } = useApp()
  function patch(v: Partial<Config["augment"]>) {
    setConfig({ augment: { ...a, ...v } })
  }
  return (
    <section className="stack">
      <h2>{tr("Transforms")}</h2>
      {entry.kind === "text" ? (
        <>
          <Field label={tr("Tokenizer")} description={tr("byte, or a Hugging Face tokenizer ID")}>
            <input value={a.tokenizer} onChange={(e) => patch({ tokenizer: e.target.value })} />
          </Field>
          <NumberField
            label={tr("Sequence length")}
            min={2}
            max={4096}
            value={a.length}
            set={(length) => patch({ length })}
          />
        </>
      ) : entry.kind === "tabular" ? (
        <small>{entry.features?.join(" · ")}</small>
      ) : (
        <>
          <NumberField label={tr("Resize")} min={4} max={2048} value={a.size} set={(size) => patch({ size })} />
          <Choice
            label={tr("Channels")}
            options={[tr("Grayscale"), "RGB"]}
            value={a.channels === 1 ? tr("Grayscale") : "RGB"}
            set={(s) => patch({ channels: s === "Grayscale" ? 1 : 3, mean: [0.5], std: [0.5] })}
          />
          <Check label={tr("Normalize")} value={a.normalize} set={(normalize) => patch({ normalize })} />
          {a.normalize && (
            <div className="fields">
              {(["mean", "std"] as const).map((k) => (
                <Field key={k} label={k} description={tr("Comma separated")}>
                  <input
                    defaultValue={(a[k] ?? [0.5]).join(", ")}
                    key={a.channels}
                    onBlur={(e) => patch({ [k]: e.target.value.split(",").map(Number) })}
                  />
                </Field>
              ))}
            </div>
          )}
          <Check label={tr("Horizontal flip")} value={a.flip} set={(flip) => patch({ flip })} />
          <Check
            label={entry.kind === "segmentation" ? tr("Random brightness & contrast") : "RandAugment"}
            value={a.rand_augment}
            set={(rand_augment) => patch({ rand_augment })}
          />
        </>
      )}
      <details>
        <summary>{tr("Custom dataset hook")}</summary>
        <div className="stack compact">
          <p className="caption">
            {tr("Define transform(x, y, index, training) or build_dataset(base, training).")}
          </p>
          {!a.hook && (
            <button
              className="link fit"
              onClick={() => {
                patch({ hook: "def transform(x, y, index, training):\n    return x, y\n" })
                setTrust(false)
              }}
            >
              {tr("Insert scaffold")}
            </button>
          )}
          <Suspense fallback={<Spinner />}>
            <Editor
              language="python"
              code={a.hook}
              height="210px"
              set={(hook) => {
                patch({ hook })
                setTrust(false)
              }}
            />
          </Suspense>
        </div>
      </details>
      {a.hook && <Trust />}
    </section>
  )
}
function Histogram({ values, label }: { values: Record<string, number>; label: string }) {
  const rows = Object.entries(values)
  const max = Math.max(1, ...rows.map(([, n]) => n))
  return (
    <section className="stack compact">
      <h2>{label}</h2>
      <div className="distribution">
        {rows.map(([k, n]) => (
          <div key={k}>
            <span title={k}>{k}</span>
            <i>
              <b style={{ width: (100 * n) / max + "%" }} />
            </i>
            <span className="num">{human(n)}</span>
          </div>
        ))}
      </div>
    </section>
  )
}
export function Quality({ entry: d }: { entry: Entry }) {
  const stats = d.stats || {}
  return (
    <div className="stack">
      <div className="stats">
        <Stat name={tr("Valid records")}>{human(d.count)}</Stat>
        <Stat name={tr("Missing")}>{human(Number(stats.missing))}</Stat>
        <Stat name={tr("Damaged")}>{human(Number(stats.corrupt))}</Stat>
        <Stat name={tr("Classes")}>{human(d.classes.length)}</Stat>
      </div>
      <div className="composer">
        <Histogram
          values={(stats.objects || stats.classes || {}) as Record<string, number>}
          label={stats.objects ? tr("Objects per class") : tr("Class distribution")}
        />
        {stats.dimensions || stats.lengths ? (
          <Histogram
            values={(stats.dimensions || stats.lengths) as Record<string, number>}
            label={stats.dimensions ? tr("Image sizes") : tr("Text lengths")}
          />
        ) : (
          <p className="caption">{d.features?.join(" · ")}</p>
        )}
      </div>
      <div className="stats">
        {["train", "val", "test"].map((key) => (
          <Stat key={key} name={key}>
            {human(d.splits[key])}
          </Stat>
        ))}
        <Stat name={tr("Split seed")}>{d.source.seed}</Stat>
      </div>
      {stats.annotation_policy != null && <p className="caption">{String(stats.annotation_policy)}</p>}
      <details>
        <summary>
          {tr("Locked version · ")}
          <span className="num">{d.version.slice(0, 12)}</span>
        </summary>
        <pre>{JSON.stringify({ version: d.version, source: d.source, splits: d.splits }, null, 2)}</pre>
      </details>
    </div>
  )
}
