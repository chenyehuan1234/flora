import { tr } from "../../i18n"
import { useMemo, useState } from "react"
import { useQueries } from "@tanstack/react-query"
import { diffLines } from "diff"
import { ArrowLeft } from "lucide-react"
import { api, precision, type Metric, type Detail } from "../../api"
import { ErrorNote, Heading, Spinner, Empty } from "../../components/ui"
import { Curves } from "../../components/ui/Chart"

function flatten(data: object, prefix = ""): Record<string, string> {
  const result: Record<string, string> = {}
  for (const [key, value] of Object.entries(data)) {
    const path = prefix + key
    if (path === "model.code" || path === "augment.hook") continue
    if (value && typeof value === "object" && !Array.isArray(value))
      Object.assign(result, flatten(value, path + "."))
    else result[path] = value === null ? "auto" : Array.isArray(value) ? value.join(", ") : String(value)
  }
  return result
}

function Difference({ runs }: { runs: Detail[] }) {
  const [other, compareTo] = useState(1)
  const data = useMemo(() => runs.map((r) => flatten(r.config)), [runs])
  const keys = Object.keys(data[0]).filter((key) => key !== "name" && data.some((d) => d[key] !== data[0][key]))
  const code = useMemo(
    () =>
      runs.map((r) => r.code + (r.config.augment.hook ? "\n# dataset_hook.py\n" + r.config.augment.hook : "")),
    [runs],
  )
  const parts = useMemo(() => diffLines(code[0], code[other], { timeout: 750 }), [code, other])
  return (
    <>
      <h2>{tr("Configuration differences")}</h2>
      {keys.length ? (
        <div className="table-area">
          <table>
            <thead>
              <tr>
                <th>{tr("Parameter")}</th>
                {runs.map((r) => (
                  <th key={r.id}>{r.name}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {keys.map((k) => (
                <tr key={k}>
                  <td>{k}</td>
                  {data.map((v, i) => (
                    <td
                      key={i}
                      className="num"
                      style={{ color: v[k] !== data[0][k] ? "var(--accent)" : undefined }}
                    >
                      {v[k]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty>{tr("All training parameters match.")}</Empty>
      )}
      <div className="row between">
        <h2>{tr("Code changes")}</h2>
        {runs.length > 2 && (
          <select
            className="metric-select"
            aria-label={tr("Compare code against")}
            value={other}
            onChange={(e) => compareTo(Number(e.target.value))}
          >
            {runs.slice(1).map((r, i) => (
              <option key={r.id} value={i + 1}>
                {r.name}
              </option>
            ))}
          </select>
        )}
      </div>
      {code[0] === code[other] ? (
        <Empty>{tr("Identical model and dataset code.")}</Empty>
      ) : parts ? (
        <pre className="code-diff">
          {parts.map((p, i) => (
            <span key={i} className={p.added ? "addition" : p.removed ? "deletion" : ""}>
              {p.value
                .split("\n")
                .map((l, j, a) =>
                  !l && j === a.length - 1 ? "" : (p.added ? "+ " : p.removed ? "− " : "  ") + l + "\n",
                )
                .join("")}
            </span>
          ))}
        </pre>
      ) : (
        <Empty>{tr("Files differ. Open each run for the full source.")}</Empty>
      )}
    </>
  )
}
export default function Compare({ ids, close }: { ids: string[]; close: () => void }) {
  const queries = useQueries({
    queries: ids.map((id) => ({
      queryKey: ["compare", id],
      queryFn: async () => {
        const [run, rows] = await Promise.all([
          api<Detail>("/runs/" + id),
          api<Metric[]>("/runs/" + id + "/metrics"),
        ])
        return { run, rows, name: run.name + " · " + id.slice(-5) }
      },
      refetchInterval: 3000,
    })),
  })
  const ready = queries.every((q) => q.data)
  const records = queries.map((q) => q.data!)
  const error = queries.find((q) => q.error)?.error
  return (
    <>
      <Heading
        label={tr("Experiments")}
        actions={
          <button className="link" onClick={close}>
            <ArrowLeft />
            {tr(" All runs")}
          </button>
        }
      >
        {tr("Compare runs")}
      </Heading>
      {error ? (
        <ErrorNote message={error.message} />
      ) : !ready ? (
        <Spinner />
      ) : (
        <div className="stack">
          <Curves runs={records} />
          <div className="table-area">
            <table>
              <thead>
                <tr>
                  <th>{tr("Run")}</th>
                  <th>{tr("Loss")}</th>
                  <th>{tr("Accuracy")}</th>
                  <th>F1</th>
                  <th>mIoU</th>
                </tr>
              </thead>
              <tbody>
                {records.map(({ run, name, rows }) => {
                  const r = rows.findLast((x) => x.event === "val")
                  return (
                    <tr key={run.id}>
                      <td>
                        <a href={"#experiments/" + run.id}>{name}</a>
                      </td>
                      {[r?.loss, r?.accuracy, r?.f1, r?.miou].map((v, i) => (
                        <td className="num" key={i}>
                          {precision(v)}
                        </td>
                      ))}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <small>
            {tr("Most recent validation metrics. First run is the reference for differences below.")}
          </small>
          <Difference runs={records.map((d) => d.run)} />
        </div>
      )}
    </>
  )
}
