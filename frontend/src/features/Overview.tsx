import { FirstRun } from "./FirstRun"
import { tr } from "../i18n"
import { ArrowRight, ArrowUpRight, Plus } from "lucide-react"
import { useApp, useRuns, useData, precision, type Run } from "../api"
import { Flower, Sparking, Status, ErrorNote } from "../components/ui"
import { Art } from "../components/ui/Art"

export function RunList({ rows, choose }: { rows: Run[]; choose?: (id: string) => React.ReactNode }) {
  return (
    <div className="run-list">
      {rows.map((r, i) => (
        <div className="run-row" key={r.id}>
          {choose?.(r.id)}
          <a className="run-body" href={"#experiments/" + r.id}>
            <span className="row run-name">
              <span style={{ color: ["var(--accent)", "var(--second)", "var(--green)"][i % 3] }}>
                <Flower size={25} petals={5 + (i % 3)} angle={i * 16} />
              </span>
              <strong title={r.name}>{r.name}</strong>
            </span>
            <Status state={r.state.status} />
            <span className="mini">
              <Sparking
                values={r.history || []}
                stroke={["var(--accent)", "var(--second)", "var(--green)"][i % 3]}
              />
            </span>
            <span className="loss">
              {tr("Loss ")}
              <span className="num">{precision(r.latest?.loss)}</span>
            </span>
            <time dateTime={new Date(r.created * 1000).toISOString()}>
              {new Date(r.created * 1000).toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
                hour12: false,
              })}
            </time>
            <ArrowUpRight size={18} />
          </a>
        </div>
      ))}
    </div>
  )
}

export default function Overview() {
  const cfg = useApp((s) => s.cfg)
  const runs = useRuns(),
    datasets = useData()
  const rows = runs.data || [],
    current = rows.find((r) => r.state.status === "running") || rows[0]
  const percent = current?.latest ? (100 * current.latest.step) / current.latest.total_steps : 0
  const dataset = datasets.data?.find((d) => d.id === cfg.dataset)
  return (
    <div className="overview">
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow">{tr("Workspace")}</div>
          <h1>{current?.model || cfg.model.name}</h1>
          {current ? (
            <>
              <div className="row">
                <Status state={current.state.status} />
                <span className="muted">·</span>
                {current.name}
              </div>
              <div className="hero-progress">
                <div>
                  <i style={{ width: Math.min(100, percent) + "%" }} />
                </div>
                <span className="num">{Math.round(percent)}%</span>
              </div>
            </>
          ) : (
            <p className="hero-intro">
              {dataset
                ? tr("Start with ") + dataset.name + tr(" or bring your own dataset.")
                : tr("Preparing your local workspace…")}
            </p>
          )}
          <div className="actions">
            <a className="primary" href="#train">
              <Plus />
              {tr(" New run")}
            </a>
            <a className="link" href={current ? "#experiments/" + current.id : "#models"}>
              {current ? tr("Open run") : tr("Edit model")} <ArrowRight />
            </a>
          </div>
        </div>
        <Art />
      </section>
      {!current && <FirstRun />}
      <header className="row between section-title">
        <h2>{tr("Recent runs")}</h2>
        <a className="link" href="#experiments">
          {tr("View all ")}
          <ArrowRight />
        </a>
      </header>
      <ErrorNote message={runs.error?.message} />
      {rows.length ? (
        <RunList rows={rows.slice(0, 4)} />
      ) : (
        <div className="first-run">
          <Flower size={25} />
          <span>{tr("Your first experiment will appear here.")}</span>
        </div>
      )}
    </div>
  )
}
