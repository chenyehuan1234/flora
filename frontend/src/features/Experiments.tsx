import TrainingQueue from "./TrainingQueue"
import { comparisonIds, comparisonRoute } from "./search/compareRoute"
import { filterRuns, type RunFilter, type RunOrder } from "./search/runFilter"
import { tr } from "../i18n"
import Compare from "./search/Compare"
import { Sweeps } from "./search/Sweep"
import { Samples } from "./weights/Results"
import { useState, useMemo, useEffect, useRef } from "react"
import { useQuery } from "@tanstack/react-query"
import { useVirtualizer } from "@tanstack/react-virtual"
import Ansi from "../components/ui/ansi"
import { Download, Pause, Play, Square, SlidersHorizontal, Plus } from "lucide-react"
import {
  api,
  client,
  useApp,
  useRuns,
  useData,
  msg,
  precision,
  needsTrust,
  goto,
  socket,
  type Schema,
  type Detail,
  type Metric,
} from "../api"
import { Heading, Spinner, Stat, Status, Drawer, ErrorNote, Empty, Check } from "../components/ui"
import { Curves } from "../components/ui/Chart"
import { RunList } from "./Overview"

export function Experiments({ comparison }: { comparison?: string }) {
  const { data = [], error } = useRuns()
  const [filter, set] = useState("")
  const [status, setStatus] = useState<RunFilter>("all")
  const [order, setOrder] = useState<RunOrder>("recent")
  const datasets = useData().data
  const ids = comparisonIds(comparison)
  const [chosen, setChosen] = useState<string[]>(ids)
  function view(runs: string[]) {
    setChosen(runs)
    goto(comparisonRoute(runs))
  }
  if (ids.length >= 2)
    return (
      <Compare
        ids={ids}
        close={() => {
          setChosen(ids)
          goto("experiments")
        }}
      />
    )
  const rows = filterRuns(data, new Map(datasets?.map((d) => [d.id, d.name])), filter, status, order)
  return (
    <>
      <Heading
        label={tr("Run history")}
        actions={
          <>
            {chosen.length > 0 && (
              <button className="btn" disabled={chosen.length < 2} onClick={() => view(chosen)}>
                {tr("Compare ")}
                {chosen.length}
              </button>
            )}
            <a className="primary" href="#train">
              <Plus />
              {tr("New run")}
            </a>
          </>
        }
      >
        {tr("Experiments")}
      </Heading>
      <div className="stack">
        <div className="row between">
          <input
            className="run-search"
            aria-label={tr("Filter experiments")}
            placeholder={tr("Search run, model or dataset")}
            value={filter}
            onChange={(e) => set(e.target.value)}
          />
          <div className="row">
            <select
              aria-label={tr("Run status filter")}
              value={status}
              onChange={(e) => setStatus(e.target.value as RunFilter)}
            >
              <option value="all">{tr("All statuses")}</option>
              <option value="active">{tr("Active or queued")}</option>
              <option value="completed">{tr("Completed runs")}</option>
              <option value="attention">{tr("Needs attention")}</option>
            </select>
            <select
              aria-label={tr("Sort runs")}
              value={order}
              onChange={(e) => setOrder(e.target.value as RunOrder)}
            >
              <option value="recent">{tr("Newest first")}</option>
              <option value="oldest">{tr("Oldest first")}</option>
              <option value="name">{tr("By name")}</option>
            </select>
            <span className="muted num">
              {rows.length} / {data.length}
            </span>
          </div>
        </div>
        <ErrorNote message={error?.message} />
        <TrainingQueue />
        <Sweeps
          compare={(ids) => {
            setChosen(ids)
            view(ids)
          }}
        />
        {rows.length ? (
          <RunList
            rows={rows}
            choose={(id) => (
              <input
                type="checkbox"
                aria-label={tr("Compare ") + id}
                checked={chosen.includes(id)}
                disabled={chosen.length >= 4 && !chosen.includes(id)}
                onChange={(e) => setChosen(e.target.checked ? [...chosen, id] : chosen.filter((k) => k !== id))}
              />
            )}
          />
        ) : (
          <Empty>
            {filter || status !== "all"
              ? tr("No matching runs.")
              : tr("Launch your first experiment from Train.")}
          </Empty>
        )}
      </div>
    </>
  )
}
function useRunEvents(id: string) {
  const [events, set] = useState<{ rows: Metric[]; lines: string[]; state?: Schema["ProcessState"] }>({
    rows: [],
    lines: [],
  })
  const [online, connect] = useState(false)
  useEffect(() => {
    let m = 0,
      l = 0,
      previous = ""
    set({ rows: [], lines: [] })
    return socket<Schema["LogEvent"]>(
      () => "/ws/runs/" + id + "?metrics=" + m + "&logs=" + l,
      (e) => {
        m = e.metric_cursor
        l = e.log.cursor
        set((prev) => ({
          state: e.state,
          lines: e.reset ? e.log.lines : prev.lines.concat(e.log.lines),
          rows: e.reset ? e.metrics : prev.rows.concat(e.metrics),
        }))
        const finished =
          previous !== e.state.status && !["queued", "running", "pausing"].includes(e.state.status)
        if (finished || e.reset || e.metrics.some((r) => r.event === "val"))
          client.invalidateQueries({ queryKey: ["run", id] })
        if (finished) client.invalidateQueries({ queryKey: ["runs"] })
        previous = e.state.status
      },
      connect,
    )
  }, [id])
  return { ...events, online }
}

function LogView({ id, lines }: { id: string; lines: string[] }) {
  const [level, select] = useState("All"),
    [query, search] = useState(""),
    [follow, toggle] = useState(true)
  const ref = useRef<HTMLDivElement>(null)
  const filtered = useMemo(
    () =>
      lines.filter((s) => {
        if (!s.toLowerCase().includes(query.toLowerCase())) return false
        if (level === "All") return true
        return (
          (/ERROR|Exception|Error:|Traceback/.test(s) ? "ERROR" : /WARN|Warning/.test(s) ? "WARN" : "INFO") ===
          level
        )
      }),
    [lines, query, level],
  )
  const virtual = useVirtualizer({
    count: filtered.length,
    getScrollElement: () => ref.current,
    estimateSize: () => 24,
    overscan: 10,
  })
  useEffect(() => {
    if (follow && filtered.length) virtual.scrollToIndex(filtered.length - 1, { align: "end" })
  }, [follow, filtered.length, virtual])
  return (
    <section className="stack compact">
      <div className="row between">
        <div className="row">
          <select
            className="metric-select"
            aria-label={tr("Log level")}
            value={level}
            onChange={(e) => select(e.target.value)}
          >
            {["All", "INFO", "WARN", "ERROR"].map((x) => (
              <option key={x} value={x}>
                {tr(x)}
              </option>
            ))}
          </select>
          <input
            className="log-query"
            aria-label={tr("Log search")}
            value={query}
            onChange={(e) => search(e.target.value)}
            placeholder={tr("Find text")}
          />
        </div>
        <div className="actions">
          <Check label={tr("Follow")} value={follow} set={toggle} />
          <a className="link" href={"/api/runs/" + id + "/file/train.log"} download>
            <Download />
            {tr(" Export log")}
          </a>
        </div>
      </div>
      <div ref={ref} className="terminal" aria-label={tr("Run log")}>
        <div style={{ height: virtual.getTotalSize(), position: "relative" }}>
          {virtual.getVirtualItems().map((item) => (
            <div
              key={item.key}
              style={{
                position: "absolute",
                top: 0,
                left: 0,
                transform: "translateY(" + item.start + "px)",
                height: item.size,
              }}
            >
              <span className="muted">{String(item.index + 1).padStart(5, " ")} </span>
              <Ansi>{filtered[item.index]}</Ansi>
            </div>
          ))}
        </div>
      </div>
      <small className="num">
        {filtered.length.toLocaleString()} {tr(filtered.length === 1 ? "line" : "lines")}
      </small>
    </section>
  )
}

export function RunPage({ id }: { id: string }) {
  const q = useQuery({ queryKey: ["run", id], queryFn: () => api<Detail>("/runs/" + id) })
  const { rows, lines, state, online } = useRunEvents(id)
  const [tab, change] = useState("Metrics"),
    [drawer, open] = useState(false),
    [busy, mark] = useState(""),
    [error, fail] = useState("")
  const { setConfig, setTrust } = useApp()
  const run = q.data
  if (q.error) return <ErrorNote message={q.error.message} />
  if (!run) return <Spinner>{tr("Opening run…")}</Spinner>
  const s = state || run.state
  const latest = rows.at(-1) || run.latest
  const lastTrain = rows.findLast((r) => r.event === "train")
  const active = ["running", "queued", "pausing"].includes(s.status)
  async function act(a: "pause" | "resume" | "kill") {
    if (!run) return
    if (
      a === "kill" &&
      !confirm(tr("Stop this training worker? Steps since its last checkpoint will be lost."))
    )
      return
    let confirmRemote = false,
      trust = false
    if (a === "resume") {
      if (needsTrust(run.config) && !(trust = confirm(tr("Run the saved Python code as your local user?"))))
        return
      if (
        run.backend !== "local" &&
        !(confirmRemote = confirm(
          tr("Resume remotely? Data will be transferred and compute may incur charges."),
        ))
      )
        return
    }
    mark(a)
    fail("")
    try {
      await api("/runs/" + id + "/" + a + "?confirm=" + confirmRemote + "&trust=" + trust, {})
      await q.refetch()
      client.invalidateQueries({ queryKey: ["runs"] })
    } catch (e) {
      fail(msg(e))
    } finally {
      mark("")
    }
  }
  return (
    <>
      <Heading
        label={
          <a href="#experiments">
            {tr("Experiments / ")}
            {run.model}
          </a>
        }
        actions={
          <>
            <Status state={s.status} />
            <button className="icon" aria-label={tr("Inspect run")} onClick={() => open(true)}>
              <SlidersHorizontal size={18} />
            </button>
            {s.status === "running" && (
              <button className="btn" disabled={!!busy} onClick={() => act("pause")}>
                <Pause />
                {tr("Pause")}
              </button>
            )}
            {!active && run.resumable && (
              <button className="primary" disabled={!!busy} onClick={() => act("resume")}>
                <Play />
                {tr("Resume")}
              </button>
            )}
            {active && (
              <button
                className="icon"
                title={tr("Stop now")}
                aria-label={tr("Stop now")}
                disabled={!!busy}
                onClick={() => act("kill")}
              >
                <Square size={15} />
              </button>
            )}
            {latest && !active && (
              <a className="btn" href={"#playground/" + id}>
                {tr("Open weights")}
              </a>
            )}
          </>
        }
      >
        {run.name}
      </Heading>
      <ErrorNote message={error || (["failed", "interrupted"].includes(s.status) ? s.message : "")} />
      <div className="stack">
        <div className="row between">
          <div className="tabline">
            {["Metrics", "Logs", "Samples", "Model"].map((t) => (
              <button key={t} className={t === tab ? "selected" : ""} onClick={() => change(t)}>
                {tr(t)}
              </button>
            ))}
          </div>
          <span className="caption">
            {online ? "" : tr("Reconnecting · ")}
            <span className="num">
              {latest?.step ?? 0} / {latest?.total_steps ?? "—"}
            </span>{" "}
            {tr("steps")}
          </span>
        </div>
        {tab === "Metrics" && (
          <>
            <Curves runs={[{ name: run.name, rows }]} />
            <div className="stats">
              <Stat name={tr("Loss")}>{precision(latest?.loss)}</Stat>
              <Stat name={tr("Accuracy")}>{latest ? (latest.accuracy * 100).toFixed(2) + "%" : "—"}</Stat>
              <Stat name={tr("Learning rate")}>{precision(latest?.lr)}</Stat>
              <Stat name={tr("Samples / s")}>{precision(lastTrain?.throughput)}</Stat>
            </div>
          </>
        )}
        {tab === "Logs" && <LogView id={id} lines={lines} />}
        {tab === "Samples" && <Samples run={run} />}
        {tab === "Model" && <pre>{run.code}</pre>}
      </div>
      <Drawer title={tr("Run inspector")} open={drawer} set={open}>
        <button
          className="btn"
          onClick={() => {
            setConfig({ ...run.config, name: run.name + " copy" })
            setTrust(false)
            goto("train")
          }}
        >
          {tr("Use as new run")}
        </button>
        {rows.length > 0 && (
          <a href={"/api/runs/" + id + "/metrics.csv"} className="link fit" download>
            {tr("Download metrics CSV")} <Download size={16} />
          </a>
        )}
        <div className="stack compact">
          {run.files.map((name) => (
            <a className="row between" key={name} download href={"/api/runs/" + id + "/file/" + name}>
              {name}
              <Download size={16} />
            </a>
          ))}
        </div>
        <pre>{JSON.stringify(run.snapshot, null, 2)}</pre>
      </Drawer>
    </>
  )
}
