import { tr, optionLabel, errorLabel } from "../../i18n"
import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Plus, SlidersHorizontal, X } from "lucide-react"
import { api, client, useApp, msg, goto, precision, type Schema } from "../../api"
import { Drawer, Choice, NumberField, ErrorNote, Spinner, Status } from "../../components/ui"
type Request = Schema["SweepRequest"]
const examples = {
  lr: "0.001, 0.003",
  batch_size: "32, 64",
  optimizer: "adamw, sgd",
  scheduler: "step, cosine",
  epochs: "2, 4",
  seed: "42, 43",
  amp: "off, bf16",
  weight_decay: "0, 0.01",
  ema: "0, 0.99",
  clip: "0, 1",
  accumulate: "1, 2",
  workers: "0, 2",
  patience: "0, 2",
}
type Key = keyof typeof examples
type Axis = { name: Key; values: string }
const keys = Object.keys(examples) as Key[]
export function SweepButton({ disabled }: { disabled: boolean }) {
  const { cfg, trust } = useApp()
  const [open, show] = useState(false),
    [busy, wait] = useState(false),
    [error, fail] = useState("")
  const [method, select] = useState<Request["method"]>("grid")
  const [axes, set] = useState<Axis[]>([{ name: "lr", values: examples.lr }])
  const [trials, amount] = useState(8),
    [seed, random] = useState(cfg.seed)
  const normalized = Object.fromEntries(
    axes.map((a) => [
      a.name,
      a.values
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
    ]),
  )
  const count =
    method === "optuna"
      ? trials
      : Math.min(
          trials,
          Object.values(normalized).reduce((n, v) => n * v.length, 1),
        )
  async function submit() {
    wait(true)
    fail("")
    try {
      const remote = cfg.backend.kind !== "local"
      if (
        remote &&
        !confirm(
          tr("Approve transferring this dataset and running up to ") +
            count +
            tr(" remote trials? Charges may apply."),
        )
      )
        return
      const request: Request = {
        config: cfg,
        method,
        axes: normalized,
        trials,
        seed,
        trust_code: trust,
        confirm_remote: remote,
      }
      await api("/sweeps", request)
      await client.invalidateQueries({ queryKey: ["sweeps"] })
      goto("experiments")
    } catch (e) {
      fail(msg(e))
    } finally {
      wait(false)
    }
  }
  return (
    <>
      <button className="link" disabled={disabled} onClick={() => show(true)}>
        <SlidersHorizontal />
        {tr(" Sweep")}
      </button>
      <Drawer title={tr("Hyperparameter sweep")} open={open} set={show}>
        <div className="fields">
          <Choice
            label={tr("Search method")}
            value={method}
            set={select}
            options={["grid", "random", "optuna"]}
          />
          <NumberField label={tr("Trial limit")} min={1} max={64} value={trials} set={amount} />
          {method !== "grid" && <NumberField label={tr("Search seed")} min={0} value={seed} set={random} />}
        </div>
        <section className="stack compact">
          {axes.map((a, i) => (
            <div key={i} className="axis-editor">
              <select
                aria-label={tr("Parameter ") + (i + 1)}
                value={a.name}
                onChange={(e) => {
                  const name = e.target.value as Key
                  set(axes.map((x, k) => (k === i ? { name, values: examples[name] } : x)))
                }}
              >
                {keys.map((k) => (
                  <option disabled={axes.some((x) => x.name === k) && k !== a.name} key={k}>
                    {k}
                  </option>
                ))}
              </select>
              <input
                aria-label={tr("Choices ") + (i + 1)}
                value={a.values}
                onChange={(e) => set(axes.map((x, k) => (k === i ? { ...a, values: e.target.value } : x)))}
              />
              <button
                className="icon"
                disabled={axes.length === 1}
                title={tr("Remove parameter")}
                onClick={() => set(axes.filter((_, k) => k !== i))}
              >
                <X size={16} />
              </button>
            </div>
          ))}
          <button
            className="link fit"
            disabled={axes.length >= 8}
            onClick={() => {
              const name = keys.find((k) => !axes.some((a) => a.name === k))!
              set([...axes, { name, values: examples[name] }])
            }}
          >
            <Plus />
            {tr(" Add parameter")}
          </button>
        </section>
        <p className="caption">
          {tr("Comma-separated choices.")}{" "}
          {method === "optuna"
            ? tr("TPE minimizes the last validation loss using previous results. Choices may repeat.")
            : method === "random"
              ? tr("Random samples without replacement.")
              : tr("Cartesian product, capped by your trial limit.")}{" "}
          {tr("Runs share one training slot.")}
        </p>
        <button className="primary" disabled={busy || disabled || !count} onClick={submit}>
          {busy && <Spinner />}
          {tr("Queue ")}
          {count}
          {tr(" trials")}
        </button>
        <ErrorNote message={error} />
      </Drawer>
    </>
  )
}
export function Sweeps({ compare }: { compare: (ids: string[]) => void }) {
  const [error, fail] = useState("")
  const q = useQuery({
    queryKey: ["sweeps"],
    queryFn: () => api<Schema["Sweep"][]>("/sweeps"),
    refetchInterval: (q) => (q.state.data?.some((s) => ["running", "paused"].includes(s.status)) ? 1250 : 9000),
  })
  async function stop(id: string) {
    if (!confirm(tr("Stop scheduling future trials? Any submitted trial continues."))) return
    try {
      await api("/sweeps/" + id + "/stop", {})
      await q.refetch()
    } catch (e) {
      fail(msg(e))
    }
  }
  if (!q.data?.length) return <ErrorNote message={q.error?.message} />
  return (
    <section className="stack compact">
      <ErrorNote message={error} />
      {q.data.slice(0, 12).map((s) => {
        const trials = s.trials || [],
          done = trials.filter((t) => t.loss != null)
        return (
          <details key={s.id}>
            <summary>
              <span className="sweep-descr">
                <span>
                  {s.name} · {optionLabel(s.method)}
                </span>
                <Status state={s.status} />
                <span className="num">
                  {done.length} / {s.count}
                </span>
              </span>
            </summary>
            <div className="stack compact">
              {s.message && <small>{errorLabel(s.message)}</small>}
              {trials.map((t) => (
                <a className="trial-link" key={t.run} href={"#experiments/" + t.run}>
                  <span className="num">
                    {t.number}.{" "}
                    {Object.entries(t.values)
                      .map(([k, x]) => k + "=" + x)
                      .join(" · ")}
                  </span>
                  <Status state={t.status} />
                  <span className="num">
                    {optionLabel("val")} {precision(t.loss)}
                  </span>
                </a>
              ))}
              <div className="row between">
                {done.length >= 2 && (
                  <button
                    className="btn"
                    onClick={() =>
                      compare(
                        done
                          .slice()
                          .sort((a, b) => a.loss! - b.loss!)
                          .slice(0, 4)
                          .map((t) => t.run),
                      )
                    }
                  >
                    {tr("Compare top ")}
                    {Math.min(4, done.length)}
                  </button>
                )}
                {["running", "paused"].includes(s.status) && (
                  <button className="link danger" onClick={() => stop(s.id)}>
                    {tr("Stop after current trial")}
                  </button>
                )}
              </div>
            </div>
          </details>
        )
      })}
    </section>
  )
}
