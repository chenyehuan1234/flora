import { tr } from "../i18n"
import { useState, useEffect } from "react"
import { ArrowUpRight, Cloud } from "lucide-react"
import { useApp, useJob, bytes, human, type Schema, type Config } from "../api"
import { Choice, Field, NumberField, Check, JobNote } from "../components/ui"

export default function Compute({
  approval,
  setApproval,
}: {
  approval: string
  setApproval: (s: string) => void
}) {
  const { cfg, setConfig } = useApp()
  const b = cfg.backend,
    modal = b.kind === "modal"
  const job = useJob<Schema["RemotePlan"]>()
  const [planned, record] = useState("")
  const key = JSON.stringify(cfg)
  useEffect(() => {
    setApproval("")
  }, [key, setApproval])
  function patch(v: Partial<Config["backend"]>) {
    setConfig({ backend: { ...b, ...v } })
  }
  const plan = planned === key ? job.result : undefined
  return (
    <section className="stack">
      <h2>{tr("Compute")}</h2>
      <div className="fields">
        <Choice
          label={tr("Backend")}
          options={["local", "modal", "ssh"]}
          value={b.kind}
          set={(kind) => patch({ kind, device: kind === "modal" ? "auto" : b.device })}
        />
        {modal ? (
          <Choice
            label="GPU"
            options={["T4", "L4", "A10G", "A100", "H100"]}
            value={b.gpu}
            set={(gpu) => patch({ gpu })}
          />
        ) : (
          <Choice
            label={tr("Device")}
            options={["auto", "cpu", "cuda", "mps"]}
            value={b.device}
            set={(device) => patch({ device })}
          />
        )}
        {b.kind === "ssh" && (
          <>
            <Field label={tr("SSH host")}>
              <input
                placeholder="gpu.example.org"
                value={b.ssh_host}
                onChange={(e) => patch({ ssh_host: e.target.value })}
              />
            </Field>
            <Field label={tr("SSH username")}>
              <input
                placeholder={tr("Current user")}
                value={b.ssh_user}
                onChange={(e) => patch({ ssh_user: e.target.value })}
              />
            </Field>
            <NumberField
              label={tr("Port")}
              min={1}
              max={65535}
              value={b.ssh_port}
              set={(ssh_port) => patch({ ssh_port })}
            />
            <Field label={tr("Remote Python")}>
              <input value={b.ssh_python} onChange={(e) => patch({ ssh_python: e.target.value })} />
            </Field>
            <small className="wide">
              {tr(
                "Uses a known host key and local SSH agent or key. The target needs Python and the training dependencies.",
              )}
            </small>
          </>
        )}
        {b.kind !== "local" && (
          <>
            <NumberField
              label={tr("Timeout · seconds")}
              min={60}
              max={86400}
              value={b.timeout}
              set={(timeout) => patch({ timeout })}
            />
            <Field label={tr("Hourly rate · USD")}>
              <input
                min={0}
                type="number"
                step="any"
                value={b.hourly_rate ?? ""}
                onChange={(e) => patch({ hourly_rate: e.target.value ? +e.target.value : null })}
                placeholder={modal ? tr("GPU reference price") : tr("Optional")}
              />
            </Field>
          </>
        )}
      </div>
      {b.kind !== "local" && (
        <>
          <button
            className="btn fit"
            disabled={job.busy}
            onClick={() => {
              setApproval("")
              record(key)
              job.run({ kind: "remote-plan", config: cfg })
            }}
          >
            <Cloud />
            {tr(" Review transfer")}
          </button>
          {planned === key && <JobNote {...job} />}
          {plan && (
            <div className="quiet-panel stack compact">
              <h3>
                {plan.destination} · {plan.memory_gpu}
              </h3>
              <p className="num">
                {human(plan.files)}
                {tr(" files · ")}
                {bytes(plan.bytes)} · {human(plan.duration_s)} s
              </p>
              <p>{plan.scope}</p>
              <strong className="num">
                {plan.estimate_usd == null
                  ? tr("Enter your rate for an estimate")
                  : "~ $" + plan.estimate_usd.toFixed(4) + tr(" per run")}
              </strong>
              <small>{plan.notice}</small>
              {plan.pricing_source && (
                <a className="link fit" target="_blank" rel="noreferrer" href={plan.pricing_source}>
                  {tr("Check current pricing ")}
                  <ArrowUpRight />
                </a>
              )}
              <Check
                label={tr(
                  "I approve transferring these inputs and running on this backend. Charges may apply.",
                )}
                value={approval === key}
                set={(yes) => setApproval(yes ? key : "")}
              />
            </div>
          )}
        </>
      )}
    </section>
  )
}
