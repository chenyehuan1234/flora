import SystemUpdate from "./SystemUpdate"
import { tr, statusLabel } from "../i18n"
import { api, bytes, human, msg, useApp, useHardware, type Host } from "../api"
import { Art } from "../components/ui/Art"
import { Heading, Sparking, Stat, Spinner, Status } from "../components/ui"
function average(ns: number[]) {
  return ns.reduce((s, x) => s + x, 0) / (ns.length || 1)
}
const pct = (v?: number | null) => (v == null ? "—" : human(v) + "%")
const rate = (v?: number | null) => (v == null ? "—" : bytes(v * 1024) + "/s")
export default function System() {
  const { samples, online } = useHardware()
  const say = useApp((s) => s.say)
  async function stop(w: Host["workers"][number]) {
    if (
      !confirm(
        tr("Stop Flora training process ") +
          w.pid +
          tr("? Work after its most recent checkpoint will be lost."),
      )
    )
      return
    try {
      await api("/system/workers/" + w.run + "/stop", { pid: w.pid, created: w.created })
      say(tr("Stopped ") + w.run)
    } catch (e) {
      say(msg(e))
    }
  }
  const h = samples.at(-1)
  const gpu = h?.gpus[0],
    load = h ? (gpu?.load ?? average(h.cpu)) : 0
  return (
    <>
      <Heading label={tr("Local hardware")} actions={<Status state={online ? "live" : "offline"} />}>
        {tr("System")}
      </Heading>
      <SystemUpdate />
      {!h ? (
        <Spinner>{tr("Connecting to local sensors…")}</Spinner>
      ) : (
        <>
          <div className="sensor-view">
            <div className="stack">
              <section className="sensor-pair">
                <Stat name={tr("Host memory")}>
                  {bytes(h.memory_used)} <small>/ {bytes(h.memory_total)}</small>
                </Stat>
                <Sparking values={samples.map((h) => h.memory)} />
                <Stat name="CPU">
                  {pct(average(h.cpu))}{" "}
                  <small>
                    · {h.cpu.length}
                    {tr(" cores")}
                  </small>
                </Stat>
                <Sparking values={samples.map((h) => average(h.cpu))} />
              </section>
              <div className="per-core" aria-label={tr("Logical CPU load")}>
                {h.cpu.map((p, i) => (
                  <i title={"CPU " + i + ": " + pct(p)} key={i}>
                    <b style={{ height: p + "%" }} />
                  </i>
                ))}
              </div>
              <p className="caption">{tr(h.diagnosis)}</p>
            </div>
            <Art
              kind="ring"
              label={gpu?.load != null ? "GPU · " + gpu.index : tr("CPU load")}
              value={Math.round(load) + "%"}
            />
          </div>
          <div className="stack">
            {h.gpus.map((g) => (
              <GPUSection key={g.index} g={g} samples={samples} />
            ))}
            {h.workers.length > 0 && (
              <section className="stack compact">
                <h2>{tr("Training workers")}</h2>
                <div className="table-area">
                  <table>
                    <thead>
                      <tr>
                        <th>PID</th>
                        <th>{tr("Process")}</th>
                        <th>{tr("Run")}</th>
                        <th>{tr("State")}</th>
                        <th />
                      </tr>
                    </thead>
                    <tbody>
                      {h.workers.map((w) => (
                        <tr key={w.pid}>
                          <td className="num">{w.pid}</td>
                          <td>
                            {w.command}
                            {w.recovered ? tr(" · recovered") : ""}
                          </td>
                          <td>
                            <a href={"#experiments/" + w.run}>{w.run}</a>
                          </td>
                          <td>{statusLabel(w.status)}</td>
                          <td>
                            <button className="link danger" onClick={() => stop(w)}>
                              {tr("Stop")}
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <small>
                  {tr("Only verified Flora workers can be stopped. Other GPU processes are read-only.")}
                </small>
              </section>
            )}
            <section className="stack">
              <h2>{tr("Host activity")}</h2>
              <div className="sensor-grid">
                <Stat name={tr("Network ↓")}>{bytes(h.down)}/s</Stat>
                <Stat name={tr("Network ↑")}>{bytes(h.up)}/s</Stat>
                <Stat name={tr("Disk IOPS")}>{human(h.iops)}</Stat>
                <Stat name={tr("Swap")}>
                  {bytes(h.swap_used)} <small>/ {bytes(h.swap_total)}</small>
                </Stat>
              </div>
            </section>
            <section>
              <h2>{tr("Workspace storage")}</h2>
              {h.disk.map((v, i) => (
                <div className="storage-row" key={i}>
                  <span>{v.name === "runs" ? tr("Runs & checkpoints") : tr("Datasets")}</span>
                  <progress value={Number(v.total) - Number(v.free)} max={Number(v.total)} />
                  <span className="num" style={{ color: v.warning ? "var(--warning)" : undefined }}>
                    {bytes(Number(v.free))}
                    {tr(" free")}
                  </span>
                </div>
              ))}
            </section>
          </div>
        </>
      )}
    </>
  )
}
function GPUSection({ g, samples }: { g: Host["gpus"][number]; samples: Host[] }) {
  return (
    <section className="stack">
      <h2>
        {g.index} · {g.name}
      </h2>
      <div className="sensor-grid">
        <Stat name={tr("SM utilization")}>{pct(g.load)}</Stat>
        <Stat name={tr("Memory")}>
          {bytes(g.memory)} <small>/ {bytes(g.capacity)}</small>
        </Stat>
        <Stat name={tr("Temperature")}>{human(g.temperature)} °C</Stat>
        <Stat name={tr("Power / limit")}>
          {human(g.watts)} / {human(g.limit)} W
        </Stat>
        <Stat name={tr("Fan")}>{pct(g.fan)}</Stat>
        <Stat name="PCIe RX">{rate(g.rx)}</Stat>
        <Stat name="PCIe TX">{rate(g.tx)}</Stat>
        <Stat name={tr("VRAM · last 2 minutes")}>
          <Sparking
            values={samples
              .map((h) => h.gpus.find((v) => v.index === g.index)?.memory)
              .filter((v): v is number => v != null)}
          />
        </Stat>
      </div>
      {!!g.processes?.length && (
        <div className="table-area">
          <table>
            <thead>
              <tr>
                <th>PID</th>
                <th>{tr("Command")}</th>
                <th>{tr("GPU memory")}</th>
              </tr>
            </thead>
            <tbody>
              {g.processes.map((p) => (
                <tr key={String(p.pid)}>
                  <td>{String(p.pid)}</td>
                  <td>{String(p.command)}</td>
                  <td>{bytes(p.memory as number | null)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
