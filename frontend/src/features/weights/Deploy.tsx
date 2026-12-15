import { tr, noteLabel } from "../../i18n"
import { useState } from "react"
import { Download, Timer } from "lucide-react"
import { bytes, client, human, precision, useJob, type Schema, type Task } from "../../api"
import { Field, JobNote, NumberField, Stat } from "../../components/ui"

type Format = NonNullable<Task["format"]>
type Props = { weight: Schema["Weight"]; trust: boolean; disabled: boolean }

export default function Deploy({ weight: w, trust, disabled }: Props) {
  const [format, choose] = useState<Format>("onnx")
  const [sizes, type] = useState("1, 8, 32")
  const [iterations, repeat] = useState(10)
  const exporter = useJob<Schema["ExportResult"]>()
  const timer = useJob<Schema["Benchmark"]>()
  const file = exporter.result,
    bench = timer.result
  const batches = sizes
    .trim()
    .split(/[\s,]+/)
    .map(Number)
  const valid =
    batches.length <= 12 &&
    batches.every((x) => Number.isInteger(x) && x > 0 && x <= 4096) &&
    Number.isInteger(iterations) &&
    iterations >= 2 &&
    iterations <= 1000
  const locked = timer.busy || exporter.busy || disabled
  async function save() {
    const result = await exporter.run({ kind: "export", format, run: w.run, weight: w.file }, trust)
    if (result?.format === "safetensors") await client.invalidateQueries({ queryKey: ["weights"] })
  }
  return (
    <div className="composer">
      <section className="stack">
        <h2>{tr("Portable model")}</h2>
        <Field label={tr("Format")}>
          <select
            value={format}
            onChange={(e) => {
              choose(e.target.value as Format)
              exporter.reset()
            }}
            disabled={exporter.busy}
          >
            <option value="onnx">ONNX</option>
            <option value="torchscript">TorchScript</option>
            <option value="safetensors">Safetensors</option>
          </select>
        </Field>
        <button className="primary fit" disabled={locked} onClick={save}>
          {tr("Export & verify")}
        </button>
        <JobNote {...exporter} />
        {file ? (
          <div className="stack compact">
            <div className="stats">
              <Stat name={tr("Max diff")}>{file.max_diff === 0 ? "0" : file.max_diff.toExponential(2)}</Stat>
              <Stat name={tr("Batches")}>{file.checked_batches.join(", ")}</Stat>
              <Stat name={tr("Size")}>{bytes(file.bytes)}</Stat>
            </div>
            <a className="link fit" href={"/api/weights/" + w.run + "/export/" + file.filename} download>
              <Download />
              {file.filename}
            </a>
            <small>{noteLabel(file.note)}</small>
            <details>
              <summary>SHA-256</summary>
              <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{file.sha256}</pre>
            </details>
          </div>
        ) : (
          <small>
            {tr(
              "Reload the file and compare its output with PyTorch. A successful export replaces the previous copy of this format for the same weight.",
            )}
          </small>
        )}
      </section>
      <section className="stack">
        <h2>{tr("Native benchmark")}</h2>
        <div className="composer">
          <Field label={tr("Batch sizes")}>
            <input value={sizes} onChange={(e) => type(e.target.value)} className="num" />
          </Field>
          <NumberField label={tr("Iterations")} value={iterations} set={repeat} min={2} max={1000} step={1} />
        </div>
        {!valid && <small>{tr("Choose 1–12 batch sizes (1 to 4,096) and 2–1,000 iterations.")}</small>}
        <button
          className="btn fit"
          disabled={locked || !valid}
          onClick={() =>
            timer.run({ kind: "benchmark", run: w.run, weight: w.file, batches, iterations }, trust)
          }
        >
          <Timer />
          {tr("Run benchmark")}
        </button>
        <JobNote {...timer} />
        {bench ? (
          <div className="stack compact">
            <p className="num caption">
              {bench.device.toUpperCase()} · {bench.warmup}
              {tr(" warmups · ")}
              {bench.iterations}
              {tr(" iterations")}
            </p>
            <div className="table-area">
              <table aria-label={tr("Benchmark results")}>
                <thead>
                  <tr>
                    <th>{tr("Batch")}</th>
                    <th>p50 ms</th>
                    <th>p95 ms</th>
                    <th>{tr("Samples/s")}</th>
                    {bench.rows[0].peak_bytes != null && <th>{tr("Peak")}</th>}
                  </tr>
                </thead>
                <tbody>
                  {bench.rows.map((r) => (
                    <tr key={r.batch} className="num">
                      <td>{r.batch}</td>
                      <td>{precision(r.median_ms)}</td>
                      <td>{precision(r.p95_ms)}</td>
                      <td>{human(r.samples_s)}</td>
                      {r.peak_bytes != null && <td>{bytes(r.peak_bytes)}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <small>{noteLabel(bench.note)}</small>
          </div>
        ) : (
          <small>
            {tr("Measure this weight on the local device. Stop other work on the device for stable timings.")}
          </small>
        )}
      </section>
    </div>
  )
}
