import { tr, noteLabel } from "../../i18n"
import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { ArrowUpRight, Download } from "lucide-react"
import { api, human, precision, type Detail, type Schema } from "../../api"
import { Empty, Stat, ErrorNote, Spinner } from "../../components/ui"
export const percent = (value?: number | null) => (value == null ? "—" : (100 * value).toFixed(2) + "%")
type Eval = Schema["Evaluation"]

export function Matrix({ values, labels }: { values: number[][]; labels: string[] }) {
  if (!values.length) return <Empty>{tr("Large matrix. Download the complete counts below.")}</Empty>
  const max = Math.max(1, ...values.map((r) => Math.max(...r)))
  return (
    <div className="table-area confusion">
      <table aria-label={tr("Confusion matrix")}>
        <thead>
          <tr>
            <th>{tr("True / Pred.")}</th>
            {values.map((_, i) => (
              <th key={i}>{labels[i] ?? i}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {values.map((row, i) => (
            <tr key={i}>
              <th>{labels[i] ?? i}</th>
              {row.map((v, j) => (
                <td
                  className="num"
                  key={j}
                  title={(labels[i] ?? i) + " → " + (labels[j] ?? j) + ": " + v}
                  style={{
                    background: v
                      ? "color-mix(in srgb, " +
                        (i === j ? "var(--accent)" : "var(--second)") +
                        " " +
                        (10 + Math.sqrt(v / max) * 34) +
                        "%, var(--paper))"
                      : undefined,
                  }}
                >
                  {v || "·"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
function Micro({
  values,
  title,
  x,
  y,
  score,
}: {
  values: [number, number][]
  title: string
  x: string
  y: string
  score: string
}) {
  return (
    <figure className="micro">
      <div className="row between">
        <h3>{title}</h3>
        <span className="num">{score}</span>
      </div>
      <svg viewBox="0 0 360 215" role="img" aria-label={title}>
        {[0, 0.25, 0.5, 0.75, 1].map((n) => (
          <g key={n}>
            <path d={"M38 " + (178 - n * 160) + "H343 M" + (38 + n * 305) + " 18V178"} stroke="var(--line)" />
            <text x="29" textAnchor="end" y={182 - n * 160}>
              {n}
            </text>
            <text textAnchor="middle" x={38 + n * 305} y="196">
              {n}
            </text>
          </g>
        ))}
        <polyline
          points={values.map(([a, b]) => 38 + a * 305 + "," + (178 - b * 160)).join(" ")}
          fill="none"
          strokeWidth="2"
          strokeLinejoin="round"
          stroke="var(--accent)"
        />
      </svg>
      <figcaption>
        {y}
        {tr(" vs ")}
        {x}
      </figcaption>
    </figure>
  )
}

export function Evaluation({
  report: r,
  run,
  inspect,
}: {
  report: Eval
  run: string
  inspect: (i: number) => void
}) {
  const [mode, change] = useState(0)
  const cases = mode === 0 ? r.confident_errors : r.highest_loss
  return (
    <section className="stack">
      <div className="stats">
        <Stat name={tr("Test examples")}>{human(r.count)}</Stat>
        <Stat name={tr("Accuracy")}>{percent(r.accuracy)}</Stat>
        <Stat name={tr("Loss")}>{precision(r.loss)}</Stat>
        <Stat name={tr("Macro F1")}>{precision(r.f1)}</Stat>
        <Stat name="mIoU">{precision(r.miou)}</Stat>
      </div>
      <div className="composer">
        <Micro
          values={r.roc}
          title="ROC"
          x="false positive rate"
          y="True positive rate"
          score={"AUC " + precision(r.auroc)}
        />
        <Micro
          values={r.pr}
          title={tr("Precision / recall")}
          x="recall"
          y="Precision"
          score={"AP " + precision(r.average_precision)}
        />
      </div>
      <p className="caption">{noteLabel(r.note)}</p>
      <div className="row between">
        <h2>{tr("Confusion matrix")}</h2>
        {r.matrix_file && (
          <a download className="link" href={"/api/runs/" + run + "/evaluation/" + r.matrix_file}>
            <Download /> NPZ
          </a>
        )}
      </div>
      <Matrix values={r.confusion} labels={r.labels} />
      <div className="row between">
        <h2>{tr("Review cases")}</h2>
        <div className="tabline">
          {[tr("Confident errors"), tr("Highest loss")].map((s, i) => (
            <button key={s} className={mode === i ? "selected" : ""} onClick={() => change(i)}>
              {s}
            </button>
          ))}
        </div>
      </div>
      {!cases.length ? (
        <Empty>{tr("No incorrect predictions.")}</Empty>
      ) : (
        <div className="table-area">
          <table>
            <thead>
              <tr>
                <th>{tr("Test index")}</th>
                <th>{tr("True")}</th>
                <th>{tr("Predicted")}</th>
                <th>{tr("Confidence")}</th>
                <th>{tr("Loss")}</th>
              </tr>
            </thead>
            <tbody>
              {cases.map((c) => (
                <tr key={c.sample}>
                  <td>
                    <button className="link num" onClick={() => inspect(c.sample)}>
                      #{c.sample} <ArrowUpRight size={15} />
                    </button>
                  </td>
                  <td>{c.expected}</td>
                  <td>{c.prediction}</td>
                  <td className="num">{percent(c.confidence)}</td>
                  <td className="num">{precision(c.loss)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

export function Prediction({ report: r }: { report: Schema["Prediction"] }) {
  const images = [
    [tr("Input"), r.image],
    ["Grad-CAM", r.heatmap],
    [tr("Prediction"), r.overlay],
  ].filter(([, url]) => url)
  return (
    <section className="stack">
      <div className="stats">
        <Stat name={tr("Prediction")}>{r.label}</Stat>
        <Stat name={tr("Confidence")}>{percent(r.confidence)}</Stat>
        <Stat name={tr("Forward pass")}>{human(r.elapsed_ms)} ms</Stat>
        {r.expected != null && <Stat name={tr("Truth · test #") + r.sample}>{r.expected}</Stat>}
      </div>
      {images.length > 0 && (
        <div className="explanations">
          {images.map(([title, url]) => (
            <figure key={title}>
              <img alt={title!} src={url!} />
              <figcaption>{title}</figcaption>
            </figure>
          ))}
        </div>
      )}
      {r.text && <pre>{r.text}</pre>}
      <p className="caption">{noteLabel(r.note)}</p>
      <h2>{tr("Class probabilities")}</h2>
      <div className="distribution">
        {r.scores.map(([label, v], i) => (
          <div key={i}>
            <span title={label}>{label}</span>
            <i>
              <b style={{ width: 100 * v + "%" }} />
            </i>
            <span className="num">{percent(v)}</span>
          </div>
        ))}
      </div>
    </section>
  )
}

export function Samples({ run }: { run: Detail }) {
  const [epoch, select] = useState("")
  const current = epoch || run.artifacts.at(-1)
  const q = useQuery({
    queryKey: ["qualitative", run.id, current],
    enabled: !!current,
    queryFn: () => api<Schema["Qualitative"]>("/runs/" + run.id + "/qualitative/" + current),
  })
  if (!current) return <Empty>{tr("Validation predictions appear after the first epoch.")}</Empty>
  if (q.error) return <ErrorNote message={q.error.message} />
  if (!q.data) return <Spinner />
  return (
    <div className="stack">
      <div className="row between">
        <h2>{tr("Validation samples")}</h2>
        <select
          aria-label={tr("Validation epoch")}
          className="metric-select"
          value={current}
          onChange={(e) => select(e.target.value)}
        >
          {run.artifacts.map((f) => (
            <option key={f} value={f}>
              {tr("Epoch ")}
              {parseInt(f, 10)}
            </option>
          ))}
        </select>
      </div>
      <div className="gallery">
        {q.data.examples.map((s, i) => (
          <figure className="stack compact" key={i}>
            {!s.image && <pre>{s.text}</pre>}
            {(s.image || s.generated) && (
              <div className="example-grid">
                {(
                  [
                    [tr("Input"), s.image],
                    [tr("Truth"), s.truth_mask],
                    [tr("Predicted"), s.prediction_mask],
                    [tr("Generated"), s.generated],
                  ] as const
                )
                  .filter(([, url]) => !!url)
                  .map(([label, url]) => (
                    <figure key={label}>
                      <img alt={label} src={url!} />
                      {(s.truth_mask || s.generated) && <figcaption>{label}</figcaption>}
                    </figure>
                  ))}
              </div>
            )}
            {s.truth != null && (
              <figcaption>
                {tr("True ")}
                {s.truth}
                {tr(" · predicted ")}
                {s.prediction}
              </figcaption>
            )}
          </figure>
        ))}
      </div>
      <Matrix values={q.data.confusion} labels={q.data.labels} />
    </div>
  )
}
