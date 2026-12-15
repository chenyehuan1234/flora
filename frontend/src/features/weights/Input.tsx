import { tr, optionLabel } from "../../i18n"
import { useEffect, useState } from "react"
import { Play, Shuffle } from "lucide-react"
import { type Schema, type Task } from "../../api"
import { Field, ErrorNote, Spinner } from "../../components/ui"
type Kind = NonNullable<Task["kind_input"]>
export default function Input({
  weight: w,
  send,
  busy,
  disabled,
  inspected,
  testCount,
}: {
  weight: Schema["Weight"]
  send: (task: Task) => void
  busy: boolean
  disabled: boolean
  inspected?: { index: number }
  testCount?: number
}) {
  const [kind, change] = useState<Kind>("sample"),
    [data, set] = useState(""),
    [error, fail] = useState("")
  const [reading, read] = useState(false)
  useEffect(() => {
    if (inspected) {
      change("sample")
      set(String(inspected.index))
      fail("")
    }
  }, [inspected])
  const sample = data === "" ? undefined : Number(data)
  const badIndex =
    kind === "sample" &&
    sample != null &&
    (!Number.isSafeInteger(sample) || sample < 0 || (testCount != null && sample >= testCount))
  const kinds: Kind[] = [
    "sample",
    ...(w.kind === "image" || w.kind === "segmentation" ? ["image" as const] : []),
    ...(w.kind === "text" ? ["text" as const] : []),
    "tensor",
  ]
  function file(f?: File) {
    if (!f) return
    if (f.size > 10 * 1024 * 1024) {
      fail(tr("Choose an image under 10 MiB."))
      return
    }
    fail("")
    read(true)
    const reader = new FileReader()
    reader.onload = () => set(String(reader.result))
    reader.onerror = () => fail(tr("The file could not be read."))
    reader.onloadend = () => read(false)
    reader.readAsDataURL(f)
  }
  return (
    <div className="stack">
      <h2>{tr("Input")}</h2>
      <div className="tabline">
        {kinds.map((k) => (
          <button
            key={k}
            className={k === kind ? "selected" : ""}
            onClick={() => {
              set("")
              change(k)
              fail("")
            }}
          >
            {optionLabel(k[0].toUpperCase() + k.slice(1))}
          </button>
        ))}
      </div>
      {kind === "sample" ? (
        <Field label={tr("Test index")} description={tr("Leave blank for a random test sample.")}>
          <input
            aria-label={tr("Test index")}
            placeholder={tr("Random")}
            value={data}
            type="number"
            min={0}
            max={testCount == null ? undefined : testCount - 1}
            aria-invalid={badIndex}
            onChange={(e) => set(e.target.value)}
          />
        </Field>
      ) : kind === "image" ? (
        <label
          className="file-input"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault()
            file(e.dataTransfer.files[0])
          }}
        >
          {reading ? (
            <Spinner />
          ) : data ? (
            <img alt={tr("New input")} src={data} />
          ) : (
            <span>{tr("Drop an image or browse")}</span>
          )}
          <input type="file" accept="image/*" onChange={(e) => file(e.target.files?.[0])} />
        </label>
      ) : (
        <Field label={kind === "text" ? tr("Text") : tr("Model-ready JSON array")}>
          <textarea
            aria-label={tr("Inference value")}
            rows={6}
            value={data}
            onChange={(e) => set(e.target.value)}
            placeholder={kind === "tensor" ? "[0.1, 0.2, …]" : tr("Your text")}
          />
        </Field>
      )}
      <ErrorNote message={error || (badIndex ? tr("Enter a valid index within this test partition.") : "")} />
      <button
        className="primary fit"
        disabled={!!error || badIndex || busy || disabled || reading || (kind !== "sample" && !data)}
        onClick={() =>
          send({
            kind: "predict",
            kind_input: kind,
            value: kind === "sample" ? "" : data,
            sample: kind === "sample" && data ? Number(data) : null,
          })
        }
      >
        {kind === "sample" && !data ? <Shuffle /> : <Play />}
        {tr("Run prediction")}
      </button>
    </div>
  )
}
