import { tr, optionLabel, useLanguage } from "../../i18n"
import { useLayoutEffect, useRef, useState, useMemo } from "react"
import uPlot from "uplot"
import "uplot/dist/uPlot.min.css"
import { useApp, type Metric, precision } from "../../api"
import { Check, Empty } from "."
import { series, type FieldName } from "./series"
const fields: Record<FieldName, string> = {
  loss: "Loss",
  accuracy: "Accuracy",
  f1: "F1 score",
  miou: "mIoU",
  lr: "Learning rate",
  grad_norm: "Gradient norm",
  throughput: "Samples / s",
}
export type Line = { name: string; values: [number, number][]; dash?: boolean; color?: string }
const colors = ["var(--accent)", "var(--second)", "var(--green)", "var(--running)"]
export function Plot({ lines, log = false, height = 330 }: { lines: Line[]; log?: boolean; height?: number }) {
  const ref = useRef<HTMLDivElement>(null),
    plot = useRef<uPlot | null>(null)
  const language = useLanguage((s) => s.language)
  const theme = useApp((s) => s.theme)
  const clean = lines.filter((l) => l.values.length)
  const identity = clean.map((l) => l.name + " " + l.color + " " + l.dash).join("|")
  const data = useMemo(() => {
    const xs = Array.from(new Set(clean.flatMap((l) => l.values.map(([x]) => x)))).sort((a, b) => a - b)
    const ys = clean.map((l) => {
      const map = new Map(l.values)
      return xs.map((x) => map.get(x) ?? null)
    })
    return [xs, ...ys] as uPlot.AlignedData
  }, [lines])
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || !clean.length) return
    const css = getComputedStyle(document.documentElement)
    const color = (name: string) =>
      name.startsWith("var(") ? css.getPropertyValue(name.slice(4, -1)).trim() : name
    const axis = {
      font: "12px JetBrains Mono Variable, monospace",
      stroke: color("var(--muted)"),
      grid: { stroke: color("var(--line)"), width: 1 },
      ticks: { show: false },
    }
    const value = (v: number) => (v == null ? "—" : precision(log ? 10 ** v : v))
    const chart = new uPlot(
      {
        width: Math.max(220, el.clientWidth),
        height,
        cursor: { drag: { x: true, y: false }, points: { size: 7 } },
        axes: [
          { ...axis, grid: { show: false }, space: 75 },
          { ...axis, size: 78, space: 60, values: (_, vs) => vs.map(value) },
        ],
        scales: { x: { time: false } },
        series: [
          { label: tr("Step") },
          ...clean.map((l, i) => ({
            label: l.name,
            stroke: color(l.color || colors[i % colors.length]),
            fill: clean.length === 1 ? color(l.color || colors[0]) + "12" : undefined,
            width: l.dash ? 1.5 : 2,
            dash: l.dash ? [6, 5] : undefined,
            spanGaps: true,
            points: { show: l.values.length < 15, size: 5 },
            value: (_: uPlot, v: number) => value(v),
          })),
        ],
      },
      data,
      el,
    )
    plot.current = chart
    const o = new ResizeObserver(() => chart.setSize({ width: Math.max(220, el.clientWidth), height }))
    o.observe(el)
    return () => {
      o.disconnect()
      chart.destroy()
      plot.current = null
    }
  }, [theme, identity, height, log, language])
  useLayoutEffect(() => {
    if (plot.current && data[0].length) plot.current.setData(data)
  }, [data])
  return clean.length ? (
    <div className="plot" ref={ref} />
  ) : (
    <Empty>{tr("No observations for this metric yet.")}</Empty>
  )
}
export function Curves({ runs }: { runs: { name: string; rows: Metric[] }[] }) {
  const [key, setKey] = useState<FieldName>("loss"),
    [ema, smooth] = useState(0),
    [log, scale] = useState(false)
  const [split, setSplit] = useState<"train" | "val">("train")
  const language = useLanguage((s) => s.language)
  const multiple = runs.length > 1
  const lines = useMemo(
    () =>
      runs.flatMap((r, i) => {
        const parts: Metric["event"][] =
          key === "miou" || key === "f1"
            ? ["val"]
            : ["lr", "grad_norm", "throughput"].includes(key)
              ? ["train"]
              : multiple
                ? [split]
                : ["train", "val"]
        return parts.map((event) => ({
          name: multiple ? r.name : optionLabel(event),
          values: series(r.rows, key, ema, log, event),
          dash: !multiple && event === "val",
          color: multiple ? colors[i] : colors[event === "val" ? 1 : 0],
        }))
      }),
    [runs, key, ema, log, split, multiple, language],
  )
  return (
    <div className="stack">
      <div className="row between">
        <div className="row">
          <select
            className="metric-select"
            aria-label={tr("Chart metric")}
            value={key}
            onChange={(e) => setKey(e.target.value as FieldName)}
          >
            {Object.entries(fields).map(([k, v]) => (
              <option key={k} value={k}>
                {tr(v)}
              </option>
            ))}
          </select>
          {multiple && ["loss", "accuracy"].includes(key) && (
            <select
              className="metric-select"
              aria-label={tr("Partition")}
              value={split}
              onChange={(e) => setSplit(e.target.value as "train" | "val")}
            >
              <option value="train">{optionLabel("train")}</option>
              <option value="val">{optionLabel("val")}</option>
            </select>
          )}
        </div>
        <div className="row chart-tools">
          <label>
            EMA{" "}
            <input
              type="range"
              value={ema}
              min={0}
              max={0.98}
              step={0.02}
              onChange={(e) => smooth(+e.target.value)}
            />{" "}
            <span className="num">{ema.toFixed(2)}</span>
          </label>
          <Check label={tr("Log")} value={log} set={scale} />
        </div>
      </div>
      <Plot lines={lines} log={log} />
    </div>
  )
}
