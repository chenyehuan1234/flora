import type { Metric } from "../../api"
export type FieldName = Exclude<keyof Metric, "timestamp" | "event" | "epoch" | "step" | "total_steps">
export function series(points: Metric[], key: FieldName, ema: number, log: boolean, event: Metric["event"]) {
  let last: number | undefined
  const out: [number, number][] = []
  for (const p of points) {
    const v = p[key]
    if (p.event !== event || typeof v !== "number" || (log && v <= 0)) continue
    last = last === undefined ? v : ema * last + (1 - ema) * v
    out.push([p.step, log ? Math.log10(last) : last])
  }
  return out
}
