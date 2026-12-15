import { tr, noteLabel } from "../../i18n"
import { useEffect, useRef, useState } from "react"
import { Minus, Plus, Maximize } from "lucide-react"
import { useJob, useApp, human, type Entry, type Schema } from "../../api"
import { JobNote } from "../../components/ui"
const colors = [
  "#ae78c4",
  "#db83a5",
  "#8562ba",
  "#72aa9b",
  "#dc9783",
  "#96a5d7",
  "#b09576",
  "#8badc4",
  "#ada0ba",
  "#9991d1",
]
type MapType = Schema["Embedding"]
type Point = MapType["points"][number]
export default function Embedding({ entry, onPick }: { entry: Entry; onPick: (i: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [method, change] = useState<"pca" | "tsne">("tsne")
  const [focus, select] = useState<number | null>(null),
    [hover, over] = useState<Point | null>(null)
  const [zoom, scale] = useState(1)
  const job = useJob<MapType>()
  const theme = useApp((s) => s.theme)
  const result = job.result,
    labels = entry.classes
  const { run } = job
  useEffect(() => {
    run({
      kind: "embedding",
      config: { ...useApp.getState().session.defaults, dataset: entry.id },
      projection: method,
    })
  }, [entry.id, method, run])
  const map = (v: number) => (v - 0.5) * 0.88 * zoom + 0.5
  useEffect(() => {
    const node = ref.current
    if (!node || !result) return
    const w = 1800,
      h = 1100
    node.width = w
    node.height = h
    const ctx = node.getContext("2d")!
    for (const [x, y, c] of result.points) {
      ctx.fillStyle = colors[c % colors.length]
      ctx.globalAlpha = focus == null || focus === c ? (theme === "light" ? 0.82 : 0.92) : 0.12
      ctx.beginPath()
      ctx.arc(map(x) * w, map(y) * h, focus === c ? 5.3 : 4.1, 0, Math.PI * 2)
      ctx.fill()
    }
  }, [result, focus, zoom, theme])
  function near(e: React.PointerEvent<HTMLCanvasElement>) {
    const box = e.currentTarget.getBoundingClientRect()
    let nearest: Point | null = null,
      d = 22
    for (const p of result?.points || []) {
      if (focus != null && focus !== p[2]) continue
      const r = Math.hypot(
        map(p[0]) * box.width - (e.clientX - box.left),
        map(p[1]) * box.height - (e.clientY - box.top),
      )
      if (r < d) {
        d = r
        nearest = p
      }
    }
    return nearest
  }
  return (
    <div className="map-area">
      <div className="stack">
        <div>
          <h2>{entry.name}</h2>
          <small className="num">
            {human(entry.count)}
            {tr(" samples")}
          </small>
        </div>
        <div className="class-list">
          {labels.map((c, i) => (
            <button
              key={i}
              className={focus === i ? "selected" : ""}
              onClick={() => select(focus === i ? null : i)}
            >
              <i style={{ background: colors[i % colors.length] }} />
              {c}
            </button>
          ))}
        </div>
        <select
          className="metric-select"
          aria-label={tr("Projection")}
          value={method}
          onChange={(e) => {
            change(e.target.value as "pca" | "tsne")
            over(null)
            scale(1)
          }}
        >
          <option value="tsne">t-SNE</option>
          <option value="pca">PCA</option>
        </select>
      </div>
      <div className="projection">
        <JobNote {...job} />
        {result && (
          <>
            <div className="map-canvas">
              <canvas
                ref={ref}
                aria-label={tr("Raw feature projection")}
                onPointerMove={(e) => over(near(e))}
                onPointerLeave={() => over(null)}
                onPointerDown={(e) => {
                  const p = near(e)
                  if (p) onPick(p[3])
                }}
              />
              {hover && (
                <span
                  className="map-focus"
                  style={{ left: map(hover[0]) * 100 + "%", top: map(hover[1]) * 100 + "%" }}
                >
                  <i />
                  {labels[hover[2]]} · {hover[3]}
                </span>
              )}
            </div>
            <div className="row between">
              <small>
                {result.method === "pca" ? "PCA" : "t-SNE"} · {human(result.points.length)}
                {tr(" points ·")} {noteLabel(result.note)}
              </small>
              <div className="row">
                <button
                  className="icon"
                  title={tr("Zoom out")}
                  disabled={zoom <= 0.5}
                  onClick={() => scale(zoom - 0.25)}
                >
                  <Minus size={17} />
                </button>
                <button
                  className="icon"
                  title={tr("Zoom in")}
                  disabled={zoom >= 4}
                  onClick={() => scale(zoom + 0.25)}
                >
                  <Plus size={17} />
                </button>
                <button
                  className="icon"
                  title={tr("Reset view")}
                  onClick={() => {
                    scale(1)
                    select(null)
                  }}
                >
                  <Maximize size={16} />
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
