import { useEffect, useRef } from "react"
import { useApp } from "../../api"

function colorAt(colors: string[], u: number, alpha: number) {
  const pos = Math.min(0.99999, Math.max(0, u)) * (colors.length - 1),
    i = Math.floor(pos),
    fade = pos - i
  const rgb = [0, 1, 2].map((k) =>
    Math.round(
      parseInt(colors[i].slice(1 + k * 2, 3 + k * 2), 16) * (1 - fade) +
        parseInt(colors[i + 1].slice(1 + k * 2, 3 + k * 2), 16) * fade,
    ),
  )
  return "rgba(" + rgb.join(",") + "," + alpha + ")"
}
const { cos, sin, PI } = Math
const two = 2 * PI
/** The original Flora signature, drawn as curves instead of a screenshot. */
export function Art({
  kind = "bloom",
  value,
  label,
}: {
  kind?: "bloom" | "ring"
  value?: string
  label?: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const theme = useApp((s) => s.theme)
  useEffect(() => {
    const node = ref.current!
    const light = theme === "light",
      ring = kind === "ring"
    const w = ring ? 580 : 830,
      h = ring ? 580 : 500
    node.width = w * 2
    node.height = h * 2
    const c = node.getContext("2d")!
    c.scale(2, 2)
    c.translate(w / 2, h / 2)
    const colors = light
      ? ["#b5609a", "#603c90", "#7f5dd8", "#be7cc1", "#ea8892", "#97416f", "#5b3377"]
      : ["#af77b2", "#8c76c6", "#c393de", "#aa73b2", "#e099b8", "#b27198", "#9f7abc"]
    c.lineWidth = 0.9
    c.lineCap = "round"
    for (let j = 0; j <= (ring ? 154 : 204); j++) {
      const u = j / (ring ? 154 : 204),
        v = u * two
      c.beginPath()
      for (let i = 0; i <= 360; i++) {
        const a = (i / 360) * two
        let x = 0,
          y = 0
        if (ring) {
          const r =
            194 +
            40 * sin(a * 6 + v) +
            17 * cos(3 * a - 2 * v) +
            12 * sin(2 * a - 0.2 * v) +
            17 * sin(a * 3 + v * 0.6) ** 2
          x = r * cos(a)
          y = r * sin(a)
        } else {
          const r =
            (0.71 + 0.25 * cos(4 * a + v * 1.07 + 0.3) + 0.14 * sin(3 * a + v - 0.3)) *
            (0.77 + 0.21 * sin(v + 1.2))
          const xx = r * cos(a) + 0.17 * sin(v),
            yy = r * sin(a) + 0.17 * cos(v + 0.2)
          x = (xx * 360 + yy * 60) * 1.07
          y = (yy * 212 - xx * 46) * 1.08
        }
        if (!i) c.moveTo(x, y)
        else c.lineTo(x, y)
      }
      c.closePath()
      c.strokeStyle = colorAt(colors, u, light ? 0.49 : 0.44)
      c.stroke()
    }
  }, [theme, kind])
  return (
    <div className={"art " + kind}>
      <canvas ref={ref} aria-hidden="true" />
      {value != null && (
        <div className="readout">
          <strong className="num">{value}</strong>
          <span>{label}</span>
        </div>
      )}
    </div>
  )
}
