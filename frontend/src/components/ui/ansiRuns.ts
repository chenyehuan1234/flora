import type { CSSProperties } from "react"

// Restrict untrusted terminal output to numeric SGR and plain React text.
// No HTML parser, URL detector, hyperlinks, terminal cursor control or CSS from logs.
const colors = [
  "#595963",
  "#e9949e",
  "#86b7a7",
  "#e2ba82",
  "#8db5dc",
  "#c39bdf",
  "#88c6ce",
  "#c5c2c9",
  "#9c99a5",
  "#ff9ba3",
  "#a2dfbc",
  "#fce3a2",
  "#adcfff",
  "#ebc8ff",
  "#b2e9ef",
  "#ffffff",
]
function rgb(r: number, g: number, b: number) {
  return "rgb(" + [r, g, b].join(", ") + ")"
}
function indexed(n: number) {
  if (n < 16) return colors[n]
  if (n > 231) {
    const level = 8 + 10 * (n - 232)
    return rgb(level, level, level)
  }
  const web = [0, 95, 135, 175, 215, 255]
  return rgb(web[Math.floor((n - 16) / 36)], web[Math.floor((n - 16) / 6) % 6], web[(n - 16) % 6])
}
export function ansiRuns(line: string) {
  let style: CSSProperties = {},
    cursor = 0
  const parts: { text: string; style: CSSProperties }[] = []
  const add = (text: string) => {
    if (text) parts.push({ text, style: { ...style } })
  }
  for (const match of line.matchAll(/\x1b\[([0-9;]{0,96})m/g)) {
    add(line.slice(cursor, match.index))
    cursor = match.index + match[0].length
    const values = match[1].split(";").map(Number)
    for (let i = 0; i < values.length; i++) {
      const code = values[i]
      if (code === 0) style = {}
      else if (code === 1) style.fontWeight = 700
      else if (code === 3) style.fontStyle = "italic"
      else if (code === 4) style.textDecoration = "underline"
      else if (code === 22) delete style.fontWeight
      else if (code === 23) delete style.fontStyle
      else if (code === 24) delete style.textDecoration
      else if (code === 39) delete style.color
      else if (code === 49) delete style.backgroundColor
      else if (code === 38 || code === 48) {
        const key = code === 38 ? "color" : "backgroundColor"
        const type = values[++i]
        if (type === 5 && values[i + 1] <= 255) style[key] = indexed(values[++i])
        else if (type === 2 && i + 3 < values.length && values.slice(i + 1, i + 4).every((v) => v <= 255)) {
          style[key] = rgb(values[i + 1], values[i + 2], values[i + 3])
          i += 3
        }
      } else if (code >= 30 && code <= 37) style.color = colors[code - 30]
      else if (code >= 40 && code <= 47) style.backgroundColor = colors[code - 40]
      else if (code >= 90 && code <= 97) style.color = colors[code - 82]
      else if (code >= 100 && code <= 107) style.backgroundColor = colors[code - 92]
    }
  }
  add(line.slice(cursor))
  return parts
}
