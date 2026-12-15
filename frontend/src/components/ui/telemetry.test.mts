import { it } from "node:test"
import assert from "node:assert/strict"
import { ansiRuns } from "./ansiRuns.ts"
import { series } from "./series.ts"
import type { Metric } from "../../api"

it("keeps log links and markup as inert text, only applying SGR styles", () => {
  const result = ansiRuns("\x1b[31mERROR\x1b[0m <a href='abc'>https://example.org</a>")
  assert.equal(result.length, 2)
  assert.deepEqual(result[0].text, "ERROR")
  assert.ok(result[0].style.color)
  assert.deepEqual(result[1], { text: " <a href='abc'>https://example.org</a>", style: {} })
})
it("decodes indexed and true colour terminal output", () => {
  const parts = ansiRuns("\x1b[38;2;10;20;30mA\x1b[48;5;196mB")
  assert.deepEqual(parts[0].style.color, "rgb(10, 20, 30)")
  assert.deepEqual(parts[1].style.backgroundColor, "rgb(255, 0, 0)")
})
it("keeps step coordinates while separating validation, smoothing and log mode", () => {
  const points = [
    { step: 1, event: "train", loss: 2 },
    { step: 2, event: "train", loss: 4 },
    { step: 2, event: "val", loss: 10 },
    { step: 3, event: "train", loss: 0 },
  ] as Metric[]
  assert.deepEqual(series(points, "loss", 0.5, false, "train"), [
    [1, 2],
    [2, 3],
    [3, 1.5],
  ])
  assert.deepEqual(series(points, "loss", 0.5, true, "val"), [[2, 1]])
  assert.deepEqual(
    series(points, "loss", 0, true, "train").map((p) => p[0]),
    [1, 2],
  )
})
