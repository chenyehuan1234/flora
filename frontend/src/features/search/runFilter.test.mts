import assert from "node:assert/strict"
import { it } from "node:test"
import type { Run } from "../../api"
import { filterRuns } from "./runFilter.ts"

it("finds runs by visible dataset name and multiple terms; filters status and sorts without touching cached rows", () => {
  const rows = [
    { id: "a", name: "Iris", model: "CNN", dataset: "id-a", created: 3, state: { status: "running" } },
    { id: "b", name: "Beryl", model: "CNN", dataset: "id-a", created: 1, state: { status: "failed" } },
    { id: "c", name: "Clover", model: "MLP", dataset: "id-b", created: 2, state: { status: "completed" } },
    { id: "d", name: "Drum", model: "CNN", dataset: "id-a", created: 4, state: { status: "queued" } },
  ] as Run[]
  const names = new Map([["id-a", "公开花朵"]])
  const pick = (...args: Parameters<typeof filterRuns>) => filterRuns(...args).map((r) => r.id)
  assert.deepEqual(pick(rows, names, "ＣＮＮ 花朵", "active", "recent"), ["d", "a"])
  assert.deepEqual(pick(rows, names, "", "attention", "name"), ["b"])
  assert.deepEqual(pick(rows, names, "", "all", "oldest"), ["b", "c", "a", "d"])
  assert.deepEqual(
    rows.map((r) => r.id),
    ["a", "b", "c", "d"],
  )
})
