import assert from "node:assert/strict"
import { it } from "node:test"
import { pollWithRetry } from "./retry.ts"

it("retries transient reads only, backs off, and never retries a bad request", async () => {
  let attempts = 0
  const waits: number[] = []
  const retry = () =>
    pollWithRetry(
      async () => {
        if (++attempts <= 2) throw new TypeError("Network closed")
        return "finished"
      },
      () => true,
      async (n) => {
        waits.push(n)
      },
      () => {},
    )
  assert.equal(await retry(), "finished")
  assert.deepEqual(waits, [250, 500])
  let invalid = 0
  await assert.rejects(
    pollWithRetry(
      async () => {
        invalid++
        throw Object.assign(new Error("denied"), { status: 403 })
      },
      () => true,
      async () => {},
      () => {},
    ),
    /denied/,
  )
  assert.equal(invalid, 1)
})
it("does not replay a poll after its owner is superseded", async () => {
  let active = true,
    calls = 0
  assert.equal(
    await pollWithRetry(
      async () => {
        calls++
        throw new TypeError("offline")
      },
      () => active,
      async () => {
        active = false
      },
      () => {},
    ),
    undefined,
  )
  assert.equal(calls, 1)
})
